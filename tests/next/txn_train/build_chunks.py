"""Emit the train command chunks and the patch table the C++ caller needs.

The chunks are cut from one-wave all-active designs, which keeps the Python
side small: the C++ copies the prelude, repeats a wave block, and appends the
epilogue. Offsets and lengths are patched by the caller from the same table.

Outputs, under ``--out`` (default ``build``):

- ``insts_chunks.bin``: header + prelude + per-group wave block + broadcast-all
  wave block + epilogue, all as uint32 words.
- ``insts_chunks.json``: chunk word offsets, op counts, layout constants and
  the patch table.

Run without the NPU:

    python tests/next/txn_train/build_chunks.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from aie.utils import txn_trace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NPU_DIR = ROOT / "src" / "next" / "npu"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(NPU_DIR) not in sys.path:
    sys.path.insert(0, str(NPU_DIR))

from command import (  # noqa: E402
    assemble,
    op_words,
    patches,
    split_stream,
    write_header,
)
import txn_train as tt  # noqa: E402


def patch_offsets(chunk, entries, values):
    words = np.asarray(op_words(chunk), dtype=np.uint32).copy()
    for entry, value in zip(entries, values):
        word = entry["offset_word"]
        words[word] = value & 0xFFFFFFFF
        words[word + 1] = (value >> 32) & 0xFFFFFFFF
    return words


def two_wave_group_check(two_words, prelude, group, epilogue, prelude_entries,
                         group_entries):
    plan = tt.all_active_plan(2)
    prelude_words = np.asarray(op_words(prelude), dtype=np.uint32).copy()
    for entry in prelude_entries:
        if entry["kind"] == "split":
            prelude_words[entry["length_word"]] = 2 * tt.SP_W

    def wave_block(wave):
        values = []
        for entry in group_entries:
            g = entry["group"]
            if entry["kind"] == "bcast":
                values.append(plan.buf_offset(g, wave) * 4)
            elif entry["kind"] == "out":
                values.append(plan.buf_offset(g, plan.next_active(g, wave)) * 4)
            else:
                values.append(entry["canonical_offset"])
        return patch_offsets(group, group_entries, values)

    wave0 = wave_block(0)
    wave1 = wave_block(1)
    words = list(int(x) for x in two_words[:4])
    words.extend(int(x) for x in prelude_words)
    words.extend(int(x) for x in wave0)
    words.extend(int(x) for x in wave1)
    epilogue_words = np.asarray(op_words(epilogue), dtype=np.uint32)
    words.extend(int(x) for x in epilogue_words)
    words[2] = len(prelude) + 2 * len(group) + len(epilogue)
    words[3] = 4 * len(words)
    return np.asarray(words, dtype=np.uint32)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=HERE / "build", help="output directory"
    )
    args = parser.parse_args(argv)

    group_words = tt.train.instructions(waves=1, layout="all", mode="group")
    all_words = tt.train.instructions(waves=1, layout="all", mode="all")
    two_words = tt.train.instructions(waves=2, layout="all", mode="group")

    gh, gp, gw, ge = split_stream(group_words)
    ah, ap, aw, ae = split_stream(all_words)

    if op_words(gp) != op_words(ap) or op_words(ge) != op_words(ae):
        raise RuntimeError("prelude or epilogue differs between bcast modes")

    prelude_entries = patches(gp, "prelude")
    group_entries = patches(gw, "group")
    all_entries = patches(aw, "all")

    one = assemble(gh, [gp, gw, ge], [len(gp), len(gw), len(ge)])
    if not np.array_equal(one, group_words):
        raise RuntimeError("group one-wave rebuild is not exact")
    one_all = assemble(ah, [ap, aw, ae], [len(ap), len(aw), len(ae)])
    if not np.array_equal(one_all, all_words):
        raise RuntimeError("all one-wave rebuild is not exact")

    assembled = two_wave_group_check(
        two_words, gp, gw, ge, prelude_entries, group_entries
    )
    diffs = txn_trace.compare(
        assembled, two_words, names=("chunks", "two-wave")
    )
    if diffs:
        print("\n".join(diffs), file=sys.stderr)
        raise RuntimeError("two-wave rebuild differs")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    chunks = (("prelude", gp), ("group", gw), ("all", aw), ("epilogue", ge))
    table = {
        "layout": {
            "groups": tt.GROUPS,
            "max_waves": tt.MAX_WAVES,
            "bc_w": tt.BC_W,
            "sp_w": tt.SP_W,
            "out_w": tt.OUT_W,
            "buf_words": tt.BUF_WORDS,
            "split_words": tt.SPLIT_WORDS,
        },
        "header": [int(x) for x in gh],
        "chunks": {},
        "patches": {
            "prelude": prelude_entries,
            "group": group_entries,
            "all": all_entries,
        },
    }
    payload = list(gh)
    offset = len(payload)
    for name, ops in chunks:
        entry = {"offset": offset, "words": len(op_words(ops)), "ops": len(ops)}
        table["chunks"][name] = entry
        payload.extend(op_words(ops))
        offset += entry["words"]
    table["insts_words"] = len(payload)
    (out / "insts_chunks.bin").write_bytes(
        np.asarray(payload, dtype=np.uint32).tobytes()
    )
    (out / "insts_chunks.json").write_text(json.dumps(table, indent=2) + "\n")
    write_header(
        out / "insts_chunks.h",
        "txn_train",
        table,
        chunks,
        prelude_entries,
        group_entries,
        all_entries,
    )
    spec = tt.train.specialize(waves=1, layout="all", mode="group")
    xclbin, _ = spec.compile()
    (out / "xclbin.txt").write_text(str(xclbin) + "\n")
    print(f"wrote {out / 'insts_chunks.bin'} ({len(payload)} words)")
    print(f"wrote {out / 'insts_chunks.json'}")
    print(
        "chunks: "
        + ", ".join(
            f"{name} {entry['words']}w/{entry['ops']}ops"
            for name, entry in table["chunks"].items()
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
