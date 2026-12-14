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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import txn_train as tt


def op_words(ops) -> list[int]:
    words: list[int] = []
    for op in ops:
        words.extend(op.words)
    return words


def split_stream(words):
    """Return (header, prelude, wave block, epilogue) op lists."""
    ops = txn_trace.decode(words)
    if ops[0].kind != "header":
        raise RuntimeError("missing TXN header")
    body = ops[1:]
    first_wave = next(
        i
        for i, op in enumerate(body)
        if op.kind == "blockwrite" and (op.addr & 0xFFF) == 0x020
    )
    first_split_wait = next(
        i
        for i, op in enumerate(body)
        if op.kind == "tct" and ((op.words[3] >> 24) & 0xFF) == 1
    )
    return (
        words[:4],
        body[:first_wave],
        body[first_wave:first_split_wait],
        body[first_split_wait:],
    )


def patches(ops, chunk: str):
    """Descriptor patch points in one chunk, relative to the chunk start."""
    out = []
    word_at = 0
    ordinal = 0
    for index, op in enumerate(ops):
        if op.kind != "blockwrite" or index + 1 >= len(ops):
            word_at += len(op.words)
            continue
        nxt = ops[index + 1]
        if nxt.kind != "patch":
            word_at += len(op.words)
            continue
        if chunk == "prelude":
            kind = "split"
            group = (op.addr >> 25) & 0xFF
        elif chunk == "group":
            kind = "bcast" if ordinal % 2 == 0 else "out"
            group = ordinal // 2
            ordinal += 1
        elif chunk == "all":
            if ordinal == 0:
                kind = "all"
                group = -1
            else:
                kind = "out"
                group = ordinal - 1
            ordinal += 1
        else:
            raise ValueError(f"unknown chunk {chunk!r}")
        arg, plus = nxt.data
        out.append(
            {
                "chunk": chunk,
                "kind": kind,
                "group": int(group),
                "arg": int(arg),
                "length_word": word_at + 4,
                "offset_word": word_at + len(op.words) + 10,
                "offset_high_word": word_at + len(op.words) + 11,
                "canonical_offset": int(plus),
            }
        )
        word_at += len(op.words)
    return out


def assemble(header, chunks, op_counts):
    words = list(header)
    for chunk in chunks:
        words.extend(op_words(chunk))
    words[2] = sum(op_counts)
    words[3] = 4 * len(words)
    return np.asarray(words, dtype=np.uint32)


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


KINDS = {"split": 0, "bcast": 1, "out": 2, "all": 3}


def emit_words(name: str, words) -> str:
    lines = [f"inline constexpr uint32_t {name}[] = {{"]
    row = []
    for word in words:
        row.append(f"0x{int(word):08x}u")
        if len(row) == 8:
            lines.append("    " + ", ".join(row) + ",")
            row = []
    if row:
        lines.append("    " + ", ".join(row) + ",")
    lines.append("};")
    return "\n".join(lines)


def emit_patches(name: str, entries) -> str:
    lines = [f"inline constexpr Patch {name}[] = {{"]
    for entry in entries:
        lines.append(
            "    {%d, %d, %d, %d, %d, 0x%xull},"
            % (
                KINDS[entry["kind"]],
                entry["group"],
                entry["arg"],
                entry["length_word"],
                entry["offset_word"],
                entry["canonical_offset"],
            )
        )
    lines.append("};")
    return "\n".join(lines)


def write_header(path: Path, table, chunks, prelude_entries, group_entries,
                 all_entries) -> None:
    parts = [
        "#pragma once",
        "#include <cstdint>",
        "",
        "namespace txn_train {",
        "",
        "enum PatchKind { kSplit = 0, kBcast = 1, kOut = 2, kGlobal = 3 };",
        "struct Patch {",
        "  int kind;",
        "  int group;",
        "  int arg;",
        "  int length_word;",
        "  int offset_word;",
        "  uint64_t canonical_offset;",
        "};",
        "",
        "inline constexpr int kGroups = %d;" % table["layout"]["groups"],
        "inline constexpr int kMaxWaves = %d;" % table["layout"]["max_waves"],
        "inline constexpr int kBcW = %d;" % table["layout"]["bc_w"],
        "inline constexpr int kSpW = %d;" % table["layout"]["sp_w"],
        "inline constexpr int kOutW = %d;" % table["layout"]["out_w"],
        "inline constexpr int kBufWords = %d;" % table["layout"]["buf_words"],
        "inline constexpr int kSplitWords = %d;"
        % table["layout"]["split_words"],
        "",
        emit_words("kHeader", table["header"]),
        "",
    ]
    for name, ops in chunks:
        parts.append(emit_words("k" + name.capitalize(), op_words(ops)))
        parts.append("")
    parts.extend(
        [
            "inline constexpr int kPreludeOps = %d;"
            % table["chunks"]["prelude"]["ops"],
            "inline constexpr int kGroupOps = %d;"
            % table["chunks"]["group"]["ops"],
            "inline constexpr int kAllOps = %d;"
            % table["chunks"]["all"]["ops"],
            "inline constexpr int kEpilogueOps = %d;"
            % table["chunks"]["epilogue"]["ops"],
            "",
            emit_patches("kPreludePatches", prelude_entries),
            "",
            emit_patches("kGroupPatches", group_entries),
            "",
            emit_patches("kAllPatches", all_entries),
            "",
            "}  // namespace txn_train",
            "",
        ]
    )
    path.write_text("\n".join(parts))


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
