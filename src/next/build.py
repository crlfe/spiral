"""Build the fixed next design and emit its command template.

The current template is the full fixed topology: eight groups, four computes
per group, with runtime-patched split, broadcast and output addresses. It is
what ``src/next/host/runner.cc`` consumes. The compute program is still the
``train_add`` probe and the buffers are probe-sized until the Q4_0/Q6_K kernels
are brought over.

Outputs, under ``--out`` (default ``src/next/build``):

- ``train_template.h``: the command chunks and host patch table.
- ``xclbin.txt``: the xclbin path for the generated design.

Run without the NPU:

    python src/next/build.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern

HERE = Path(__file__).resolve().parent
NPU_DIR = HERE / "npu"
if str(NPU_DIR) not in sys.path:
    sys.path.insert(0, str(NPU_DIR))

from command import (  # noqa: E402
    assemble,
    patches,
    split_stream,
    write_header,
)
from design import (  # noqa: E402
    RING_SLOTS,
    ComputeContext,
    ControlContext,
    Design,
    DesignConfig,
)

CONFIG = DesignConfig(
    groups=8,
    computes_per_group=4,
    input_bcast_bytes=64,
    input_split_bytes=64,
    output_bytes=64,
)
GROUPS = CONFIG.groups
COMPUTES = CONFIG.computes_per_group
MAX_WAVES = 1
BC_W = CONFIG.input_bcast_words
SP_W = CONFIG.input_split_words
OUT_W = CONFIG.output_words
BUF_WORDS = GROUPS * COMPUTES * OUT_W
SPLIT_WORDS = GROUPS * MAX_WAVES * COMPUTES * SP_W


def build():
    """Build the one-group design; source and output stay runtime-patched."""
    design = Design(CONFIG)

    kernel = iron.ExternalFunction(
        "train_add",
        arg_types=[
            np.ndarray[(BC_W,), np.dtype[np.int32]],
            np.ndarray[(SP_W,), np.dtype[np.int32]],
            np.ndarray[(OUT_W,), np.dtype[np.int32]],
        ],
        source_string=f"""
extern "C" void train_add(
    const int32_t *a, const int32_t *b, int32_t *o
) {{
  for (int i = 0; i < {OUT_W}; ++i) o[i] = a[i] + b[i];
}}
""",
    )

    def compute(ctx: ComputeContext, split_receive, kernel):
        split_receive.start(0, SP_W)
        split_receive.start(1, SP_W)
        for s in range(RING_SLOTS):
            bcast = ctx.input_bcast[s]
            out = ctx.output[s]
            bcast.cons.acquire(1)
            split = split_receive.take(s)
            out.prod.acquire(1)
            kernel(bcast.buf, split, out.buf)
            out.cons.release(1)
            split_receive.release(s)
            bcast.prod.release(1)

    def control(ctx: ControlContext, buf, split):
        split_task = iron.TaskGroup()
        for g in range(GROUPS):
            ctx.groups[g].input_split.fill(
                split,
                tap=TensorAccessPattern(
                    [SPLIT_WORDS],
                    g * COMPUTES * SP_W,
                    [COMPUTES * SP_W],
                    [1],
                ),
                group=split_task,
                wait=True,
            )

        task = iron.TaskGroup()
        for g in range(GROUPS):
            ctx.groups[g].input_bcast.fill(
                buf,
                tap=TensorAccessPattern(
                    [BUF_WORDS],
                    g * BC_W,
                    [BC_W],
                    [1],
                ),
                group=task,
                wait=True,
            )
            ctx.groups[g].output.drain(
                buf,
                tap=TensorAccessPattern(
                    [BUF_WORDS],
                    g * COMPUTES * OUT_W,
                    [COMPUTES * OUT_W],
                    [1],
                ),
                group=task,
                wait=True,
            )
        task.finish()
        split_task.finish()

    return design.build(
        control,
        [
            np.ndarray[(BUF_WORDS,), np.dtype[np.int32]],
            np.ndarray[(SPLIT_WORDS,), np.dtype[np.int32]],
        ],
        compute,
        [kernel],
    )


@iron.jit
def train_one(buf: iron.InOut, split: iron.In):
    return build()


def emit(out: Path) -> None:
    spec = train_one.specialize()
    xclbin, _ = spec.compile()
    words = train_one.instructions()

    gh, gp, gw, ge = split_stream(words)
    prelude_entries = patches(gp, "prelude")
    group_entries = patches(gw, "group")

    one = assemble(gh, [gp, gw, ge], [len(gp), len(gw), len(ge)])
    if not np.array_equal(one, words):
        raise RuntimeError("one-group rebuild is not exact")

    out.mkdir(parents=True, exist_ok=True)
    chunks = (("prelude", gp), ("group", gw), ("epilogue", ge))
    table = {
        "layout": {
            "groups": GROUPS,
            "max_waves": MAX_WAVES,
            "bc_w": BC_W,
            "sp_w": SP_W,
            "out_w": OUT_W,
            "buf_words": BUF_WORDS,
            "split_words": SPLIT_WORDS,
        },
        "header": [int(x) for x in gh],
        "chunks": {
            "prelude": {"ops": len(gp)},
            "group": {"ops": len(gw)},
            "all": {"ops": 0},
            "epilogue": {"ops": len(ge)},
        },
    }
    write_header(
        out / "train_template.h",
        "spiral::next::cmd",
        table,
        chunks,
        prelude_entries,
        group_entries,
        [],
    )
    (out / "xclbin.txt").write_text(str(xclbin) + "\n")
    print(f"wrote {out / 'train_template.h'}")
    print(f"wrote {out / 'xclbin.txt'} ({xclbin})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=HERE / "build", help="output directory"
    )
    args = parser.parse_args(argv)
    emit(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
