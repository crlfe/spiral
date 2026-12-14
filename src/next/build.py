"""Build the fixed next design and emit its command template.

The template is the full fixed topology: eight groups, four computes per
group, with runtime-patched config, split, broadcast and output addresses. The
compute program is a native Q4_0 transport tile with a config-selected format.

Outputs, under ``--out`` (default ``src/next/build``):

- ``train_template.h``: the command chunks and host patch table.
- ``xclbin.txt``: the xclbin path for the generated design.

Build the default 8x4 design, or a smaller bring-up shape:

    python src/next/build.py
    python src/next/build.py --groups 1 --computes 1 --out /tmp/q4_1x1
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
SRC_ROOT = HERE.parent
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

MAX_WAVES = 16
CONFIG_LEN = 16
Q4_0_TILE_SOURCE = NPU_DIR / "q4_0_tile.aie.cc"
Q4_0_HEADERS = [
    SRC_ROOT / "quants/q4_0/layout.h",
    SRC_ROOT / "quants/q4_0/unpack.aie.h",
    SRC_ROOT / "quants/q4_0/mmul.aie.h",
    SRC_ROOT / "quants/common/mmul.aie.h",
    SRC_ROOT / "quants/common/scale.aie.h",
    SRC_ROOT / "quants/common/tile.h",
]


def build(groups: int, computes: int):
    config = DesignConfig(
        groups=groups,
        computes_per_group=computes,
        input_bcast_bytes=2 * 1024,
        input_split_bytes=3 * 768,
        output_bytes=128,
        accum_bytes=256,
        config_bytes=64,
    )
    bc_w = config.input_bcast_words
    sp_w = config.input_split_words
    out_w = config.output_words
    buf_words = groups * MAX_WAVES * bc_w
    split_words = groups * MAX_WAVES * RING_SLOTS * computes * sp_w
    config_words = groups * MAX_WAVES * bc_w

    design = Design(config)
    kernel = iron.ExternalFunction(
        "q4_0_tile",
        arg_types=[
            np.ndarray[(sp_w,), np.dtype[np.int32]],
            np.ndarray[(bc_w,), np.dtype[np.int32]],
            np.ndarray[(bc_w,), np.dtype[np.int32]],
            np.ndarray[(CONFIG_LEN,), np.dtype[np.int32]],
            np.ndarray[(out_w,), np.dtype[np.int32]],
        ],
        include_dirs=[str(SRC_ROOT)],
        source_file=str(Q4_0_TILE_SOURCE),
    )

    def compute(ctx: ComputeContext, split_receive, q4_0_tile):
        config_obj = ctx.input_bcast[0]
        input_obj = ctx.input_bcast[1]
        config_obj.cons.acquire(1)
        input_obj.cons.acquire(1)

        split_receive.start(0, sp_w)
        split_receive.start(1, sp_w)
        splits = (split_receive.take(0), split_receive.take(1))
        for slot in range(RING_SLOTS):
            out = ctx.output[slot]
            out.prod.acquire(1)
            q4_0_tile(
                splits[slot],
                input_obj.buf,
                config_obj.buf,
                ctx.config,
                out.buf,
            )
            out.cons.release(1)
        split_receive.release(1)
        split_receive.release(0)
        input_obj.prod.release(1)
        config_obj.prod.release(1)

    def control(ctx: ControlContext, buf, split, config):
        split_task = iron.TaskGroup()
        for g in range(groups):
            ctx.groups[g].input_split.fill(
                split,
                tap=TensorAccessPattern(
                    [split_words],
                    g * RING_SLOTS * computes * sp_w,
                    [RING_SLOTS * computes * sp_w],
                    [1],
                ),
                group=split_task,
                wait=True,
            )

        task = iron.TaskGroup()
        for g in range(groups):
            ctx.groups[g].input_bcast.fill(
                config,
                tap=TensorAccessPattern(
                    [config_words],
                    g * bc_w,
                    [bc_w],
                    [1],
                ),
                group=task,
                wait=True,
            )
            ctx.groups[g].input_bcast.fill(
                buf,
                tap=TensorAccessPattern(
                    [buf_words],
                    g * bc_w,
                    [bc_w],
                    [1],
                ),
                group=task,
                wait=True,
            )
            ctx.groups[g].output.drain(
                buf,
                tap=TensorAccessPattern(
                    [buf_words],
                    g * computes * out_w,
                    [computes * out_w],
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
            np.ndarray[(buf_words,), np.dtype[np.int32]],
            np.ndarray[(split_words,), np.dtype[np.int32]],
            np.ndarray[(config_words,), np.dtype[np.int32]],
        ],
        compute,
        [kernel],
    )


@iron.jit(source_files=[str(Q4_0_TILE_SOURCE), *Q4_0_HEADERS])
def train_q4(
    buf: iron.InOut,
    split: iron.In,
    config: iron.In,
    *,
    groups: iron.CompileTime[int] = 8,
    computes: iron.CompileTime[int] = 4,
):
    return build(groups, computes)


def emit(out: Path, groups: int, computes: int) -> None:
    spec = train_q4.specialize(groups=groups, computes=computes)
    xclbin, _ = spec.compile()
    words = train_q4.instructions(groups=groups, computes=computes)

    gh, gp, gw, ge = split_stream(words)
    prelude_entries = patches(gp, "prelude")
    group_entries = patches(gw, "group", ("config", "input", "out"))

    one = assemble(gh, [gp, gw, ge], [len(gp), len(gw), len(ge)])
    if not np.array_equal(one, words):
        raise RuntimeError("train rebuild is not exact")

    config = DesignConfig(
        groups=groups,
        computes_per_group=computes,
        input_bcast_bytes=2 * 1024,
        input_split_bytes=3 * 768,
        output_bytes=128,
        accum_bytes=256,
        config_bytes=64,
    )
    out.mkdir(parents=True, exist_ok=True)
    chunks = (("prelude", gp), ("group", gw), ("epilogue", ge))
    table = {
        "layout": {
            "groups": groups,
            "computes": computes,
            "max_waves": MAX_WAVES,
            "bc_w": config.input_bcast_words,
            "sp_w": config.input_split_words,
            "out_w": config.output_words,
            "buf_words": groups * MAX_WAVES * config.input_bcast_words,
            "split_words": (
                groups
                * MAX_WAVES
                * RING_SLOTS
                * computes
                * config.input_split_words
            ),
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
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--computes", type=int, default=4)
    args = parser.parse_args(argv)
    emit(args.out, args.groups, args.computes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
