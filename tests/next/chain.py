"""Exercise runtime-configured east cascade chains.

Each group receives one broadcast object containing a mode word and a local
value. The mode is read at runtime by the compute tile:

- bit 0 adds the partial sum arriving from the west;
- bit 1 forwards the total east;
- bit 2 writes the total to the output ring.

Every chain is the same for all four compute indexes. Non-writers do not
touch the output ring at all; the runtime sequence drains only the chain ends,
so the test checks that non-writers leave no output objects.

    python tests/next/chain.py
    python tests/next/chain.py --mask 0x2A
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from aie import iron
from aie.dialects import arith
from aie.dialects._arith_enum_gen import CmpIPredicate
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import IntegerType
from aie.iron import DispatchTime
from aie.iron.controlflow import if_

SRC_NEXT = Path(__file__).resolve().parents[2] / "src" / "next" / "npu"
if str(SRC_NEXT) not in sys.path:
    sys.path.insert(0, str(SRC_NEXT))

from design import (
    RING_SLOTS,
    ComputeContext,
    ControlContext,
    Design,
    DesignConfig,
)

CONFIG = DesignConfig(
    input_bcast_bytes=64,
    input_split_bytes=64,
    output_bytes=64,
)

MODE_FROM_LEFT = 1 << 0
MODE_TO_RIGHT = 1 << 1
MODE_WRITE = 1 << 2

DEFAULT_MASKS = (0, 0x2A, 0x7F)


def _modes(mask: int) -> list[int]:
    """Mode word per group; bit g set means group g forwards east."""
    groups = CONFIG.groups
    modes = []
    for g in range(groups):
        mode = 0
        if g > 0 and (mask >> (g - 1)) & 1:
            mode |= MODE_FROM_LEFT
        if g < groups - 1 and (mask >> g) & 1:
            mode |= MODE_TO_RIGHT
        if not (mask >> g) & 1:
            mode |= MODE_WRITE
        modes.append(mode)
    return modes


def _local_values() -> list[int]:
    return [10 + g for g in range(CONFIG.groups)]


def _expected(mask: int, local: list[int]) -> np.ndarray:
    """Chain-end sums, with zero objects at non-writers."""
    groups = CONFIG.groups
    n = CONFIG.computes_per_group
    out_w = CONFIG.output_words
    got = np.zeros((groups, RING_SLOTS, n, out_w), dtype=np.int32)
    for g in range(groups):
        if (mask >> g) & 1:
            continue
        start = g
        while start > 0 and (mask >> (start - 1)) & 1:
            start -= 1
        got[g, :, :, :] = sum(local[start : g + 1])
    return got


def build(config: DesignConfig = CONFIG, chain_mask=None):
    """Build one module; the chain mask is a runtime input."""
    design = Design(config)
    groups = config.groups
    n = config.computes_per_group
    bc_w = config.input_bcast_words
    out_w = config.output_words

    bcast_ty = np.ndarray[(bc_w,), np.dtype[np.int32]]
    out_ty = np.ndarray[(out_w,), np.dtype[np.int32]]
    bcast_host_ty = np.ndarray[
        (groups * RING_SLOTS * bc_w,), np.dtype[np.int32]
    ]
    out_host_ty = np.ndarray[
        (groups * RING_SLOTS * n * out_w,), np.dtype[np.int32]
    ]

    kernel = iron.ExternalFunction(
        "chain_step",
        arg_types=[bcast_ty, out_ty],
        source_string="""
#include <aie_api/aie.hpp>
#include <stdint.h>

extern "C" void chain_step(const int32_t *bcast, int32_t *out) {
    const uint32_t mode = static_cast<uint32_t>(bcast[0]);
    int32_t total = bcast[1];
    if (mode & 1u) {
        v16int32 incoming = get_scd_v16int32();
        total += ext_elem(incoming, 0U);
    }
    if (mode & 2u) {
        put_mcd(aie::broadcast<int32_t, 16>(total));
    }
    aie::vector<int32_t, 16> result = aie::broadcast<int32_t, 16>(
        (mode & 4u) ? total : 0
    );
    aie::store_v(out, result);
}
""",
    )

    def compute(ctx: ComputeContext, split_receive, kernel):
        for s in range(RING_SLOTS):
            bcast = ctx.input_bcast[s]
            out = ctx.output[s]
            bcast.cons.acquire(1)
            mode = bcast.buf[0]
            with if_((mode & MODE_WRITE) != 0):
                out.prod.acquire(1)
            kernel(bcast.buf, out.buf)
            with if_((mode & MODE_WRITE) != 0):
                out.cons.release(1)
            bcast.prod.release(1)

    bcast_taps = [
        TensorAccessPattern(
            [groups * RING_SLOTS * bc_w],
            g * RING_SLOTS * bc_w,
            [RING_SLOTS * bc_w],
            [1],
        )
        for g in range(groups)
    ]
    out_taps = [
        TensorAccessPattern(
            [groups * RING_SLOTS * n * out_w],
            g * RING_SLOTS * n * out_w,
            [RING_SLOTS * n, out_w],
            [out_w, 1],
        )
        for g in range(groups)
    ]

    def control(ctx: ControlContext, bcast_src, out_dst, chain_mask):
        fill_group = iron.TaskGroup()
        for group, bt in zip(ctx.groups, bcast_taps):
            group.input_bcast.fill(
                bcast_src,
                tap=bt,
                group=fill_group,
                wait=True,
            )
        fill_group.finish()

        i32 = IntegerType.get_signless(32)
        zero = arith.constant(i32, 0)
        for g, (group, ot) in enumerate(zip(ctx.groups, out_taps)):
            bit = arith.andi(chain_mask, arith.constant(i32, 1 << g))
            with if_(arith.cmpi(CmpIPredicate.eq, bit, zero)):
                drain_group = iron.TaskGroup()
                group.output.drain(
                    out_dst,
                    tap=ot,
                    group=drain_group,
                    wait=True,
                )
                drain_group.finish()

    return design.build(
        control,
        [bcast_host_ty, out_host_ty, chain_mask],
        compute,
        [kernel],
    )


@iron.jit
def chain_test(
    bcast: iron.In,
    out: iron.Out,
    *,
    chain_mask: DispatchTime[np.int32],
):
    return build(CONFIG, chain_mask)


def run_mask(mask: int) -> int:
    groups = CONFIG.groups
    bc_w = CONFIG.input_bcast_words
    out_w = CONFIG.output_words
    n = CONFIG.computes_per_group
    local = _local_values()

    bcast_np = np.zeros((groups, RING_SLOTS, bc_w), dtype=np.int32)
    for g, mode in enumerate(_modes(mask)):
        bcast_np[g, :, 0] = mode
        bcast_np[g, :, 1] = local[g]
    out = iron.zeros((groups * RING_SLOTS * n * out_w,), dtype=np.int32)
    chain_test(iron.tensor(bcast_np.reshape(-1)), out, chain_mask=mask)

    got = out.numpy().reshape(groups, RING_SLOTS, n, out_w)
    expected = _expected(mask, local)
    bad = np.argwhere(got != expected)
    if bad.size:
        i = tuple(int(x) for x in bad[0])
        print(
            f"FAIL: mask {mask:#04x}, {len(bad)} mismatching elements; "
            f"first {i}: got {got[i]}, want {expected[i]}",
            file=sys.stderr,
        )
        return 1

    writers = [g for g in range(groups) if _modes(mask)[g] & MODE_WRITE]
    print(
        f"PASS: mask {mask:#04x}, chain ends {writers}, "
        f"output {got[:, 0, 0, 0].tolist()}"
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mask",
        type=lambda value: int(value, 0),
        default=None,
        help="runtime chain mask (bit g forwards group g east)",
    )
    args = parser.parse_args(argv)

    masks = DEFAULT_MASKS if args.mask is None else (args.mask,)
    limit = 1 << (CONFIG.groups - 1)
    for mask in masks:
        if not 0 <= mask < limit:
            parser.error(f"--mask must fit in {CONFIG.groups - 1} bits")
    for mask in masks:
        rc = run_mask(mask)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
