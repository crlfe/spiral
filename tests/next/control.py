"""Exercise control-packet writes to compute-tile program memory.

The data broadcast routes use packet IDs 0 and 1. This test builds the same
pinned design with a tiny executable slot at 0x21000 on every compute tile:

- packet ID 2, one stream per group, writes that group's slot image; the
  following input-broadcast fill releases the group's compute tiles;
- packet ID 3, one global stream from group 0's shim, does the same for all 32
  compute tiles.

The compute worker waits on the input broadcast that follows the slot stream,
calls the slot, adds one word from that broadcast to the result, and releases
its output. The control worker drains the output and repeats the
reprogram-and-run loop. Per-group images carry different constants, so a
group-mode run also checks that groups can be programmed differently.

The slot write happens while the worker is blocked on the input broadcast,
which is the safe form.
Without ``--run`` the script checks the pinned control routes. ``--mlir-route``
emits that structural module; ``--mlir-pm`` emits the PM-slot module.

    python tests/next/control.py
    python tests/next/control.py --mlir-route out.mlir
    python tests/next/control.py --mlir-pm out.mlir
    python tests/next/control.py --run
    python tests/next/control.py --run --bcast all
    python tests/next/control.py --run --rounds 2
"""

from __future__ import annotations

import argparse
import struct
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.utils import config as aie_config

SRC_NEXT = Path(__file__).resolve().parents[2] / "src" / "next" / "npu"
if str(SRC_NEXT) not in sys.path:
    sys.path.insert(0, str(SRC_NEXT))

from design import (
    BCAST_ALL_CTRL_PACKET_ID,
    BCAST_CTRL_PACKET_ID,
    RING_SLOTS,
    ComputeContext,
    ControlContext,
    Design,
    DesignConfig,
)
from pinned import encode_control_packet

# The slot only needs 16 words. A 1 KiB output object was overkill; use the
# smallest legal object, 64 B = 16 words. The 64-byte transport quantum sets
# the floor.
CONFIG = DesignConfig(
    input_bcast_bytes=64,
    input_split_bytes=64,
    output_bytes=64,
)
CONTROL_WORDS = 16
ROUNDS = 4

# The slot lives in the free part of the 16 KiB program memory. This assumes
# the resident core image ends below SLOT_BASE. For this test's stub the
# compiled .text is about 0x200-0x2c0 bytes, leaving roughly 15 KiB free, and
# the slot image itself is under 1 KiB. The compute stub also assumes the
# output object has CONFIG.output_words words and the broadcast object has at
# least one word.
SLOT_BASE = 0x21000

# Per-round constants. Both the slot image and the broadcast word vary.
SLOT_SEED = 0xA000
BCAST_SEED = 0x1000
STEP = 0x100


def _run_tool(args: list[str], cwd: Path) -> None:
    try:
        subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as err:
        sys.stderr.write(err.stdout or "")
        sys.stderr.write(err.stderr or "")
        raise


@cache
def _slot_image(value: int) -> tuple[int, ...]:
    """Compile a tiny slot_entry at SLOT_BASE and return its PM words."""
    out_words = CONFIG.output_words
    source = f"""
#include <stdint.h>
extern "C" void slot_entry(int32_t *out) {{
    for (int i = 0; i < {out_words}; ++i) out[i] = {value} + i;
}}
"""
    script = (
        f"SECTIONS {{\n  . = {SLOT_BASE:#x};\n  .text : {{ *(.text.slot_entry) }}\n}}\n"
    )
    with tempfile.TemporaryDirectory(prefix="spiral_pm_") as tmp:
        tmp = Path(tmp)
        (tmp / "slot.cc").write_text(source)
        (tmp / "slot.ld").write_text(script)
        _run_tool(
            [
                aie_config.peano_cxx_path(),
                "--target=aie2p-none-unknown-elf",
                "-O2",
                "-ffunction-sections",
                "-c",
                "slot.cc",
                "-o",
                "slot.o",
            ],
            tmp,
        )
        _run_tool(
            [
                aie_config.peano_linker_path(),
                "-T",
                "slot.ld",
                "slot.o",
                "-o",
                "slot.elf",
            ],
            tmp,
        )
        data = (tmp / "slot.elf").read_bytes()

    e_phoff = struct.unpack_from("<I", data, 28)[0]
    e_phentsize = struct.unpack_from("<H", data, 42)[0]
    e_phnum = struct.unpack_from("<H", data, 44)[0]
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, p_offset, _vaddr, p_paddr, p_filesz = struct.unpack_from(
            "<IIIII", data, off
        )
        if p_type == 1 and p_paddr == SLOT_BASE:
            payload = data[p_offset : p_offset + p_filesz]
            payload += b"\0" * (-len(payload) % 4)
            return struct.unpack(f"<{len(payload) // 4}I", payload)
    raise RuntimeError(f"slot ELF has no segment at {SLOT_BASE:#x}")


def _code_value(r: int, g: int, broadcast_all: bool) -> int:
    return SLOT_SEED + STEP * r + (0 if broadcast_all else g)


def _add_value(r: int, g: int, broadcast_all: bool) -> int:
    return BCAST_SEED + STEP * r + (0 if broadcast_all else g)


def _rows(broadcast_all: bool, rounds: int) -> int:
    return rounds if broadcast_all else rounds * CONFIG.groups


def _slot_layout(broadcast_all: bool, rounds: int):
    """Compile every slot image and return the padded stream geometry."""
    rows = _rows(broadcast_all, rounds)
    values = [
        _code_value(r, g, broadcast_all)
        for r in range(rounds)
        for g in range(1 if broadcast_all else CONFIG.groups)
    ]
    images = [_slot_image(value) for value in values]
    slot_words = max(4 * ((len(image) + 3) // 4) for image in images)
    # Each control packet carries its own stream header inline, exactly as the
    # program-memory PoC does; the shim BD itself must not add one.
    stream_words = (slot_words // 4) * 6
    return images, slot_words, stream_words, rows


def _slot_stream(image: tuple[int, ...], slot_words: int, packet_id: int) -> list[int]:
    words = list(image)
    words += [0] * (slot_words - len(words))
    stream: list[int] = []
    for k in range(0, slot_words, 4):
        stream.extend(
            encode_control_packet(packet_id, SLOT_BASE + 4 * k, words[k : k + 4])
        )
    return stream


def build(config: DesignConfig = CONFIG):
    """Build a module whose control sequence fills both control routes."""
    design = Design(config)
    words_ty = np.ndarray[(CONTROL_WORDS,), np.dtype[np.int32]]

    def control(ctx: ControlContext, words):
        task_group = iron.TaskGroup()
        ctx.control_broadcast_all.fill(words, group=task_group)
        for group in ctx.groups:
            group.control_bcast.fill(words, group=task_group)
        task_group.finish()

    def compute(ctx: ComputeContext, split_receive):
        pass

    return design.build(control, [words_ty], compute, [])


def build_pm(
    broadcast_all: bool = False,
    rounds: int = ROUNDS,
):
    """Build a module that reprograms and runs the compute-tile PM slot."""
    design = Design(CONFIG)

    groups = CONFIG.groups
    n = CONFIG.computes_per_group
    out_w = CONFIG.output_words
    bc_w = CONFIG.input_bcast_words
    _, _, stream_words, rows = _slot_layout(broadcast_all, rounds)

    pm_ty = np.ndarray[(rows * stream_words,), np.dtype[np.uint32]]
    bcast_host_ty = np.ndarray[(rows * bc_w,), np.dtype[np.int32]]
    out_ty = np.ndarray[(rounds * groups * n * out_w,), np.dtype[np.int32]]
    bcast_ty = np.ndarray[(bc_w,), np.dtype[np.int32]]
    object_ty = np.ndarray[(out_w,), np.dtype[np.int32]]

    slot_kernel = iron.ExternalFunction(
        "pm_slot",
        arg_types=[bcast_ty, object_ty],
        source_string=f"""
#include <stdint.h>
extern "C" void pm_slot(const int32_t *bcast, int32_t *out) {{
    ((void (*)(int32_t *)){SLOT_BASE})(out);
    int32_t add = bcast[0];
    for (int i = 0; i < {out_w}; ++i) out[i] += add;
}}
""",
    )

    def compute(ctx: ComputeContext, split_receive, kernel):
        for r in range(rounds):
            bcast = ctx.input_bcast[r % RING_SLOTS]
            out = ctx.output[r % RING_SLOTS]
            bcast.cons.acquire(1)
            out.prod.acquire(1)
            kernel(bcast.buf, out.buf)
            out.cons.release(1)
            bcast.prod.release(1)

    pm_taps = [
        TensorAccessPattern(
            [rows * stream_words],
            row * stream_words,
            [stream_words],
            [1],
        )
        for row in range(rows)
    ]
    bcast_taps = [
        TensorAccessPattern([rows * bc_w], row * bc_w, [bc_w], [1])
        for row in range(rows)
    ]
    total_out = rounds * groups * n * out_w
    out_taps = [
        [
            TensorAccessPattern(
                [total_out],
                (r * groups + g) * n * out_w,
                [n, out_w],
                [out_w, 1],
            )
            for g in range(groups)
        ]
        for r in range(rounds)
    ]

    def control(ctx: ControlContext, pm_src, bcast_src, out_dst):
        for r in range(rounds):
            task_group = iron.TaskGroup()
            if broadcast_all:
                # The PM stream carries its own stream headers, so use a raw
                # fill instead of packet mode. It is issued before the
                # broadcast fill; the broadcast is the worker's release.
                ctx.control_broadcast_all.fill_raw(
                    pm_src,
                    tap=pm_taps[r],
                    group=task_group,
                    wait=True,
                )
                ctx.broadcast_all.fill(
                    bcast_src,
                    tap=bcast_taps[r],
                    group=task_group,
                    wait=True,
                )
            else:
                for g, group in enumerate(ctx.groups):
                    row = r * groups + g
                    group.control_bcast.fill_raw(
                        pm_src,
                        tap=pm_taps[row],
                        group=task_group,
                        wait=True,
                    )
                    group.input_bcast.fill(
                        bcast_src,
                        tap=bcast_taps[row],
                        group=task_group,
                        wait=True,
                    )
            for group, taps in zip(ctx.groups, out_taps[r]):
                group.output.drain(
                    out_dst,
                    tap=taps,
                    group=task_group,
                    wait=True,
                )
            task_group.finish()

    return design.build(
        control,
        [pm_ty, bcast_host_ty, out_ty],
        compute,
        [slot_kernel],
    )


@iron.jit(use_cache=False)
def pm_test(
    pm: iron.In,
    bcast: iron.In,
    out: iron.Out,
    *,
    broadcast_all: iron.CompileTime[int] = 0,
    rounds: iron.CompileTime[int] = ROUNDS,
):
    return build_pm(bool(broadcast_all), rounds)


def run_pm(broadcast_all: bool, rounds: int) -> int:
    groups = CONFIG.groups
    n = CONFIG.computes_per_group
    out_w = CONFIG.output_words
    bc_w = CONFIG.input_bcast_words
    images, slot_words, stream_words, rows = _slot_layout(broadcast_all, rounds)

    pm_np = np.zeros((rows, stream_words), dtype=np.uint32)
    bcast_np = np.zeros((rows, bc_w), dtype=np.int32)
    packet_id = BCAST_ALL_CTRL_PACKET_ID if broadcast_all else BCAST_CTRL_PACKET_ID
    row = 0
    for r in range(rounds):
        for g in range(1 if broadcast_all else groups):
            pm_np[row] = _slot_stream(images[row], slot_words, packet_id)
            bcast_np[row, 0] = _add_value(r, g, broadcast_all)
            row += 1

    out = iron.zeros((rounds * groups * n * out_w,), dtype=np.int32)
    pm_test(
        iron.tensor(pm_np.reshape(-1)),
        iron.tensor(bcast_np.reshape(-1)),
        out,
        broadcast_all=int(broadcast_all),
        rounds=rounds,
    )

    got = out.numpy().reshape(rounds, groups, n, out_w)
    expected = np.zeros_like(got)
    for r in range(rounds):
        for g in range(groups):
            code = _code_value(r, g, broadcast_all)
            add = _add_value(r, g, broadcast_all)
            expected[r, g, :, :] = code + add + np.arange(out_w)

    bad = np.argwhere(got != expected)
    if bad.size:
        i = tuple(int(x) for x in bad[0])
        print(
            f"FAIL: {len(bad)} mismatching elements; "
            f"first {i}: got {got[i]}, want {expected[i]}",
            file=sys.stderr,
        )
        return 1

    mode = "all" if broadcast_all else "group"
    noun = "round" if rounds == 1 else "rounds"
    print(
        f"PASS: {mode} control packets reprogrammed the slot for "
        f"{rounds} {noun} on {groups * n} compute tiles"
    )
    return 0


def check(module) -> None:
    text = str(module)
    groups = CONFIG.groups
    computes = CONFIG.computes_per_group

    control_masters = text.count("masterset(TileControl : 0")
    group_fills = text.count(f"pkt_id = {BCAST_CTRL_PACKET_ID}")
    all_fills = text.count(f"pkt_id = {BCAST_ALL_CTRL_PACKET_ID}")
    packet_flows = text.count("aie.packet_flow(")
    memtile_bcast = sum(f"g{g}_mt_input_bcast_buf0" in text for g in range(groups))

    assert control_masters == groups * computes, (
        f"expected {groups * computes} TileControl mastersets, got {control_masters}"
    )
    assert memtile_bcast == groups, (
        f"expected {groups} MemTile broadcast rings, got {memtile_bcast}"
    )
    assert group_fills >= groups, (
        f"expected at least {groups} per-group control fills, got {group_fills}"
    )
    assert all_fills >= 1, "expected a global control fill"
    assert packet_flows == 0, (
        f"expected pinned routing with no packet_flow ops, got {packet_flows}"
    )
    print(
        f"PASS: {groups} per-group control routes, one global route, "
        f"{control_masters} TileControl mastersets, "
        f"{memtile_bcast} MemTile bcast rings"
    )


def _emit_mlir(module, path: str) -> None:
    text = str(module)
    if path == "-":
        print(text)
    else:
        Path(path).write_text(text)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mlir-route",
        nargs="?",
        const="-",
        metavar="PATH",
        default=None,
        help="emit the structural control-route MLIR; optional PATH",
    )
    parser.add_argument(
        "--mlir-pm",
        nargs="?",
        const="-",
        metavar="PATH",
        default=None,
        help="emit the PM-slot MLIR; optional PATH",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="program the PM slot, run the loop, and check the output",
    )
    parser.add_argument(
        "--bcast",
        choices=("group", "all"),
        default="group",
        help="program groups separately, or one group-0 stream to all tiles",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=ROUNDS,
        help=f"reprogram-and-run rounds (default: {ROUNDS})",
    )
    args = parser.parse_args(argv)

    if args.rounds < 1:
        parser.error("--rounds must be positive")
    modes = [
        args.run,
        args.mlir_route is not None,
        args.mlir_pm is not None,
    ]
    if sum(modes) > 1:
        parser.error("--run, --mlir-route, and --mlir-pm are mutually exclusive")

    if args.run:
        return run_pm(args.bcast == "all", args.rounds)
    if args.mlir_pm is not None:
        module = build_pm(args.bcast == "all", args.rounds)
        _emit_mlir(module, args.mlir_pm)
        return 0

    module = build()
    if args.mlir_route is not None:
        _emit_mlir(module, args.mlir_route)
        return 0

    check(module)
    return 0


if __name__ == "__main__":
    sys.exit(main())
