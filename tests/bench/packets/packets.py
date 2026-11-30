#!/usr/bin/env python3
"""Stage 2: one-column packetized dataflow with a broadcast slot-control flow.

The next production flow gives each shim tile one DMA channel to the weight
stream.  The second channel must carry inputs, config and the overlay control
packets.  This probe builds the smallest useful column:

    shim -> MemTile -> 4 compute tiles

with weights on a circuit-switched MM2S channel and inputs/config on a
packet-switched MM2S channel.  A single broadcast packet flow on the input shim
channel covers the four TileControl ports, so the slot-control stream shares the
input channel instead of asking for a third shim channel and instead of using
one packet rule per compute row.

The channel-map worker only acquires and releases objects; packets_run.py runs
the same topology with a copy kernel.  The control DMA is in the main device so
the runtime sequence can await it; slot_run.cc verifies the write.

Usage::

    python tests/bench/packets/packets.py
    python tests/bench/packets/packets.py --out map.mlir
    python tests/bench/packets/packets.py --mlir        # only emit the Iron IR
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.dialects._aie_enum_gen import AIETileType
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
WORK_ROOT = HERE / "build"

BF16 = np.dtype[bfloat16]
BF16_ITEMSIZE = np.dtype(bfloat16).itemsize
COLUMN = 0
COMPUTES = 4
REPS = 1

SHIM_ROW = 0
MEM_ROW = 1
CORE_ROW0 = 2

# flow.py's default tile payloads, reduced to one column.
WEIGHT_BYTES = 8192
INPUT_BYTES = 4096
ACCUM_BYTES = 16384
DEPTH = 2

CONTROL_PKT_ID = 20
SLOT_ALLOC = "ctrlpkt_col0_mm2s_chan1"
SLOT_OVERLAY = "slot_overlay"
SCRATCH_PM = 0x23000


def device() -> NPU2:
    return NPU2()


def build_program() -> iron.Program:
    weight_elems = WEIGHT_BYTES // BF16_ITEMSIZE
    input_elems = INPUT_BYTES // BF16_ITEMSIZE
    band_elems = ACCUM_BYTES // 4
    output_elems = band_elems
    group_weight_elems = COMPUTES * weight_elems
    group_output_elems = COMPUTES * output_elems

    weight_ty = np.ndarray[(weight_elems,), BF16]
    group_weight_ty = np.ndarray[(group_weight_elems,), BF16]
    input_ty = np.ndarray[(input_elems,), BF16]
    output_ty = np.ndarray[(output_elems,), BF16]
    group_output_ty = np.ndarray[(group_output_elems,), BF16]

    shim = Tile(col=COLUMN, row=SHIM_ROW, tile_type=AIETileType.ShimNOCTile)
    mem = Tile(col=COLUMN, row=MEM_ROW, tile_type=AIETileType.MemTile)
    comps = [
        Tile(col=COLUMN, row=CORE_ROW0 + i, tile_type=AIETileType.CoreTile)
        for i in range(COMPUTES)
    ]

    # One circuit weight stream.  The port is pinned so the channel map is
    # explicit; allocation still owns the exact channel number.
    weight_l2 = iron.ObjectFifo(
        group_weight_ty, name="w0", depth=DEPTH
    )
    weight_l1 = weight_l2.cons(depth=DEPTH).split(
        offsets=[i * weight_elems for i in range(COMPUTES)],
        tile=mem,
        obj_types=[weight_ty] * COMPUTES,
        depths=[DEPTH] * COMPUTES,
        names=[f"w0_{i}" for i in range(COMPUTES)],
    )

    # Inputs and config share this FIFO.  Packet switching is what lets the
    # column control overlay share the shim MM2S channel.
    input_l2 = iron.ObjectFifo(
        input_ty,
        name="x0",
        depth=DEPTH,
        transport=iron.Transport.dma(packet=iron.Packet()),
    )
    input_l1 = input_l2.cons(depth=DEPTH).forward(
        tile=mem,
        obj_type=input_ty,
        depth=DEPTH,
        name="x0_l2",
    )

    output_l2 = iron.ObjectFifo(group_output_ty, name="y0", depth=1)
    output_l1 = output_l2.prod().join(
        offsets=[i * output_elems for i in range(COMPUTES)],
        tile=mem,
        obj_types=[output_ty] * COMPUTES,
        depths=[DEPTH] * COMPUTES,
        names=[f"y0_{i}" for i in range(COMPUTES)],
    )

    def compute(weight_cons, input_cons, output_prod):
        for _ in range_(REPS):
            weight_cons.acquire(1)
            input_cons.acquire(1)
            output_prod.acquire(1)
            weight_cons.release(1)
            input_cons.release(1)
            output_prod.release(1)

    workers = [
        iron.Worker(
            compute,
            [
                weight_l1[i].cons(depth=DEPTH),
                input_l1.cons(depth=DEPTH),
                output_l1[i].prod(),
            ],
            tile=comps[i],
        )
        for i in range(COMPUTES)
    ]

    weight_tap = TensorAccessPattern(
        [group_weight_elems],
        0,
        [1, group_weight_elems],
        [group_weight_elems, 1],
    )
    input_tap = TensorAccessPattern(
        [input_elems],
        0,
        [1, input_elems],
        [input_elems, 1],
    )
    output_tap = TensorAccessPattern(
        [group_output_elems],
        0,
        [COMPUTES, output_elems],
        [output_elems, 1],
    )

    weight_prod = weight_l2.prod(tile=shim, port=iron.Port.dma(0))
    input_prod = input_l2.prod(tile=shim, port=iron.Port.dma(1))
    output_cons = output_l2.cons(tile=shim)

    def sequence(weight_src, input_src, output_dst, weight_prods, input_prods,
                 output_cons):
        for _ in range_(REPS):
            tg = iron.TaskGroup()
            input_prods.fill(input_src, tap=input_tap, group=tg, wait=True)
            weight_prods.fill(weight_src, tap=weight_tap, group=tg, wait=True)
            output_cons.drain(
                output_dst, tap=output_tap, group=tg, wait=True
            )
            tg.finish()

    runtime = iron.Runtime(
        sequence,
        [
            np.ndarray[(group_weight_elems,), BF16],
            np.ndarray[(input_elems,), BF16],
            np.ndarray[(group_output_elems,), BF16],
            weight_prod,
            input_prod,
            output_cons,
        ],
    )
    return iron.Program(device(), runtime, workers)


def read_words(path: Path) -> list[int]:
    data = path.read_bytes()
    return list(struct.unpack("<%dI" % (len(data) // 4), data))


def _env() -> dict:
    env = os.environ.copy()
    site = Path(sysconfig.get_paths()["purelib"])
    env["PATH"] = (
        str(site / "mlir_aie" / "bin")
        + ":"
        + env.get("PATH", "")
    )
    return env


def _run(args: list[str], cwd: Path, quiet: bool = False) -> str:
    try:
        proc = subprocess.run(
            args,
            cwd=cwd,
            env=_env(),
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as err:
        sys.stderr.write(err.stdout or "")
        sys.stderr.write(err.stderr or "")
        raise
    if not quiet and proc.stderr:
        sys.stderr.write(proc.stderr)
    return proc.stdout


def _parity(word: int) -> int:
    return 1 if bin(word & 0x7FFFFFFF).count("1") % 2 == 0 else 0


def _stream_header(pkt_id: int) -> int:
    word = pkt_id & 0xFF
    return word | (_parity(word) << 31)


def _control_header(address: int, beats: int) -> int:
    word = ((beats & 0x3) << 20) | (address & 0xFFFFF)
    return word | (_parity(word) << 31)


def control_blob() -> list[int]:
    """One broadcast packet: stream header, control header, four data words."""
    return [
        _stream_header(CONTROL_PKT_ID),
        _control_header(SCRATCH_PM, 3),
        0x5A5A0000,
        0x5A5A0001,
        0x5A5A0002,
        0x5A5A0003,
    ]


def add_main_control(text: str) -> str:
    """Add the control flow, allocation and host DMA to the placed design.

    The allocation must be in the main device: the runtime sequence's
    ``dma_wait`` cannot resolve a symbol that lives only in an appended overlay
    device.  The flow and the input FIFO share MM2S 1 through the explicit
    shareable annotation.
    """
    dests = "\n".join(
        f"      aie.packet_dest<%tile_0_{CORE_ROW0 + i}, TileControl : 0>"
        for i in range(COMPUTES)
    )
    flow = f"""    aie.packet_flow({CONTROL_PKT_ID}) {{
      aie.packet_source<%shim_noc_tile_0_0, DMA : 1>
{dests}
    }}
    aie.shim_dma_allocation @{SLOT_ALLOC}(%shim_noc_tile_0_0, MM2S, 1) {{
      aie.is_ctrl_pkt_overlay,
      aie.shareable_with = [@x0__prod__dma]
    }}
"""
    idx = text.find("    aie.runtime_sequence(")
    if idx < 0:
        raise RuntimeError("could not find the runtime sequence")
    text = text[:idx] + flow + text[idx:]
    seq = "aie.runtime_sequence(%arg0: memref<16384xbf16>, %arg1: memref<2048xbf16>, %arg2: memref<16384xbf16>)"
    if seq not in text:
        raise RuntimeError("could not find the runtime sequence signature")
    text = text.replace(
        seq,
        "aie.runtime_sequence(%arg0: memref<16384xbf16>, "
        "%arg1: memref<2048xbf16>, %arg2: memref<16384xbf16>, "
        "%ctrl: memref<6xi32>)",
    )
    needle = "        aiex.dma_free_task(%2)\n      }\n    }"
    repl = (
        "        aiex.dma_free_task(%2)\n      }\n"
        "      %cz = arith.constant 0 : i64\n"
        "      %co = arith.constant 1 : i64\n"
        "      %c6 = arith.constant 6 : i64\n"
        "      aiex.npu.dma_memcpy_nd(%ctrl[%cz, %cz, %cz, %cz] "
        "[%co, %co, %co, %c6] [%cz, %cz, %cz, %co]) "
        "{id = 3 : i64, issue_token = true, "
        f"metadata = @{SLOT_ALLOC}}} : memref<6xi32>\n"
        f"      aiex.npu.dma_wait {{symbol = @{SLOT_ALLOC}}}\n"
        "    }"
    )
    if needle not in text:
        raise RuntimeError("could not find the runtime sequence loop end")
    return text.replace(needle, repl)


def channel_map(mlir: Path, out: Path) -> str:
    """Allocate channels on the placed control design."""
    _run(
        [
            "aie-opt",
            "--aie-objectfifo-split",
            "--aie-annotate-shim-sharing",
            "--aie-assign-packet-ids",
            "--aie-objectfifo-allocate",
            str(mlir),
            "-o",
            str(out),
        ],
        cwd=mlir.parent,
    )
    return out.read_text()


def parse_allocations(text: str) -> list[dict]:
    allocs: dict[str, dict] = {}
    pattern = re.compile(
        r"aie\.shim_dma_allocation\s+@([A-Za-z0-9_]+)\("
        r".*?MM2S,\s*(\d+)(?:\s*,\s*<pkt_id\s*=\s*(\d+)>)?\)(.*)"
    )
    for line in text.splitlines():
        m = pattern.search(line)
        if not m:
            continue
        name = m.group(1)
        entry = {
            "name": name,
            "dir": "MM2S",
            "channel": int(m.group(2)),
            "pkt_id": int(m.group(3)) if m.group(3) else None,
            "tail": m.group(4).strip(),
            "line": line.strip(),
        }
        # The imported overlay leaves a second copy of the control allocation
        # in the standalone overlay device.  Keep the annotated copy from the
        # real device.
        if name in allocs and "shareable_with = []" in entry["tail"]:
            continue
        allocs[name] = entry
    return list(allocs.values())


def report(allocs: list[dict]) -> bool:
    if not allocs:
        print("no shim MM2S allocations found")
        return False
    print("shim MM2S allocations:")
    for a in allocs:
        pkt = "-" if a["pkt_id"] is None else str(a["pkt_id"])
        print(
            f"  {a['name']:<28} channel {a['channel']}  pkt_id {pkt}  "
            f"{a['tail']}"
        )

    weights = [a for a in allocs if a["name"].startswith("w0")]
    inputs = [a for a in allocs if a["name"].startswith("x0")]
    control = [a for a in allocs if a["name"].startswith(SLOT_ALLOC)]
    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        if not cond:
            print(f"FAIL: {msg}")
            ok = False

    check(len(weights) == 1, f"expected one weight allocation, got {weights}")
    check(len(inputs) == 1, f"expected one input allocation, got {inputs}")
    check(len(control) == 1, f"expected one control allocation, got {control}")
    if weights and inputs and control:
        w, x, c = weights[0], inputs[0], control[0]
        check(w["pkt_id"] is None, "weight stream must stay circuit-switched")
        check(x["pkt_id"] is not None, "input stream must be packet-switched")
        check(
            x["channel"] != w["channel"],
            "weights and inputs must be on different shim channels",
        )
        check(
            c["channel"] == x["channel"],
            "control overlay must share the packet input channel",
        )
        check(
            c["channel"] != w["channel"],
            "control overlay must not use the weight channel",
        )
        check(
            "@x0__shim_alloc" in c["tail"] or "@x0__prod__dma" in c["tail"],
            "control overlay must be annotated shareable with the input FIFO",
        )
        print(
            f"channel map: weights MM2S {w['channel']} circuit; "
            f"inputs MM2S {x['channel']} pkt {x['pkt_id']}; "
            f"control MM2S {c['channel']} shares the packet channel"
        )
    print("channel map: " + ("ok" if ok else "FAILED"))
    return ok


def compile_dataflow(mlir: Path) -> Path:
    """Compile the packetized dataflow with its main-device control flow."""
    out = WORK_ROOT / "compile"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "dataflow.mlir").write_bytes(mlir.read_bytes())
    _run(
        [
            "aiecc",
            "--get-xclbin",
            "--get-npu-insts",
            "--xclbin-name=aie.xclbin",
            "--npu-insts-name=insts.bin",
            "dataflow.mlir",
        ],
        cwd=out,
        quiet=True,
    )
    return out


def append_control_polls(insts: Path, out: Path) -> int:
    """Append one maskpoll per scratch word in each of the four tiles."""
    words = read_words(insts)
    polls = 0
    for row in range(CORE_ROW0, CORE_ROW0 + COMPUTES):
        base = (COLUMN << 25) | (row << 20)
        for k, value in enumerate(control_blob()[2:]):
            words += [
                4, 0, base | (SCRATCH_PM + 4 * k), 0, value, 0xFFFFFFFF, 28
            ]
            polls += 1
    words[2] += polls
    words[3] = len(words) * 4
    out.write_bytes(b"".join(w.to_bytes(4, "little") for w in words))
    return polls


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mlir",
        action="store_true",
        help="write only the Iron MLIR and stop",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write the mapped MLIR here (default: build/channel_map.mlir)",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="skip the full aiecc compile",
    )
    args = parser.parse_args()

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    program = build_program()
    mlir = program.resolve_program()
    iron_path = WORK_ROOT / "input.mlir"
    iron_path.write_text(str(mlir))
    print(f"wrote {iron_path}")
    if args.mlir:
        return 0

    placed = WORK_ROOT / "placed.mlir"
    _run(
        ["aie-opt", "--aie-place-tiles", str(iron_path), "-o", str(placed)],
        cwd=WORK_ROOT,
    )
    print(f"wrote {placed}")

    control_path = WORK_ROOT / "control.bin"
    control_path.write_bytes(
        b"".join(w.to_bytes(4, "little") for w in control_blob())
    )
    print(f"wrote {control_path}")

    dataflow = WORK_ROOT / "dataflow.mlir"
    dataflow.write_text(add_main_control(placed.read_text()))
    print(f"wrote {dataflow}")

    out = args.out or WORK_ROOT / "channel_map.mlir"
    text = channel_map(dataflow, out)
    print(f"wrote {out}")
    allocs = parse_allocations(text)
    ok = report(allocs)
    print(
        "control: one broadcast rule on the shared packet input channel; "
        "the control DMA is in the main device so its dma_wait resolves."
    )
    if not ok:
        return 1
    if args.no_compile:
        return 0
    compiled = compile_dataflow(dataflow)
    verify = compiled / "insts_verify.bin"
    polls = append_control_polls(compiled / "insts.bin", verify)
    print(f"compiled control design: {compiled / 'aie.xclbin'}")
    print(f"wrote {verify} ({polls} maskpolls)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
