#!/usr/bin/env python3
"""Eight-column packetized dataflow with one broadcast control stream per column.

This is the scale-out of the one-column control design: eight shim tiles, each
with weights on a circuit MM2S channel and inputs on the packet-switched channel;
one control packet flow per shim shares that input channel and writes the slot
scratch in the column's four compute tiles.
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
WORK_ROOT = HERE / "build" / "scale"

BF16 = np.dtype[bfloat16]
BF16_ITEMSIZE = np.dtype(bfloat16).itemsize
INT32 = np.dtype[np.int32]
COLUMNS = 8
COMPUTES = 4
REPS = 1
SHIM_ROW = 0
MEM_ROW = 1
CORE_ROW0 = 2
WEIGHT_BYTES = 8192
INPUT_BYTES = 4096
DEPTH = 2
CONTROL_PKT_ID = 20
SCRATCH_PM = 0x23000
CONTROL_WORDS = 6


def _parity(word: int) -> int:
    return 1 if bin(word & 0x7FFFFFFF).count("1") % 2 == 0 else 0


def _stream_header(pkt_id: int) -> int:
    word = pkt_id & 0xFF
    return word | (_parity(word) << 31)


def _control_header(address: int, beats: int) -> int:
    word = ((beats & 0x3) << 20) | (address & 0xFFFFF)
    return word | (_parity(word) << 31)


def control_blob() -> list[int]:
    return [
        _stream_header(CONTROL_PKT_ID),
        _control_header(SCRATCH_PM, 3),
        0x5A5A0000,
        0x5A5A0001,
        0x5A5A0002,
        0x5A5A0003,
    ]


def build_program() -> iron.Program:
    weight_elems = WEIGHT_BYTES // BF16_ITEMSIZE
    input_elems = INPUT_BYTES // BF16_ITEMSIZE
    group_weight_elems = COMPUTES * weight_elems
    group_output_elems = COMPUTES * input_elems

    weight_ty = np.ndarray[(weight_elems,), BF16]
    group_weight_ty = np.ndarray[(group_weight_elems,), BF16]
    input_ty = np.ndarray[(input_elems,), BF16]
    group_output_ty = np.ndarray[(group_output_elems,), BF16]

    shims = [
        Tile(col=c, row=SHIM_ROW, tile_type=AIETileType.ShimNOCTile)
        for c in range(COLUMNS)
    ]
    mems = [
        Tile(col=c, row=MEM_ROW, tile_type=AIETileType.MemTile)
        for c in range(COLUMNS)
    ]
    comps = [
        [
            Tile(col=c, row=CORE_ROW0 + i, tile_type=AIETileType.CoreTile)
            for i in range(COMPUTES)
        ]
        for c in range(COLUMNS)
    ]

    weight_l2, weight_l1 = [], []
    input_l2, input_l1 = [], []
    output_l2, output_l1 = [], []
    for c in range(COLUMNS):
        wl2 = iron.ObjectFifo(group_weight_ty, name=f"w{c}", depth=DEPTH)
        weight_l2.append(wl2)
        weight_l1.append(
            wl2.cons(depth=DEPTH).split(
                offsets=[i * weight_elems for i in range(COMPUTES)],
                tile=mems[c],
                obj_types=[weight_ty] * COMPUTES,
                depths=[DEPTH] * COMPUTES,
                names=[f"w{c}_{i}" for i in range(COMPUTES)],
            )
        )
        xl2 = iron.ObjectFifo(
            input_ty,
            name=f"x{c}",
            depth=DEPTH,
            transport=iron.Transport.dma(packet=iron.Packet()),
        )
        input_l2.append(xl2)
        input_l1.append(
            xl2.cons(depth=DEPTH).forward(
                tile=mems[c],
                obj_type=input_ty,
                depth=DEPTH,
                name=f"x{c}_l2",
            )
        )
        yl2 = iron.ObjectFifo(group_output_ty, name=f"y{c}", depth=1)
        output_l2.append(yl2)
        output_l1.append(
            yl2.prod().join(
                offsets=[i * input_elems for i in range(COMPUTES)],
                tile=mems[c],
                obj_types=[input_ty] * COMPUTES,
                depths=[DEPTH] * COMPUTES,
                names=[f"y{c}_{i}" for i in range(COMPUTES)],
            )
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
                weight_l1[c][i].cons(depth=DEPTH),
                input_l1[c].cons(depth=DEPTH),
                output_l1[c][i].prod(),
            ],
            tile=comps[c][i],
        )
        for c in range(COLUMNS)
        for i in range(COMPUTES)
    ]

    weight_taps = [
        TensorAccessPattern(
            [COLUMNS * group_weight_elems],
            c * group_weight_elems,
            [1, group_weight_elems],
            [group_weight_elems, 1],
        )
        for c in range(COLUMNS)
    ]
    input_taps = [
        TensorAccessPattern(
            [COLUMNS * input_elems],
            c * input_elems,
            [1, input_elems],
            [input_elems, 1],
        )
        for c in range(COLUMNS)
    ]
    output_taps = [
        TensorAccessPattern(
            [COLUMNS * group_output_elems],
            c * group_output_elems,
            [COMPUTES, input_elems],
            [input_elems, 1],
        )
        for c in range(COLUMNS)
    ]

    weight_prods = [
        weight_l2[c].prod(tile=shims[c], port=iron.Port.dma(0))
        for c in range(COLUMNS)
    ]
    input_prods = [
        input_l2[c].prod(tile=shims[c], port=iron.Port.dma(1))
        for c in range(COLUMNS)
    ]
    output_cons = [output_l2[c].cons(tile=shims[c]) for c in range(COLUMNS)]

    def sequence(weight_src, input_src, output_dst, c0, c1, c2, c3, c4, c5,
                 c6, c7, weight_prods, input_prods, output_cons):
        for _ in range_(REPS):
            tg = iron.TaskGroup()
            for c in range(COLUMNS):
                input_prods[c].fill(
                    input_src, tap=input_taps[c], group=tg, wait=True
                )
                weight_prods[c].fill(
                    weight_src, tap=weight_taps[c], group=tg, wait=True
                )
                output_cons[c].drain(
                    output_dst, tap=output_taps[c], group=tg, wait=True
                )
            tg.finish()

    runtime = iron.Runtime(
        sequence,
        [
            np.ndarray[(COLUMNS * group_weight_elems,), BF16],
            np.ndarray[(COLUMNS * input_elems,), BF16],
            np.ndarray[(COLUMNS * group_output_elems,), BF16],
            *[np.ndarray[(CONTROL_WORDS,), INT32] for _ in range(COLUMNS)],
            weight_prods,
            input_prods,
            output_cons,
        ],
    )
    return iron.Program(NPU2(), runtime, workers)


def _env() -> dict:
    env = os.environ.copy()
    site = Path(sysconfig.get_paths()["purelib"])
    env["PATH"] = str(site / "mlir_aie" / "bin") + ":" + env.get("PATH", "")
    return env


def _run(args, cwd: Path, quiet: bool = False) -> str:
    try:
        proc = subprocess.run(
            args, cwd=cwd, env=_env(), check=True, capture_output=True, text=True
        )
    except subprocess.CalledProcessError as err:
        sys.stderr.write(err.stdout or "")
        sys.stderr.write(err.stderr or "")
        raise
    if not quiet and proc.stderr:
        sys.stderr.write(proc.stderr)
    return proc.stdout


def add_controls(text: str) -> str:
    """Add one broadcast control flow, allocation and DMA per column."""
    flows = []
    for c in range(COLUMNS):
        dests = "\n".join(
            f"      aie.packet_dest<%tile_{c}_{CORE_ROW0 + i}, TileControl : 0>"
            for i in range(COMPUTES)
        )
        flows.append(
            f"""    aie.packet_flow({CONTROL_PKT_ID}) {{
      aie.packet_source<%shim_noc_tile_{c}_0, DMA : 1>
{dests}
    }}
    aie.shim_dma_allocation @ctrlpkt_col{c}_mm2s_chan1(
        %shim_noc_tile_{c}_0, MM2S, 1) {{
      aie.is_ctrl_pkt_overlay,
      aie.shareable_with = [@x{c}__prod__dma]
    }}
"""
        )
    idx = text.find("    aie.runtime_sequence(")
    if idx < 0:
        raise RuntimeError("runtime sequence not found")
    text = text[:idx] + "".join(flows) + text[idx:]

    seq_start = text.find("    aie.runtime_sequence(")
    seq_end = text.find("\n    }", seq_start)
    if seq_end < 0:
        raise RuntimeError("runtime sequence end not found")
    ops = []
    for c in range(COLUMNS):
        arg = f"%arg{3 + c}"
        ops.append(
            f"""      %cz{c} = arith.constant 0 : i64
      %co{c} = arith.constant 1 : i64
      %c6_{c} = arith.constant 6 : i64
      aiex.npu.dma_memcpy_nd({arg}[%cz{c}, %cz{c}, %cz{c}, %cz{c}] """
            f"""[%co{c}, %co{c}, %co{c}, %c6_{c}] [%cz{c}, %cz{c}, %cz{c}, %co{c}]) """
            f"""{{id = {c + 3} : i64, issue_token = true, """
            f"""metadata = @ctrlpkt_col{c}_mm2s_chan1}} : memref<6xi32>
      aiex.npu.dma_wait {{symbol = @ctrlpkt_col{c}_mm2s_chan1}}
"""
        )
    return text[:seq_end] + "".join(ops) + text[seq_end:]


def channel_map(placed: Path, out: Path) -> str:
    _run(
        [
            "aie-opt",
            "--aie-objectfifo-split",
            "--aie-annotate-shim-sharing",
            "--aie-assign-packet-ids",
            "--aie-objectfifo-allocate",
            str(placed),
            "-o",
            str(out),
        ],
        cwd=placed.parent,
    )
    return out.read_text()


def parse_allocations(text: str) -> list[dict]:
    allocs = {}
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
            "channel": int(m.group(2)),
            "pkt_id": int(m.group(3)) if m.group(3) else None,
            "tail": m.group(4).strip(),
        }
        if name in allocs and "shareable_with = []" in entry["tail"]:
            continue
        allocs[name] = entry
    return list(allocs.values())


def report(allocs):
    controls = [a for a in allocs if a["name"].startswith("ctrlpkt_col")]
    weights = [a for a in allocs if a["name"].startswith("w")]
    inputs = [a for a in allocs if a["name"].startswith("x")]
    print(f"allocations: {len(weights)} weights, {len(inputs)} inputs, "
          f"{len(controls)} controls")
    ok = len(controls) == COLUMNS and len(weights) == COLUMNS and len(inputs) == COLUMNS
    for c in range(COLUMNS):
        ctl = next((a for a in controls if a["name"] == f"ctrlpkt_col{c}_mm2s_chan1"), None)
        w = next((a for a in weights if a["name"] == f"w{c}__shim_alloc"), None)
        x = next((a for a in inputs if a["name"] == f"x{c}__shim_alloc"), None)
        if not (ctl and w and x):
            print(f"  column {c}: missing allocation")
            ok = False
            continue
        if not (ctl["channel"] == x["channel"] and ctl["channel"] != w["channel"]):
            print(f"  column {c}: bad channels w{w['channel']} x{x['channel']} c{ctl['channel']}")
            ok = False
        if "shareable_with" not in ctl["tail"]:
            print(f"  column {c}: control is not shareable")
            ok = False
    print("channel map: " + ("ok" if ok else "FAILED"))
    return ok


def read_words(path: Path) -> list[int]:
    data = path.read_bytes()
    return list(struct.unpack("<%dI" % (len(data) // 4), data))


def append_polls(insts: Path, out: Path) -> int:
    words = read_words(insts)
    polls = 0
    for c in range(COLUMNS):
        for row in range(CORE_ROW0, CORE_ROW0 + COMPUTES):
            base = (c << 25) | (row << 20)
            for k, value in enumerate(control_blob()[2:]):
                words += [4, 0, base | (SCRATCH_PM + 4 * k), 0, value,
                          0xFFFFFFFF, 28]
                polls += 1
    words[2] += polls
    words[3] = len(words) * 4
    out.write_bytes(b"".join(w.to_bytes(4, "little") for w in words))
    return polls


def compile_design(mlir: Path) -> Path:
    out = WORK_ROOT / "compile"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "dataflow.mlir").write_bytes(mlir.read_bytes())
    _run(
        ["aiecc", "--get-xclbin", "--get-npu-insts", "--xclbin-name=aie.xclbin",
         "--npu-insts-name=insts.bin", "dataflow.mlir"],
        cwd=out,
        quiet=True,
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    program = build_program()
    mlir = program.resolve_program()
    iron = WORK_ROOT / "input.mlir"
    iron.write_text(str(mlir))
    print(f"wrote {iron}")

    placed = WORK_ROOT / "placed.mlir"
    _run(["aie-opt", "--aie-place-tiles", str(iron), "-o", str(placed)], cwd=WORK_ROOT)
    print(f"wrote {placed}")
    dataflow = WORK_ROOT / "dataflow.mlir"
    dataflow.write_text(add_controls(placed.read_text()))
    print(f"wrote {dataflow}")
    control = WORK_ROOT / "control.bin"
    control.write_bytes(b"".join(w.to_bytes(4, "little") for w in control_blob()))
    print(f"wrote {control}")

    mapped = WORK_ROOT / "channel_map.mlir"
    ok = report(parse_allocations(channel_map(dataflow, mapped)))
    print(f"wrote {mapped}")
    if not ok or args.no_compile:
        return 0 if ok else 1
    compiled = compile_design(dataflow)
    verify = compiled / "insts_verify.bin"
    polls = append_polls(compiled / "insts.bin", verify)
    print(f"compiled: {compiled / 'aie.xclbin'}")
    print(f"wrote {verify} ({polls} maskpolls)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
