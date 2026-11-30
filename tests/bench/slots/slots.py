#!/usr/bin/env python3
"""Build our own resident and two real dequant-mmul slot modules.

The slots use the real ``src/quants`` format kernels at 256x16, not the
production program.  Each is linked at its fixed slot base and must fit 4 KiB.
The resident is linked into a minimal core and must fit 8 KiB (4 KiB target).

Usage::

    python tests/bench/slots/slots.py
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from aie.iron import (
    Buffer, ExternalFunction, ObjectFifo, Port, Program, Runtime, Worker
)
from aie.iron.device import NPU2, Tile
from aie.utils import config as aie_config
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
QUANTS = HERE / "slot_entry.cc"
WORK_ROOT = HERE / "build"

SHIM = 0
CORE_ROW = 2
SLOT_A = 0x22000
SLOT_B = 0x23000
SLOT_BYTES = 0x1000
RESIDENT_BYTES = 0x2000

BF16 = np.dtype[bfloat16]
PACKED_TY = np.ndarray[(4096,), np.dtype[np.uint8]]
INPUT_TY = np.ndarray[(4096,), BF16]
OUT_TY = np.ndarray[(256,), np.dtype[np.float32]]

PEANO = Path(aie_config.peano_install_dir()) / "bin"
INCLUDES = [
    f"-I{aie_config.cxx_header_path()}",
    f"-I{ROOT / 'src'}",
]
FLAGS = [
    "--target=aie2p-none-unknown-elf",
    "-std=c++20",
    "-O2",
    "-DNDEBUG",
    "-D__AIE_API_AIE_ADF_HPP__",
    "-Wno-deprecated-declarations",
]


def _env() -> dict:
    env = os.environ.copy()
    env["PATH"] = (
        f"{PEANO}:{Path(aie_config.aiecc_path()).parent}:"
        f"{env.get('PATH', '')}"
    )
    return env


def _run(args, cwd: Path, quiet: bool = False) -> str:
    try:
        proc = subprocess.run(
            list(map(str, args)), cwd=cwd, env=_env(), check=True,
            capture_output=True, text=True,
        )
    except subprocess.CalledProcessError as err:
        sys.stderr.write(err.stdout or "")
        sys.stderr.write(err.stderr or "")
        raise
    if not quiet and proc.stderr:
        sys.stderr.write(proc.stderr)
    return proc.stdout


def _segments(path: Path):
    data = path.read_bytes()
    e_phoff = struct.unpack_from("<I", data, 28)[0]
    e_phentsize = struct.unpack_from("<H", data, 42)[0]
    e_phnum = struct.unpack_from("<H", data, 44)[0]
    out = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, p_offset, _vaddr, p_paddr, p_filesz = struct.unpack_from(
            "<IIIII", data, off
        )
        if p_type == 1:
            out.append((p_paddr, data[p_offset : p_offset + p_filesz]))
    return out


def build_resident() -> Path:
    out = WORK_ROOT / "resident.o"
    _run(
        [
            PEANO / "clang++",
            *FLAGS,
            *INCLUDES,
            "-ffunction-sections",
            "-c",
            HERE / "resident.cc",
            "-o",
            out,
        ],
        cwd=WORK_ROOT,
    )
    return out


def build_slot(name: str, fmt: str, base: int) -> dict:
    obj = WORK_ROOT / f"slot_{name}.o"
    elf = WORK_ROOT / f"slot_{name}.elf"
    ld = WORK_ROOT / f"slot_{name}.ld"
    _run(
        [
            PEANO / "clang++",
            *FLAGS,
            *INCLUDES,
            f"-DQUANTS_FORMAT={fmt}",
            "-DQUANTS_WEIGHTS_ROWS=256",
            "-DQUANTS_WEIGHTS_COLS=16",
            "-c",
            QUANTS,
            "-o",
            obj,
        ],
        cwd=WORK_ROOT,
    )
    ld.write_text(
        "SECTIONS {\n"
        f"  . = {hex(base)};\n"
        "  .text : { *(.text*) }\n"
        "}\n"
    )
    _run([PEANO / "ld.lld", "-T", ld, obj, "-o", elf], cwd=WORK_ROOT)
    segments = _segments(elf)
    if len(segments) != 1 or segments[0][0] != base:
        raise RuntimeError(f"{name}: expected one segment at {hex(base)}")
    payload = segments[0][1]
    used = len(payload)
    if used > SLOT_BYTES:
        raise RuntimeError(f"{name}: {used} B over the {SLOT_BYTES} B slot")
    image = payload + b"\0" * (SLOT_BYTES - used)
    (WORK_ROOT / f"slot_{name}.bin").write_bytes(image)
    symbols = _run([PEANO / "llvm-nm", elf], cwd=WORK_ROOT, quiet=True)
    entry = None
    for line in symbols.splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[-1] == "slot_entry":
            entry = int(fields[0], 16)
    if entry != base:
        raise RuntimeError(f"{name}: entry at {entry}, expected {hex(base)}")
    undef = _run([PEANO / "llvm-nm", "-u", obj], cwd=WORK_ROOT).strip()
    return {
        "name": name,
        "format": fmt,
        "base": base,
        "used": used,
        "image": str(WORK_ROOT / f"slot_{name}.bin"),
        "undefined": undef.splitlines() if undef else [],
    }


def build_core(resident: Path):
    work = WORK_ROOT / "core"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    (work / "resident.o").write_bytes(resident.read_bytes())
    packed_fifo = ObjectFifo(PACKED_TY, name="packed", depth=1)
    inputs_fifo = ObjectFifo(INPUT_TY, name="inputs", depth=1)
    outputs_fifo = ObjectFifo(OUT_TY, name="outputs", depth=1)
    entry = ExternalFunction(
        "stage_a_q4",
        object_file_name="resident.o",
        source_string="",
        arg_types=[PACKED_TY, INPUT_TY, OUT_TY],
    )

    def body(packed_cons, inputs_cons, outputs_prod, entry):
        packed = packed_cons.acquire(1)
        inputs = inputs_cons.acquire(1)
        outputs = outputs_prod.acquire(1)
        entry(packed, inputs, outputs)
        packed_cons.release(1)
        inputs_cons.release(1)
        outputs_prod.release(1)

    worker = Worker(
        body,
        [
            packed_fifo.cons(),
            inputs_fifo.cons(),
            outputs_fifo.prod(),
            entry,
        ],
        tile=Tile(col=0, row=CORE_ROW), stack_size=2048,
    )
    shim = Tile(col=0, row=0)

    def sequence(packed_src, inputs_src, outputs_dst, packed_prod,
                 inputs_prod, outputs_cons):
        packed_prod.fill(packed_src)
        inputs_prod.fill(inputs_src)
        outputs_cons.drain(outputs_dst, wait=True)

    runtime = Runtime(
        sequence,
        [
            PACKED_TY,
            INPUT_TY,
            OUT_TY,
            packed_fifo.prod(tile=shim, port=Port.dma(0)),
            inputs_fifo.prod(tile=shim, port=Port.dma(1)),
            outputs_fifo.cons(tile=shim),
        ],
    )
    program = Program(NPU2(), runtime, [worker])
    mlir = program.resolve_program()
    (work / "raw.mlir").write_text(str(mlir))
    _run(
        [
            "aiecc",
            "--get-xclbin",
            "--get-npu-insts",
            "--xclbin-name=aie.xclbin",
            "--npu-insts-name=insts.bin",
            "raw.mlir",
        ],
        cwd=work,
        quiet=True,
    )
    elfs = list((work / "raw.mlir.prj").glob("elfs_main_core_0_2/*.elf"))
    if not elfs:
        raise RuntimeError("core ELF not found")
    symbols = {}
    out = _run(["readelf", "-sW", elfs[0]], cwd=work, quiet=True)
    for line in out.splitlines():
        fields = line.split()
        if len(fields) >= 8:
            name = fields[7]
            for prefix in ("packed", "inputs", "outputs"):
                if name.startswith(prefix):
                    symbols[prefix] = int(fields[1], 16)
    return elfs[0], symbols


def main() -> int:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    resident = build_resident()
    q4 = build_slot("q4_0", "q4_0", SLOT_A)
    q6 = build_slot("q6_k", "q6_k", SLOT_B)
    core, dm = build_core(resident)
    text = [payload for paddr, payload in _segments(core) if paddr == 0]
    if len(text) != 1:
        raise RuntimeError("core ELF has no program-memory segment")
    resident_size = len(text[0])
    print(f"resident object : {resident.stat().st_size} B")
    print(f"resident .text  : {resident_size} B of {RESIDENT_BYTES} B")
    print("DM buffers      : " + ", ".join(
        f"{name}=0x{addr:x}" for name, addr in sorted(dm.items())
    ))
    for slot in (q4, q6):
        print(
            f"slot {slot['name']:<5} : {slot['used']} B of {SLOT_BYTES} B "
            f"at 0x{slot['base']:x}"
            + ("  UNDEFINED: " + ", ".join(slot["undefined"])
               if slot["undefined"] else "")
        )
    dm_ok = (
        len(dm) == 3
        and len(set(dm.values())) == 3
        and all(addr not in (0, 0x70000) for addr in dm.values())
    )
    ok = resident_size <= RESIDENT_BYTES and dm_ok and all(
        s["used"] <= SLOT_BYTES for s in (q4, q6)
    )
    (WORK_ROOT / "slots.json").write_text(
        json.dumps(
            {"resident_bytes": resident_size, "core": str(core),
             "dm": dm, "slots": [q4, q6]},
            indent=2,
        )
    )
    print("size check: " + ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
