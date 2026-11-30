#!/usr/bin/env python3
"""Program-memory overlay bench: 8 KiB resident + two 4 KiB slots.

Every one of the 32 compute tiles runs a resident worker from fixed program
memory and swaps between two 4 KiB slots, A and B.  One phase releases slot A,
writes slot B while the cores execute A, then drains A's result; the next phase
does the same with A and B exchanged.  The bench compares two write paths:

  broadcast   one control-packet stream into one shim DMA, copied by the
              switchboxes to all 32 TileControl ports
  blockwrite  one command-processor blockwrite per tile

A control mode does the releases without any slot write.  The instrumented tile
(0,2) publishes a result at the end of each phase; the host times the dispatch,
so the broadcast and blockwrite phases can be compared with the control phase
to see whether the write is hidden or extends the critical path.

Memory map per compute tile::

    0x20000..0x21fff   resident worker (8 KiB budget, asserted)
    0x22000..0x22fff   slot A
    0x23000..0x23fff   slot B
    0x1f020            go-lock (release one phase)

Usage::

    python tests/bench/overlay/overlay.py
    python tests/bench/overlay/overlay.py --iters 8000 --writes 4 --reps 16
    python tests/bench/overlay/overlay.py --iters 0          # raw write cost
    python tests/bench/overlay/overlay.py --design broadcast
    python tests/bench/overlay/overlay.py --no-run

Artifacts land in ``tests/bench/overlay/build``.  Run ``overlay.py --help`` for
the tuning flags.
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import sys
import sysconfig
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK_ROOT = HERE / "build"
RESIDENT_SRC = HERE / "resident.cc"
SLOT_SRC = HERE / "slot.cc"
HOST_SRC = HERE / "overlay.cc"

# AIE2P / NPU2.
COLS = 8
ROWS = 4
CORE_ROW0 = 2
TILE_COUNT = COLS * ROWS
COL_SHIFT = 25
ROW_SHIFT = 20

PROGRAM_MEMORY = 0x20000
FIXED_BYTES = 0x2000
SLOT_A = 0x22000
SLOT_B = 0x23000
SLOT_BYTES = 0x1000
LOCK_BASE = 0x1F000
GO_LOCK = LOCK_BASE + 2 * 0x10

TAG_A = 0xA5A5
TAG_B = 0xB6B6

CTRL_PKT_ID = 31
CTRL_PKT_TYPE = 0
PM_WORDS_PER_PACKET = 4
PACKET_WORDS = 2 + PM_WORDS_PER_PACKET
SAMPLE_WORDS = 4
TXN_OPC_WRITE = 0
TXN_OPC_BLOCKWRITE = 1
TXN_OPC_MASKPOLL = 4


def parity_bit(word: int) -> int:
    """Bit 31 set so the header word has odd parity.

    The TileControl silently drops a control header whose popcount is even.
    This is the same rule ``create_ctrl_pkt`` uses upstream.
    """
    return 1 if bin(word & 0x7FFFFFFF).count("1") % 2 == 0 else 0


def stream_header(pkt_id: int, pkt_type: int) -> int:
    word = ((pkt_type & 0x7) << 12) | (pkt_id & 0xFF)
    return word | (parity_bit(word) << 31)


def control_header(address: int, opcode: int, stream_id: int, beats: int) -> int:
    word = (
        ((stream_id & 0xFF) << 24)
        | ((opcode & 0x3) << 22)
        | ((beats & 0x3) << 20)
        | (address & 0xFFFFF)
    )
    return word | (parity_bit(word) << 31)


def tile_base(col: int, row: int) -> int:
    return (col << COL_SHIFT) | (row << ROW_SHIFT)


def tiles() -> list[tuple[int, int]]:
    return [(c, r) for c in range(COLS) for r in range(CORE_ROW0, CORE_ROW0 + ROWS)]


# ---------------------------------------------------------------------------
# Transaction encoding (layouts from include/aie/Runtime/TxnEncoding.h).


def op_write32(addr: int, value: int) -> list[int]:
    return [TXN_OPC_WRITE, 0, addr, 0, value, 6 * 4]


def op_blockwrite(addr: int, data: list[int], col: int, row: int) -> list[int]:
    return [
        TXN_OPC_BLOCKWRITE,
        (col & 0xFF) | ((row & 0xFF) << 8),
        addr,
        (4 + len(data)) * 4,
        *data,
    ]


def op_maskpoll(addr: int, value: int) -> list[int]:
    return [TXN_OPC_MASKPOLL, 0, addr, 0, value, 0xFFFFFFFF, 7 * 4]


def finish_txn(header: list[int], ops: list[int], op_count: int,
               body: list[int], body_ops: int) -> list[int]:
    words = list(header[:4]) + ops + body
    words[2] = op_count + body_ops
    words[3] = len(words) * 4
    return words


def read_words(path: Path) -> list[int]:
    data = path.read_bytes()
    return list(struct.unpack("<%dI" % (len(data) // 4), data))


def write_words(path: Path, words: list[int]) -> None:
    path.write_bytes(b"".join(w.to_bytes(4, "little") for w in words))


# ---------------------------------------------------------------------------
# Toolchain helpers.


def _site() -> Path:
    return Path(sysconfig.get_paths()["purelib"])


def _peano() -> Path:
    return _site() / "llvm-aie" / "bin"


def _env() -> dict:
    env = os.environ.copy()
    env["PATH"] = (
        str(_peano())
        + ":"
        + str(_site() / "mlir_aie" / "bin")
        + ":"
        + env.get("PATH", "")
    )
    return env


def _tool(*args, cwd: Path, quiet: bool = False) -> None:
    try:
        subprocess.run(
            list(map(str, args)),
            check=True,
            cwd=cwd,
            env=_env(),
            capture_output=quiet,
            text=quiet,
        )
    except subprocess.CalledProcessError as err:
        if quiet:
            sys.stderr.write(err.stdout or "")
            sys.stderr.write(err.stderr or "")
        raise


def _parse_segments(path: Path) -> list[tuple[int, bytes]]:
    data = path.read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 1:
        raise ValueError(f"{path}: expected ELF32")
    e_phoff = struct.unpack_from("<I", data, 28)[0]
    e_phentsize = struct.unpack_from("<H", data, 42)[0]
    e_phnum = struct.unpack_from("<H", data, 44)[0]
    segments = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, p_offset, _vaddr, p_paddr, p_filesz = struct.unpack_from(
            "<IIIII", data, off
        )
        if p_type != 1:
            continue
        payload = data[p_offset : p_offset + p_filesz]
        if len(payload) % 4:
            payload += b"\0" * (4 - len(payload) % 4)
        segments.append((p_paddr, payload))
    return segments


# ---------------------------------------------------------------------------
# Device sources.


def slot_source(ops: int) -> str:
    # Each statement mixes a multiply, an xor-shift and another multiply.  The
    # xor-shift stops the compiler collapsing the whole repeated chain into one
    # affine transform (which it does for a plain LCG), so the slot really is
    # filled with executed instructions.
    body = "\n".join(
        "    a = a * 1664525u + 1013904223u + i;\n"
        "    a ^= a >> 15;\n"
        "    a *= 2246822519u;"
        for _ in range(ops)
    )
    return SLOT_SRC.read_text().replace("/* SLOT_BODY */", body)


def build_slots(work: Path, ops: int) -> tuple[list[int], list[int]]:
    work.mkdir(parents=True, exist_ok=True)
    source = slot_source(ops)
    images: list[list[int]] = []
    for name, tag, base in (("a", TAG_A, SLOT_A), ("b", TAG_B, SLOT_B)):
        cc = work / f"slot_{name}.cc"
        ld = work / f"slot_{name}.ld"
        cc.write_text(source)
        ld.write_text(
            "SECTIONS {\n"
            f"  . = {hex(base)};\n"
            "  .text : { *(.text.slot_entry) }\n"
            "}\n"
        )
        _tool(
            "clang++",
            "--target=aie2p-none-unknown-elf",
            "-O2",
            "-ffunction-sections",
            f"-DSLOT_TAG={hex(tag)}",
            "-c",
            f"slot_{name}.cc",
            "-o",
            f"slot_{name}.o",
            cwd=work,
        )
        _tool(
            "ld.lld",
            "-T",
            f"slot_{name}.ld",
            f"slot_{name}.o",
            "-o",
            f"slot_{name}.elf",
            cwd=work,
        )
        segs = [
            payload
            for paddr, payload in _parse_segments(work / f"slot_{name}.elf")
            if paddr == base
        ]
        if len(segs) != 1:
            raise RuntimeError(
                f"{name}: expected one segment at {hex(base)}, got "
                f"{[hex(p) for p, _ in _parse_segments(work / f'slot_{name}.elf')]}"
            )
        image = segs[0]
        used = len(image)
        if used > SLOT_BYTES:
            raise RuntimeError(
                f"slot {name}: {used} B does not fit in {SLOT_BYTES} B; "
                f"lower --slot-ops (currently {ops})"
            )
        image += b"\0" * (SLOT_BYTES - used)
        words = list(struct.unpack("<%dI" % (SLOT_BYTES // 4), image))
        (work / f"slot_{name}.bin").write_bytes(image)
        images.append(words)
        print(f"  slot {name.upper()}: {used} B used, "
              f"{SLOT_BYTES} B written", flush=True)
    return images[0], images[1]


def build_resident(work: Path, iters: int) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    _tool(
        "clang++",
        "--target=aie2p-none-unknown-elf",
        "-std=c++20",
        "-O2",
        "-ffunction-sections",
        f"-DSTAGE_ITERS={iters}",
        "-c",
        str(RESIDENT_SRC),
        "-o",
        "resident.o",
        cwd=work,
    )
    return work / "resident.o"


# ---------------------------------------------------------------------------
# MLIR.


def mlir_program(design: str, pkt_words: int) -> str:
    lines: list[str] = []
    add = lines.append
    add("module {")
    add("  aie.device(npu2) {")
    add("    %tile_0_0 = aie.tile(0, 0)")
    for c, r in tiles():
        add(f"    %tile_{c}_{r} = aie.tile({c}, {r})")
    add("")
    for c, r in tiles():
        add(
            f'    %go_{c}_{r} = aie.lock(%tile_{c}_{r}, 2) '
            f'{{init = 0 : i32, sym_name = "go_{c}_{r}"}}'
        )
        add(
            f'    %buf_{c}_{r} = aie.buffer(%tile_{c}_{r}) '
            f'{{sym_name = "buf_{c}_{r}"}} : memref<16xi32>'
        )
    add(
        '    %out_lock4 = aie.lock(%tile_0_2, 4) '
        '{init = 0 : i32, sym_name = "out_lock4"}'
    )
    add(
        '    %out_lock5 = aie.lock(%tile_0_2, 5) '
        '{init = 1 : i32, sym_name = "out_lock5"}'
    )
    add("")
    for name in ("stage_a_io", "stage_b_io", "stage_a_silent", "stage_b_silent"):
        add(
            f'    func.func private @{name}(memref<16xi32>) '
            'attributes {link_with = "resident.o"}'
        )
    add("")

    for c, r in tiles():
        io = (c, r) == (0, 2)
        add(f"    %core_{c}_{r} = aie.core(%tile_{c}_{r}) {{")
        add("      %c0 = arith.constant 0 : index")
        add("      %c1 = arith.constant 1 : index")
        add("      %cmax = arith.constant 9223372036854775807 : index")
        add("      %c1i = arith.constant 1 : i32")
        add("      scf.for %k = %c0 to %cmax step %c1 {")
        for stage in ("a", "b"):
            add(
                f"        aie.use_lock(%go_{c}_{r}, AcquireGreaterEqual, %c1i)"
            )
            if io:
                add("        aie.use_lock(%out_lock5, AcquireGreaterEqual, %c1i)")
            suffix = "io" if io else "silent"
            add(
                f"        func.call @stage_{stage}_{suffix}(%buf_{c}_{r}) "
                ": (memref<16xi32>) -> ()"
            )
            if io:
                add("        aie.use_lock(%out_lock4, Release, %c1i)")
        add("      }")
        add("      aie.end")
        add("    }")
        add("")

    add("    %mem_0_2 = aie.mem(%tile_0_2) {")
    add("      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb2)")
    add("    ^bb1:")
    add("      %c1_ul = arith.constant 1 : i32")
    add("      aie.use_lock(%out_lock4, AcquireGreaterEqual, %c1_ul)")
    add("      aie.dma_bd(%buf_0_2 : memref<16xi32> offset = 0 len = 16)")
    add("      aie.use_lock(%out_lock5, Release, %c1_ul)")
    add("      aie.next_bd ^bb1")
    add("    ^bb2:")
    add("      aie.end")
    add("    }")
    add("")
    add("    aie.flow(%tile_0_2, DMA : 0, %tile_0_0, DMA : 0)")
    add("    aie.shim_dma_allocation @out0 (%tile_0_0, S2MM, 0)")

    if design == "broadcast":
        add("")
        add(f"    aie.packet_flow({hex(CTRL_PKT_ID)}) {{")
        add("      aie.packet_source<%tile_0_0, DMA : 0>")
        for c, r in tiles():
            add(f"      aie.packet_dest<%tile_{c}_{r}, TileControl : 0>")
        add("    }")
        add("    aie.shim_dma_allocation @ctrlin (%tile_0_0, MM2S, 0)")
        add("")
        add(
            f"    aie.runtime_sequence @seq(%pkts: memref<{pkt_words}xi32>,"
            " %out: memref<16xi32>) {"
        )
        add("      %c0 = arith.constant 0 : i64")
        add("      %c1 = arith.constant 1 : i64")
        add(f"      %cw = arith.constant {pkt_words} : i64")
        add("      %cn = arith.constant 16 : i64")
        add(
            "      aiex.npu.dma_memcpy_nd(%pkts[%c0, %c0, %c0, %c0]"
            " [%c1, %c1, %c1, %cw] [%c0, %c0, %c0, %c1])"
            " {id = 0 : i64, issue_token = true, metadata = @ctrlin}"
            f" : memref<{pkt_words}xi32>"
        )
        add("      aiex.npu.dma_wait {symbol = @ctrlin}")
        add(
            "      aiex.npu.dma_memcpy_nd(%out[%c0, %c0, %c0, %c0]"
            " [%c1, %c1, %c1, %cn] [%c0, %c0, %c0, %c1])"
            " {id = 1 : i64, issue_token = true, metadata = @out0}"
            " : memref<16xi32>"
        )
        add("      aiex.npu.dma_wait {symbol = @out0}")
        add("    }")
    else:
        add("")
        add("    aie.runtime_sequence @seq(%out: memref<16xi32>) {")
        add("      %c0 = arith.constant 0 : i64")
        add("      %c1 = arith.constant 1 : i64")
        add("      %cn = arith.constant 16 : i64")
        add(
            "      aiex.npu.dma_memcpy_nd(%out[%c0, %c0, %c0, %c0]"
            " [%c1, %c1, %c1, %cn] [%c0, %c0, %c0, %c1])"
            " {id = 1 : i64, issue_token = true, metadata = @out0}"
            " : memref<16xi32>"
        )
        add("      aiex.npu.dma_wait {symbol = @out0}")
        add("    }")

    add("  }")
    add("}")
    add("")
    return "\n".join(lines)


def compile_design(work: Path, design: str, pkt_words: int,
                   resident: Path) -> list[int]:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    (work / "resident.o").write_bytes(resident.read_bytes())
    (work / "aie.mlir").write_text(mlir_program(design, pkt_words))
    try:
        subprocess.run(
            [
                "aiecc",
                "--get-xclbin",
                "--get-npu-insts",
                "--xclbin-name=aie.xclbin",
                "--npu-insts-name=insts.bin",
                "aie.mlir",
            ],
            check=True,
            cwd=work,
            env=_env(),
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as err:
        sys.stderr.write(err.stdout or "")
        sys.stderr.write(err.stderr or "")
        raise
    check_resident_size(work)
    return read_words(work / "insts.bin")


def check_resident_size(work: Path) -> None:
    elfs = sorted((work / "aie.mlir.prj").glob("elfs_main_core_*/*.elf"))
    if len(elfs) != TILE_COUNT:
        raise RuntimeError(
            f"{work}: expected {TILE_COUNT} core ELFs, found {len(elfs)}"
        )
    largest = 0
    for elf in elfs:
        segs = [payload for paddr, payload in _parse_segments(elf) if paddr == 0]
        if not segs:
            raise RuntimeError(f"{elf}: no program segment at address 0")
        largest = max(largest, len(segs[0]))
    if largest > FIXED_BYTES:
        raise RuntimeError(
            f"resident program memory is {largest} B, over the {FIXED_BYTES} B "
            f"fixed budget at {hex(PROGRAM_MEMORY)}; slots start at "
            f"{hex(SLOT_A)}"
        )
    print(f"  resident .text max {largest} B of {FIXED_BYTES} B", flush=True)


# ---------------------------------------------------------------------------
# Packet stream and transactions.


def packet_release(addr: int) -> list[int]:
    return [
        stream_header(CTRL_PKT_ID, CTRL_PKT_TYPE),
        control_header(addr, 0, 0, 0),
        1,
    ]


def packet_slot(slot: int, image: list[int], copies: int) -> list[int]:
    words: list[int] = []
    for _ in range(copies):
        for chunk in range(0, len(image), PM_WORDS_PER_PACKET):
            addr = slot + chunk * 4
            words += [
                stream_header(CTRL_PKT_ID, CTRL_PKT_TYPE),
                control_header(addr, 0, 0, PM_WORDS_PER_PACKET - 1),
            ]
            words += image[chunk : chunk + PM_WORDS_PER_PACKET]
    return words


def init_txn(header: list[int], image_a: list[int], image_b: list[int]) -> list[int]:
    ops: list[int] = []
    count = 0
    for c, r in tiles():
        base = tile_base(c, r)
        ops += op_blockwrite(base | SLOT_A, image_a, c, r)
        ops += op_blockwrite(base | SLOT_B, image_b, c, r)
        count += 2
    return finish_txn(header, ops, count, [], 0)


def verify_txn(header: list[int], image_a: list[int],
               image_b: list[int]) -> list[int]:
    ops: list[int] = []
    count = 0
    points = (0, len(image_a) // 2, len(image_a) - SAMPLE_WORDS)
    for c, r in tiles():
        base = tile_base(c, r)
        for slot, image in ((SLOT_A, image_a), (SLOT_B, image_b)):
            for point in points:
                for k in range(SAMPLE_WORDS):
                    ops += op_maskpoll(
                        base | slot | (point + k) * 4, image[point + k]
                    )
                    count += 1
    return finish_txn(header, ops, count, [], 0)


def blockwrite_phase(header: list[int], body: list[int], body_ops: int,
                     image: list[int], slot: int, copies: int) -> list[int]:
    ops: list[int] = []
    count = 0
    for c, r in tiles():
        ops += op_write32(tile_base(c, r) | GO_LOCK, 1)
        count += 1
    for _ in range(copies):
        for c, r in tiles():
            ops += op_blockwrite(tile_base(c, r) | slot, image, c, r)
            count += 1
    return finish_txn(header, ops, count, body, body_ops)


def control_phase(header: list[int], body: list[int],
                  body_ops: int) -> list[int]:
    ops: list[int] = []
    count = 0
    for c, r in tiles():
        ops += op_write32(tile_base(c, r) | GO_LOCK, 1)
        count += 1
    return finish_txn(header, ops, count, body, body_ops)


# ---------------------------------------------------------------------------
# Build and run.


def build_host() -> Path:
    out = WORK_ROOT / "overlay"
    host_cxx = shutil.which("clang++") or shutil.which("g++")
    if not host_cxx:
        raise RuntimeError("no host C++ compiler found")
    subprocess.run(
        [
            host_cxx,
            "-O2",
            "-g",
            "-o",
            str(out),
            str(HOST_SRC),
            "-lxrt++",
            "-lxrt_coreutil",
        ],
        check=True,
        cwd=HERE,
    )
    return out


def build_artifacts(args) -> tuple[Path, Path]:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"building slots ({args.slot_ops} ops each)", flush=True)
    image_a, image_b = build_slots(WORK_ROOT / "slots", args.slot_ops)

    print(f"building resident (STAGE_ITERS={args.iters})", flush=True)
    resident = build_resident(WORK_ROOT / "resident", args.iters)

    designs: list[str] = []
    if args.design in ("all", "broadcast"):
        designs.append("broadcast")
    if args.design in ("all", "blockwrite", "control"):
        designs.append("control")

    # The broadcast packet stream has the same length for both phases.
    pkt_b = packet_release(GO_LOCK) + packet_slot(SLOT_B, image_b, args.writes)
    pkt_a = packet_release(GO_LOCK) + packet_slot(SLOT_A, image_a, args.writes)
    if len(pkt_b) != len(pkt_a):
        raise RuntimeError("phase streams have different lengths")

    for design in designs:
        work = WORK_ROOT / design
        print(f"building design {design}", flush=True)
        insts = compile_design(
            work, design, len(pkt_b) if design == "broadcast" else 0, resident
        )
        header = insts[:4]
        body = insts[4:]
        body_ops = insts[2]
        write_words(work / "init.bin", init_txn(header, image_a, image_b))
        write_words(work / "verify.bin", verify_txn(header, image_a, image_b))

        if design == "broadcast":
            write_words(work / "pkts_b.bin", pkt_b)
            write_words(work / "pkts_a.bin", pkt_a)
            continue

        # control/blockwrite share the xclbin; each gets its own transaction
        # directory so the harness can pick the right phase files.
        write_words(work / "phase_b.bin", control_phase(header, body, body_ops))
        write_words(work / "phase_a.bin", control_phase(header, body, body_ops))
        if args.design in ("all", "blockwrite"):
            bw = WORK_ROOT / "blockwrite"
            if bw.exists():
                shutil.rmtree(bw)
            bw.mkdir()
            for name in ("aie.xclbin", "insts.bin", "init.bin", "verify.bin"):
                (bw / name).write_bytes((work / name).read_bytes())
            write_words(
                bw / "phase_b.bin",
                blockwrite_phase(header, body, body_ops, image_b, SLOT_B,
                                 args.writes),
            )
            write_words(
                bw / "phase_a.bin",
                blockwrite_phase(header, body, body_ops, image_a, SLOT_A,
                                 args.writes),
            )

    host = build_host()
    return host, WORK_ROOT


def run(host: Path, work_root: Path, design: str, reps: int) -> int:
    modes = []
    if design in ("all", "broadcast"):
        modes.append("broadcast")
    if design in ("all", "blockwrite"):
        modes.append("blockwrite")
    if design in ("all", "control"):
        modes.append("control")
    for mode in modes:
        print(f"\nrunning {mode}", flush=True)
        rc = subprocess.run(
            [str(host), mode, str(work_root / mode), str(reps)], cwd=HERE
        ).returncode
        if rc:
            return rc
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="8 KiB fixed + two 4 KiB slots; broadcast vs blockwrite."
    )
    parser.add_argument(
        "--design",
        choices=["all", "broadcast", "blockwrite", "control"],
        default="all",
        help="which write path to build and run (default: all)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=4096,
        help="slot loop iterations per phase (0 gives the raw write cost)",
    )
    parser.add_argument(
        "--slot-ops",
        type=int,
        default=240,
        help="LCG operations in the synthetic slot body; controls .text size",
    )
    parser.add_argument(
        "--writes",
        type=int,
        default=4,
        help="copies of the 4 KiB image written per phase",
    )
    parser.add_argument(
        "--reps", type=int, default=8, help="timed phase pairs"
    )
    parser.add_argument("--no-run", action="store_true")
    args = parser.parse_args()
    if args.iters < 0:
        raise SystemExit("--iters must be non-negative")
    if args.slot_ops < 1:
        raise SystemExit("--slot-ops must be positive")
    if args.writes < 1:
        raise SystemExit("--writes must be positive")
    if args.reps < 1:
        raise SystemExit("--reps must be positive")

    host, work_root = build_artifacts(args)
    print(f"\nartifacts in {work_root}", flush=True)
    if args.no_run:
        return 0
    return run(host, work_root, args.design, args.reps)


if __name__ == "__main__":
    raise SystemExit(main())
