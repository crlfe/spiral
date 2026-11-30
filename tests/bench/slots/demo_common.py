"""Shared helpers for the slot demo: tile addresses, control packets, runs."""

from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    ExternalFunction, Lock, ObjectFifo, Port, Program, Runtime, Worker
)
from aie.iron.device import NPU2, Tile
from aie.utils import config as aie_config
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
QUANTS_TESTS = ROOT / "src" / "quants" / "tests"
sys.path.insert(0, str(QUANTS_TESTS))
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import mmul as quants_mmul  # noqa: E402

BF16 = np.dtype[bfloat16]
SLOT_A = 0x22000
SLOT_B = 0x23000
COLS = int(os.environ.get("ARRAY_COLS", "8"))
ROWS = int(os.environ.get("ARRAY_ROWS", "4"))
GO_LOCK = 0x1F020
ROW_SHIFT = 20
COL_SHIFT = 25
CTRL_PKT_ID = 31
PM_WORDS_PER_PACKET = 4
PACKED_BYTES = 4096


def _env() -> dict:
    env = os.environ.copy()
    env["PATH"] = (
        f"{Path(aie_config.peano_install_dir()) / 'bin'}:"
        f"{Path(aie_config.aiecc_path()).parent}:" + env.get("PATH", "")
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


def parity_bit(word: int) -> int:
    return 1 if bin(word & 0x7FFFFFFF).count("1") % 2 == 0 else 0


def stream_header(pkt_id: int) -> int:
    word = pkt_id & 0xFF
    return word | (parity_bit(word) << 31)


def control_header(address: int, beats: int) -> int:
    word = ((beats & 0x3) << 20) | (address & 0xFFFFF)
    return word | (parity_bit(word) << 31)


def image_packets(base: int, image: bytes) -> list[int]:
    data = list(struct.unpack("<%dI" % (len(image) // 4), image))
    words: list[int] = []
    for chunk in range(0, len(data), PM_WORDS_PER_PACKET):
        words.append(stream_header(CTRL_PKT_ID))
        words.append(control_header(
            base + chunk * 4, PM_WORDS_PER_PACKET - 1))
        words.extend(data[chunk:chunk + PM_WORDS_PER_PACKET])
    return words


def tile_base(col: int, row: int) -> int:
    return (col << COL_SHIFT) | (row << ROW_SHIFT)


def tiles():
    return [(c, r) for c in range(COLS) for r in range(2, 2 + ROWS)]
