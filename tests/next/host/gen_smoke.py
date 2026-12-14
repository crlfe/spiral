"""Generate one 1536x512 Q4_0 GGML-shaped smoke fixture."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
QUANTS_TESTS = ROOT / "src" / "quants" / "tests"
if str(QUANTS_TESTS) not in sys.path:
    sys.path.insert(0, str(QUANTS_TESTS))

import common  # noqa: E402
import mmul  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    fmt = common.load_format("q4_0")
    rows = 1536
    cols = 512
    groups = 4
    computes = 4
    bands = 2
    tile_cols = 16
    col_stride = (rows // 32) * 18
    stride = np.dtype("bfloat16")
    _, inputs_rows = mmul.make_inputs(rows, 1, 4, 8)
    inputs_bits = np.asarray(inputs_rows, dtype=np.float32).astype(stride).view(
        np.uint16
    )
    weights = np.zeros((cols, col_stride), dtype=np.uint8)
    expected = np.zeros((4, cols), dtype=np.float16)
    expected_f32 = np.zeros((4, cols), dtype=np.float32)
    for g in range(groups):
        for band in range(bands):
            for compute in range(computes):
                column = ((g * bands + band) * computes + compute) * tile_cols
                seed = 1 + ((g * bands + band) * computes + compute)
                case = common.prepare_case(fmt, "q4_0", seed, rows, tile_cols)
                raw = np.asarray(case.raw, dtype=np.uint8).reshape(
                    tile_cols, col_stride
                )
                weights[column : column + tile_cols] = raw
                tile = (
                    case.expected_weights.reshape(tile_cols // 8, rows, 8)
                    .transpose(1, 0, 2)
                    .reshape(rows, tile_cols)
                )
                expected_f32[:, column : column + tile_cols] = inputs_rows @ tile
    expected_bits = expected_f32.astype(stride).view(np.uint16)
    (args.out / "weights.bin").write_bytes(weights.tobytes())
    (args.out / "inputs.bin").write_bytes(inputs_bits.tobytes())
    (args.out / "expected.bin").write_bytes(expected_bits.tobytes())
    print(f"wrote {args.out} (1536x512 Q4_0 smoke fixture)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
