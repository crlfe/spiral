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
    parser.add_argument("--cols", type=int, default=512)
    parser.add_argument("--rows", type=int, default=1536)
    parser.add_argument("--format", choices=("q4_0", "q6_k"), default="q4_0")
    parser.add_argument("--vecs", type=int, default=4)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    fmt = common.load_format(args.format)
    rows = args.rows
    cols = args.cols
    tile_cols = 16
    if args.format == "q4_0":
        col_stride = (rows // 32) * 18
    else:
        col_stride = (rows // 256) * 210
    stride = np.dtype("bfloat16")
    _, inputs_rows = mmul.make_inputs(rows, 1, args.vecs, 8)
    inputs_bits = np.asarray(inputs_rows, dtype=np.float32).astype(stride).view(
        np.uint16
    )
    weights = np.zeros((cols, col_stride), dtype=np.uint8)
    expected = np.zeros((args.vecs, cols), dtype=np.float16)
    expected_f32 = np.zeros((args.vecs, cols), dtype=np.float32)
    for tile_index in range(cols // tile_cols):
        column = tile_index * tile_cols
        seed = 1 + tile_index
        if rows % 256 == 0:
            case = common.prepare_case(
                fmt, args.format, seed, rows, tile_cols
            )
            raw = case.raw
            expected_weights = case.expected_weights
        else:
            rng = np.random.default_rng(seed)
            raw = fmt.make_raw(rows, tile_cols, rng)
            expected_weights = fmt.reference_weights(
                raw, rows, tile_cols
            )
        raw = np.asarray(raw, dtype=np.uint8).reshape(
            tile_cols, col_stride
        )
        weights[column : column + tile_cols] = raw
        tile = (
            np.asarray(expected_weights).reshape(tile_cols // 8, rows, 8)
            .transpose(1, 0, 2)
            .reshape(rows, tile_cols)
        )
        expected_f32[:, column : column + tile_cols] = inputs_rows @ tile
    expected_bits = expected_f32.astype(stride).view(np.uint16)
    (args.out / "weights.bin").write_bytes(weights.tobytes())
    (args.out / "inputs.bin").write_bytes(inputs_bits.tobytes())
    (args.out / "expected.bin").write_bytes(expected_bits.tobytes())
    (args.out / "meta.txt").write_text(
        f"{rows} {cols} {args.vecs} {args.format}\n"
    )
    print(f"wrote {args.out} ({rows}x{cols} {args.format} smoke fixture)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
