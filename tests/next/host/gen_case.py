"""Generate a deterministic quantized fixture for the runner test."""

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
    parser.add_argument("--format", choices=("q4_0", "q6_k"), default="q4_0")
    parser.add_argument("--waves", type=int, default=1)
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--bands", type=int, default=2)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    fmt = common.load_format(args.format)
    tile_rows = 64 if args.format == "q4_0" else 256
    k_rows = args.waves * tile_rows
    source_rows = 256 if args.format == "q4_0" else k_rows
    inputs, inputs_rows = mmul.make_inputs(k_rows, 1, 4, 8)
    cols_tiles = 16 // 8
    for group in range(args.groups):
        for band in range(args.bands):
            seed = 1 + group * 2 + band
            case = common.prepare_case(fmt, args.format, seed, source_rows, 16)
            weights = (
                case.expected_weights.reshape(cols_tiles, source_rows, 8)
                .transpose(1, 0, 2)
                .reshape(source_rows, 16)[:k_rows]
            )
            values = inputs_rows @ weights
            raw = np.zeros((cols_tiles, 4, 8), dtype=np.float32)
            for col in range(16):
                raw[col // 8, :, col % 8] = values[:, col]
            bits = raw.astype(np.dtype("bfloat16")).view(np.uint16).reshape(-1)
            canonical = np.asarray(case.raw, dtype=np.uint8)
            (args.out / f"weights_{group}_{band}.bin").write_bytes(
                canonical.tobytes()
            )
            (args.out / f"expected_{group}_{band}.bin").write_bytes(
                bits.tobytes()
            )
    (args.out / "inputs.bin").write_bytes(np.asarray(inputs).tobytes())
    (args.out / "format.txt").write_text(f"{args.format}\n")
    print(f"wrote {args.out} ({args.format}, {args.groups} groups)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
