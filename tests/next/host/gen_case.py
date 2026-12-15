"""Generate a deterministic quantized fixture for the runner test."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NPU_NEXT = ROOT / "src" / "next" / "npu"
QUANTS_TESTS = ROOT / "src" / "quants" / "tests"
if str(NPU_NEXT) not in sys.path:
    sys.path.insert(0, str(NPU_NEXT))
if str(QUANTS_TESTS) not in sys.path:
    sys.path.insert(0, str(QUANTS_TESTS))

import common  # noqa: E402
import mmul  # noqa: E402
from design import RING_SLOTS  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--format", choices=("q4_0", "q6_k"), default="q4_0")
    parser.add_argument("--waves", type=int, default=1)
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--computes", type=int, default=1)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    fmt = common.load_format(args.format)
    tile_rows = 64 if args.format == "q4_0" else 256
    k_rows = args.waves * tile_rows
    if args.format == "q4_0":
        source_rows = max(256, ((k_rows + 255) // 256) * 256)
    else:
        source_rows = k_rows
    _, inputs_rows = mmul.make_inputs(k_rows, 1, 4, 8)
    inputs_bits = np.asarray(inputs_rows, dtype=np.float32).astype(
        np.dtype("bfloat16")
    ).view(np.uint16)
    (args.out / "inputs.bin").write_bytes(inputs_bits.tobytes())
    cols_tiles = 16 // 8
    for group in range(args.groups):
        for band in range(RING_SLOTS):
            for compute in range(args.computes):
                seed = 1 + ((group * RING_SLOTS + band) * args.computes + compute)
                case = common.prepare_case(fmt, args.format, seed, source_rows, 16)
                weights = (
                    case.expected_weights.reshape(cols_tiles, source_rows, 8)
                    .transpose(1, 0, 2)
                    .reshape(source_rows, 16)[:k_rows]
                )
                weights_bf = weights.astype(np.dtype("bfloat16")).astype(
                    np.float32
                )
                values = np.zeros((4, 16), dtype=np.float32)
                for k0 in range(0, k_rows, 8):
                    values += (
                        inputs_rows[:, k0 : k0 + 8]
                        @ weights_bf[k0 : k0 + 8]
                    )
                bits = np.asarray(values, dtype=np.float32).astype(
                    np.dtype("bfloat16")
                ).view(np.uint16)
                canonical = np.asarray(case.raw, dtype=np.uint8)
                stem = f"{group}_{band}_{compute}"
                (args.out / f"weights_{stem}.bin").write_bytes(
                    canonical.tobytes()
                )
                (args.out / f"expected_{stem}.bin").write_bytes(bits.tobytes())
    (args.out / "format.txt").write_text(f"{args.format}\n")
    print(
        f"wrote {args.out} ({args.format}, {args.groups} groups, "
        f"{args.computes} computes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
