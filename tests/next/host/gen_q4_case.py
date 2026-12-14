"""Generate the deterministic Q4_0 fixture for the runner test."""

from __future__ import annotations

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
    out = Path(argv[0]) if argv else HERE / "build" / "q4_case"
    out.mkdir(parents=True, exist_ok=True)
    fmt = common.load_format("q4_0")
    case = common.prepare_case(fmt, "q4_0", 1, 256, 16)
    packed = mmul.extract_64_rows(case.packed, 16)
    inputs, inputs_rows = mmul.make_inputs(64, 1, 4, 8)
    cols_tiles = 16 // 8
    weights = (
        case.expected_weights.reshape(cols_tiles, 256, 8)
        .transpose(1, 0, 2)
        .reshape(256, 16)[:64]
    )
    expected = inputs_rows @ weights
    raw = np.zeros((cols_tiles, 4, 8), dtype=np.float32)
    for col in range(16):
        raw[col // 8, :, col % 8] = expected[:, col]
    expected_bits = raw.astype(np.dtype("bfloat16")).view(np.uint16).reshape(-1)
    canonical = np.asarray(case.raw, dtype=np.uint8)
    if canonical.size != 16 * 144:
        raise RuntimeError(f"unexpected canonical size {canonical.size}")
    (out / "weights.bin").write_bytes(canonical.tobytes())
    (out / "inputs.bin").write_bytes(np.asarray(inputs).tobytes())
    (out / "expected.bin").write_bytes(expected_bits.tobytes())
    print(f"wrote {out / 'weights.bin'}")
    print(f"wrote {out / 'inputs.bin'}")
    print(f"wrote {out / 'expected.bin'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
