#!/usr/bin/env python3
"""Build and run the C++ train driver against the generated chunks."""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"


def main() -> int:
    subprocess.run([sys.executable, str(HERE / "build_chunks.py")], check=True)
    xclbin = (BUILD / "xclbin.txt").read_text().strip()
    exe = BUILD / "txn_train"
    subprocess.run(
        [
            "clang++",
            "-O2",
            "-g",
            "-std=c++17",
            f"-I{BUILD}",
            "-o",
            str(exe),
            str(HERE / "txn_train.cc"),
            "-lxrt++",
            "-lxrt_coreutil",
        ],
        check=True,
    )
    for waves in (4, 8, 16, 32, 64, 128, 256, 512):
        subprocess.run([str(exe), xclbin, str(waves), "20"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
