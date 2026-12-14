#!/usr/bin/env python3
"""Build the one-group template, compile the runner test, and run it."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = HERE / "build"


def main() -> int:
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "src" / "next" / "build.py"),
            "--out",
            str(BUILD),
        ],
        check=True,
    )
    xclbin = (BUILD / "xclbin.txt").read_text().strip()
    exe = BUILD / "runner_test"
    subprocess.run(
        [
            "clang++",
            "-O2",
            "-g",
            "-std=c++17",
            f"-I{ROOT / 'src' / 'next' / 'host'}",
            f"-I{BUILD}",
            "-o",
            str(exe),
            str(HERE / "runner_test.cc"),
            str(ROOT / "src" / "next" / "host" / "runner.cc"),
            "-lxrt++",
            "-lxrt_coreutil",
        ],
        check=True,
    )
    subprocess.run([str(exe), xclbin], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
