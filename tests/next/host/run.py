#!/usr/bin/env python3
"""Build quantized templates, compile the runner test, and run it."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = HERE / "build"


CASES = (
    ("q4_0", 2, 1, 1, 1, 0, 4),
    ("q4_0", 2, 8, 4, 3, 1, 2),
    ("q4_0", 2, 8, 4, 24, 4, 2),
    ("q6_k", 14, 1, 1, 1, 0, 4),
    ("q6_k", 14, 8, 4, 3, 1, 2),
)


def main() -> int:
    for name, format_code, groups, computes, waves, idle, bands in CASES:
        case = BUILD / f"case_{name}"
        subprocess.run(
            [
                sys.executable,
                str(HERE / "gen_case.py"),
                str(case),
                "--format",
                name,
                "--waves",
                str(waves),
                "--groups",
                str(groups),
                "--computes",
                str(computes),
                "--bands",
                str(bands),
            ],
            check=True,
        )
        build = BUILD / f"{name}_{groups}x{computes}_w{waves}_b{bands}"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "src" / "next" / "build.py"),
                "--out",
                str(build),
                "--groups",
                str(groups),
                "--computes",
                str(computes),
                "--bands",
                str(bands),
                "--computes",
                str(computes),
                "--max-col-tiles",
                "8",
                "--format",
                name,
            ],
            check=True,
        )
        xclbin = (build / "xclbin.txt").read_text().strip()
        exe = build / "runner_test"
        subprocess.run(
            [
                "clang++",
                "-O2",
                "-g",
                "-std=c++17",
                f"-I{ROOT / 'src'}",
                f"-I{ROOT / 'src' / 'next' / 'host'}",
                f"-I{build}",
                "-o",
                str(exe),
                str(HERE / "runner_test.cc"),
                str(ROOT / "src" / "next" / "host" / "runner.cc"),
                "-lxrt++",
                "-lxrt_coreutil",
            ],
            check=True,
        )
        subprocess.run(
            [
                str(exe),
                xclbin,
                str(waves),
                str(case),
                str(format_code),
                str(idle),
            ],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
