#!/usr/bin/env python3
"""Build the Q4_0 planner template and run the structural planner test."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = HERE / "build" / "planner"
LLAMA = ROOT.parent / "llama.cpp"


def main() -> int:
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "src" / "next" / "build.py"),
            "--out",
            str(BUILD),
            "--groups",
            "8",
            "--computes",
            "4",
            "--bands",
            "2",
            "--format",
            "q4_0",
        ],
        check=True,
    )
    exe = BUILD / "planner_test"
    subprocess.run(
        [
            "clang++",
            "-O2",
            "-g",
            "-std=c++17",
            f"-I{ROOT / 'src' / 'next' / 'host'}",
            f"-I{ROOT / 'integrations' / 'llama.cpp'}",
            f"-I{LLAMA / 'ggml' / 'include'}",
            f"-I{LLAMA / 'ggml' / 'src'}",
            f"-I{BUILD}",
            "-o",
            str(exe),
            str(HERE / "planner_test.cpp"),
            str(ROOT / "integrations" / "llama.cpp" / "spiral_planner.cpp"),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
