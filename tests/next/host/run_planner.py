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
            f"-I{ROOT / 'src'}",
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

    fixed64 = BUILD / "fixed64"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "src" / "next" / "build.py"),
            "--out",
            str(fixed64),
            "--groups",
            "8",
            "--computes",
            "4",
            "--max-col-tiles",
            "16",
            "--output-col-tiles",
            "4",
            "--wave-rows",
            "256",
            "--batch-rows",
            "4",
            "--input-value-budget",
            "1024",
            "--output-tile-budget",
            "64",
            "--accum-tile-row-budget",
            "256",
            "--max-batch-rows",
            "8",
            "--format",
            "mixed",
        ],
        check=True,
    )
    ffn_exe = fixed64 / "planner_ffn_test"
    subprocess.run(
        [
            "clang++",
            "-O2",
            "-g",
            "-std=c++17",
            f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'src' / 'next' / 'host'}",
            f"-I{ROOT / 'integrations' / 'llama.cpp'}",
            f"-I{LLAMA / 'ggml' / 'include'}",
            f"-I{LLAMA / 'ggml' / 'src'}",
            f"-I{fixed64}",
            "-o",
            str(ffn_exe),
            str(HERE / "planner_ffn_test.cpp"),
            str(ROOT / "integrations" / "llama.cpp" / "spiral_planner.cpp"),
        ],
        check=True,
    )
    subprocess.run([str(ffn_exe)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
