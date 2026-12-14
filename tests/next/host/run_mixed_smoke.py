#!/usr/bin/env python3
"""Build the mixed Q4_0/Q6_K template and run both formats."""

from __future__ import annotations
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = HERE / "build" / "mixed_smoke"
LLAMA = ROOT.parent / "llama.cpp"


def main() -> int:
    template = BUILD / "template"
    subprocess.run([
        sys.executable, str(ROOT / "src" / "next" / "build.py"),
        "--out", str(template), "--groups", "8", "--computes", "4",
        "--bands", "2", "--max-col-tiles", "8", "--tiles-per-object", "1",
        "--wave-rows", "1024", "--format", "mixed",
    ], check=True)
    xclbin = (template / "xclbin.txt").read_text().strip()
    exe = BUILD / "spiral_next_mixed_smoke"
    subprocess.run([
        "clang++", "-O2", "-g", "-std=c++17",
        f"-I{ROOT / 'src'}", f"-I{ROOT / 'src' / 'next' / 'host'}",
        f"-I{ROOT / 'integrations' / 'llama.cpp'}",
        f"-I{LLAMA / 'ggml' / 'include'}", f"-I{LLAMA / 'ggml' / 'src'}",
        f"-I{template}", "-o", str(exe),
        str(ROOT / "integrations" / "llama.cpp" / "spiral_next_smoke.cpp"),
        str(ROOT / "integrations" / "llama.cpp" / "spiral_next_backend.cpp"),
        str(ROOT / "integrations" / "llama.cpp" / "spiral_planner.cpp"),
        str(ROOT / "src" / "next" / "host" / "runner.cc"),
        f"-L{LLAMA / 'build-spiral' / 'bin'}", "-lggml-spiral",
        f"-Wl,-rpath,{LLAMA / 'build-spiral' / 'bin'}",
        "-lggml", "-lggml-base", "-lggml-cpu", "-lxrt++", "-lxrt_coreutil",
    ], check=True)
    cases = (
        ("q4", 256, 512, "q4_0", "2"),
        ("q6", 512, 512, "q6_k", "14"),
    )
    for name, rows, cols, fmt, code in cases:
        case = BUILD / name
        subprocess.run([
            sys.executable, str(HERE / "gen_smoke.py"), str(case),
            "--rows", str(rows), "--cols", str(cols), "--format", fmt,
        ], check=True)
        subprocess.run([str(exe), str(case), xclbin, code], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
