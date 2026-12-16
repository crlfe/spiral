#!/usr/bin/env python3
"""Build a Q4_0 template and run the two-op shared-train smoke."""

from __future__ import annotations
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = HERE / "build" / "multi_smoke"
LLAMA = ROOT.parent / "llama.cpp"


def main() -> int:
    template = BUILD / "template"
    subprocess.run([
        sys.executable, str(ROOT / "src" / "next" / "build.py"),
        "--out", str(template), "--groups", "8", "--computes", "4",
        "--max-col-tiles", "32", "--format", "q4_0",
    ], check=True)
    xclbin = (template / "xclbin.txt").read_text().strip()
    exe = BUILD / "spiral_next_multi_smoke"
    subprocess.run([
        "clang++", "-O2", "-g", "-std=c++17",
        f"-I{ROOT / 'src'}", f"-I{ROOT / 'src' / 'next' / 'host'}",
        f"-I{ROOT / 'integrations' / 'llama.cpp'}",
        f"-I{LLAMA / 'ggml' / 'include'}", f"-I{LLAMA / 'ggml' / 'src'}",
        f"-I{template}", "-o", str(exe),
        str(ROOT / "integrations" / "llama.cpp" / "spiral_next_multi_smoke.cpp"),
        str(ROOT / "integrations" / "llama.cpp" / "spiral_next_backend.cpp"),
        str(ROOT / "integrations" / "llama.cpp" / "spiral_planner.cpp"),
        str(ROOT / "src" / "next" / "host" / "runner.cc"),
        f"-L{LLAMA / 'build-spiral' / 'bin'}", "-lggml-spiral",
        f"-Wl,-rpath,{LLAMA / 'build-spiral' / 'bin'}",
        "-lggml", "-lggml-base", "-lggml-cpu", "-lxrt++", "-lxrt_coreutil",
    ], check=True)
    for tag, cols_a, cols_b in (
        ("pair", "512", "512"),
        ("mix", "512", "256"),
        ("seq", "1536", "1536"),
    ):
        for name, cols in (("a", cols_a), ("b", cols_b)):
            subprocess.run([
                sys.executable, str(HERE / "gen_smoke.py"),
                str(BUILD / f"{tag}_{name}"),
                "--rows", "256", "--cols", cols, "--vecs", "4",
            ], check=True)
        subprocess.run([
            str(exe), str(BUILD / f"{tag}_a"), str(BUILD / f"{tag}_b"), xclbin,
        ], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
