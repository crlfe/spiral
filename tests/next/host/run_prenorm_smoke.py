#!/usr/bin/env python3
"""Build the production-shaped template and run the RMSNorm-gain prelude smoke."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = HERE / "build" / "prenorm_smoke"
LLAMA = ROOT.parent / "llama.cpp"


def main() -> int:
    template = BUILD / "template"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "src" / "next" / "build.py"),
            "--out",
            str(template),
            "--groups",
            "8",
            "--computes",
            "4",
            "--max-col-tiles",
            "24",
            "--output-col-tiles",
            "4",
            "--wave-rows",
            "256",
            "--batch-rows",
            "4",
            "--input-value-budget",
            "1024",
            "--output-tile-budget",
            "16",
            "--accum-tile-row-budget",
            "96",
            "--max-batch-rows",
            "4",
            "--format",
            "mixed",
        ],
        check=True,
    )
    xclbin = (template / "xclbin.txt").read_text().strip()
    case = BUILD / "case"
    subprocess.run(
        [sys.executable, str(HERE / "gen_prenorm_smoke.py"), str(case)],
        check=True,
    )
    exe = BUILD / "prenorm_smoke"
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
            f"-I{template}",
            "-o",
            str(exe),
            str(HERE / "prenorm_smoke.cpp"),
            str(ROOT / "integrations" / "llama.cpp" / "spiral_next_backend.cpp"),
            str(ROOT / "integrations" / "llama.cpp" / "spiral_planner.cpp"),
            str(ROOT / "src" / "next" / "host" / "runner.cc"),
            f"-L{LLAMA / 'build-spiral' / 'bin'}",
            "-lggml-spiral",
            f"-Wl,-rpath,{LLAMA / 'build-spiral' / 'bin'}",
            "-lggml",
            "-lggml-base",
            "-lggml-cpu",
            "-lxrt++",
            "-lxrt_coreutil",
        ],
        check=True,
    )
    subprocess.run([str(exe), str(case), xclbin, "0.01"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
