#!/usr/bin/env python3
"""Build the Q4_0 template and run the one-node E2B planner/runner smoke."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = HERE / "build" / "smoke"
LLAMA = ROOT.parent / "llama.cpp"


def main() -> int:
    template = BUILD / "template"
    case = BUILD / "case"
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
            "--bands",
            "2",
            "--max-col-tiles",
            "8",
            "--tiles-per-object",
            "4",
            "--wave-rows",
            "1024",
            "--format",
            "q4_0",
        ],
        check=True,
    )
    xclbin = (template / "xclbin.txt").read_text().strip()
    exe = BUILD / "spiral_next_smoke"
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
            str(ROOT / "integrations" / "llama.cpp" / "spiral_next_smoke.cpp"),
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
    cases = ((1536, 512, 4), (256, 1536, 4), (704, 512, 4), (256, 512, 10), (256, 512, 40))
    for rows, cols, vecs in cases:
        case = BUILD / f"case_{rows}x{cols}v{vecs}"
        subprocess.run(
            [
                sys.executable,
                str(HERE / "gen_smoke.py"),
                str(case),
                "--rows",
                str(rows),
                "--cols",
                str(cols),
                "--vecs",
                str(vecs),
            ],
            check=True,
        )
        subprocess.run([str(exe), str(case), xclbin], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
