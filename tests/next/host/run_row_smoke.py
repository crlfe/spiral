#!/usr/bin/env python3
"""Build the multi-row Q4_0 template and run a 4-row smoke."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = HERE / "build" / "row_smoke"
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
            "--format",
            "mixed",
        ],
        check=True,
    )
    xclbin = (template / "xclbin.txt").read_text().strip()
    case = BUILD / "case"
    subprocess.run(
        [
            sys.executable,
            str(HERE / "gen_smoke.py"),
            str(case),
            "--rows",
            "256",
            "--cols",
            "512",
            "--vecs",
            "4",
        ],
        check=True,
    )
    exe = BUILD / "spiral_next_row_smoke"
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
    subprocess.run([str(exe), str(case), xclbin, "2"], check=True)

    # The same template must also run a one-row decode case with runtime
    # max-columns/large-K geometry rather than the template's prefill default.
    decode_case = BUILD / "decode_case"
    subprocess.run(
        [
            sys.executable,
            str(HERE / "gen_smoke.py"),
            str(decode_case),
            "--rows",
            "256",
            "--cols",
            "512",
            "--vecs",
            "1",
        ],
        check=True,
    )
    subprocess.run([str(exe), str(decode_case), xclbin, "2"], check=True)

    ffn_case = BUILD / "ffn_case"
    subprocess.run(
        [
            sys.executable,
            str(HERE / "gen_ffn_smoke.py"),
            str(ffn_case),
            "--vecs",
            "4",
        ],
        check=True,
    )
    ffn_exe = BUILD / "ffn_row_smoke"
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
            str(ffn_exe),
            str(HERE / "ffn_smoke.cpp"),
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
    subprocess.run([str(ffn_exe), str(ffn_case), xclbin], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
