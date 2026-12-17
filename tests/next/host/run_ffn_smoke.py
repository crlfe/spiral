#!/usr/bin/env python3
"""Build the mixed next template and run the fused FFN-chain smoke."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = HERE / "build" / "ffn_smoke"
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
            "32",
            "--output-col-tiles",
            "16",
            "--wave-rows",
            "1024",
            "--format",
            "mixed",
        ],
        check=True,
    )
    xclbin = (template / "xclbin.txt").read_text().strip()
    case = BUILD / "case"
    subprocess.run(
        [sys.executable, str(HERE / "gen_ffn_smoke.py"), str(case)],
        check=True,
    )
    exe = BUILD / "ffn_smoke"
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
    subprocess.run([str(exe), str(case), xclbin], check=True)

    # Hidden 7680 exercises balanced uneven chunk counts across FFN groups.
    uneven_case = BUILD / "case_7680"
    subprocess.run(
        [
            sys.executable,
            str(HERE / "gen_ffn_smoke.py"),
            str(uneven_case),
            "--hidden",
            "7680",
        ],
        check=True,
    )
    subprocess.run([str(exe), str(uneven_case), xclbin], check=True)

    # Also exercise multiple GEGLU output chunks per FFN wave group.
    chunk_template = BUILD / "chunk_template"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "src" / "next" / "build.py"),
            "--out",
            str(chunk_template),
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
            "--format",
            "mixed",
        ],
        check=True,
    )
    chunk_xclbin = (chunk_template / "xclbin.txt").read_text().strip()
    chunk_exe = BUILD / "ffn_chunk_smoke"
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
            f"-I{chunk_template}",
            "-o",
            str(chunk_exe),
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
    subprocess.run([str(chunk_exe), str(case), chunk_xclbin], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
