#!/usr/bin/env python3
"""Build the attention-capable template and run the hand-built layer test."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = HERE / "build" / "attention_test"


def main() -> int:
    template = BUILD / "template"
    subprocess.run(
        [
            sys.executable, str(ROOT / "src" / "next" / "build.py"),
            "--out", str(template),
            "--groups", "8", "--computes", "4",
            "--max-col-tiles", "32", "--output-col-tiles", "16",
            "--wave-rows", "1024", "--format", "q4_0",
        ],
        check=True,
    )
    xclbin = (template / "xclbin.txt").read_text().strip()
    exe = BUILD / "attention_runner_test"
    subprocess.run(
        [
            "clang++", "-O2", "-g", "-std=c++17",
            f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'src' / 'next' / 'host'}",
            f"-I{template}",
            "-o", str(exe),
            str(HERE / "attention_runner_test.cc"),
            str(ROOT / "src" / "next" / "host" / "runner.cc"),
            "-lxrt++", "-lxrt_coreutil",
        ],
        check=True,
    )
    cases = (
        ("swa256", 256, 512, 512, 511),
        ("dense512", 512, 2048, 0, 2047),
    )
    for name, d, keys, window, pos in cases:
        case = BUILD / name
        subprocess.run(
            [
                sys.executable, str(HERE / "gen_attention_case.py"), str(case),
                "--head-dim", str(d), "--keys", str(keys),
                "--window", str(window), "--position", str(pos),
            ],
            check=True,
        )
        # Keep smoke/template path stable.
        subprocess.run([str(exe), str(case), xclbin], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
