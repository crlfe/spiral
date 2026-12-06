#!/usr/bin/env python3
"""Dump real decode FLASH_ATTN_EXT tensors for the NPU parity test.

The Spiral backend writes a dump when `SPIRAL_DUMP_ATTN` is set (the
`SPIRAL_DUMP_ATTN_*` variables select the node, ring and batch).  This driver
starts `llama-server` with `-fa on`, a BF16 KV cache by default, and four
concurrent decode slots, then prints the dump files.

The unified-cache path (`--kv-unified`) is the default: it enables
`Flash Attention over K/V rows`, so the dump carries the per-sequence row list
and the 512-row SWA window.  `--no-kv-unified` keeps the separate-cache path,
whose local layers use the full base-cache mask.

The dump is the host side of `fa_parity.py`:

  Q      F32 [head_dim, 1, 8, slots]
  K, V   BF16 [head_dim, n_kv, 1, slots]
  mask   F16  [n_kv, 1, 1, slots]
  out    F32 [head_dim, 8, 1, slots]

usage:
  fa_dump.py --tokens 2047 --out /tmp/opencode/attn_dump
  fa_dump.py --tokens 511 --slots 1 --cache-type f16 --out ...

Requires a backend built from this repository's `ggml-spiral.cpp`; the dump
hook is compiled in but stays off unless the environment variable is set.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC_ROOT = next(
    path for path in (HERE, *HERE.parents)
    if (path / "src" / "funcs" / "tests").is_dir()
)
sys.path.insert(0, str(SRC_ROOT / "tests" / "bench" / "soak"))

import hostconfig  # noqa: E402
import sensors  # noqa: E402

HOME = os.path.expanduser("~")
LLAMA_CPP = Path(os.environ.get("LLAMA_CPP_DIR", f"{HOME}/Projects/llama.cpp"))
LLAMA_BUILD = os.environ.get("SPIRAL_LLAMA_BUILD", "build-server")
LLAMA_BIN = LLAMA_CPP / LLAMA_BUILD / "bin"
MODEL = os.path.abspath(os.environ.get(
    "SPIRAL_MODEL", f"{HOME}/Projects/models/gemma-4-E2B_q4_0-it.gguf"))
PORT = 8119
FILLER = "The quick brown fox jumps over the lazy dog. "


def parse_args():
    p = argparse.ArgumentParser(description="dump FLASH_ATTN_EXT tensors")
    p.add_argument("--tokens", type=int, default=2047,
                   help="target prompt token count (server adds BOS)")
    p.add_argument("--slots", type=int, choices=(1, 4), default=4)
    p.add_argument("--cache-type", choices=("f16", "bf16"), default="bf16")
    p.add_argument("--no-kv-unified", action="store_true",
                   help="use separate per-slot caches (no kv_rows)")
    p.add_argument("--out", type=Path,
                   default=Path("/tmp/opencode/attn_dump"))
    p.add_argument("--max", type=int, default=8,
                   help="ring size; the last N attention nodes are kept")
    p.add_argument("--allow-drift", action="store_true")
    return p.parse_args()


def post(path, body):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def build_prompt(target):
    words = (FILLER * max(1, target // 10)).split()
    while True:
        text = " ".join(words)
        n = len(post("/tokenize", {"content": text})["tokens"])
        if n == target:
            return text, n
        if n < target:
            words.append("word")
        else:
            words.pop()
        if not words:
            raise SystemExit("empty prompt")


def main():
    args = parse_args()
    hostconfig.require(args.allow_drift)
    paths = hostconfig.sensor_paths()
    print("idle", sensors.rd(paths["cpu_c"]) / 1000,
          sensors.fans(paths["fans"]), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("attn_*.bin"):
        old.unlink()
    env = dict(
        os.environ,
        SPIRAL_DUMP_ATTN=str(args.out),
        SPIRAL_DUMP_ATTN_MAX=str(args.max),
        SPIRAL_DUMP_ATTN_RING="1",
        SPIRAL_DUMP_ATTN_BATCH="0" if not args.no_kv_unified
        else str(args.slots),
        SPIRAL_PROFILE_CPU="1",
    )
    cmd = [
        str(LLAMA_BIN / "llama-server"), "-m", MODEL, "--device", "Spiral0",
        "-ngl", "999", "-np", str(args.slots), "-c", "16384", "-b", "4096",
        "-ub", "4096", "-t", "8", "-fa", "on",
        "-ctk", args.cache_type, "-ctv", args.cache_type,
        *([] if args.no_kv_unified else ["--kv-unified"]),
        "--host", "127.0.0.1", "--port", str(PORT), "--no-webui",
        "--ignore-eos", "-lv", "4",
    ]
    log = open(str(args.out.parent / "fa_dump_server.log"), "w")
    proc = subprocess.Popen(cmd, cwd=str(LLAMA_BIN), env=env, stdout=log,
                            stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/health", timeout=1
                ) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            if proc.poll() is not None:
                raise SystemExit(f"server exited {proc.returncode}")
            time.sleep(0.5)
        else:
            raise SystemExit("server did not become ready")
        prompt, n = build_prompt(args.tokens)
        print(f"prompt tokens: {n}", flush=True)

        def one():
            post("/completion", {
                "prompt": prompt, "n_predict": 2, "temperature": 0.0,
                "cache_prompt": False, "stream": False})

        threads = [threading.Thread(target=one) for _ in range(args.slots)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()
    for f in sorted(args.out.glob("attn_*.bin")):
        print(f, f.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
