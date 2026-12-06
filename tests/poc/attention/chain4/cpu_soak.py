#!/usr/bin/env python3
"""Sustained four-slot, one-token decode soak for the CPU attention island.

This is the CPU side of the attention gate. Four concurrent slots decode one
token each, so the batch is `ne=[n_kv,1,8,4]`, the shape the NPU probe models.
`-fa off` and `SPIRAL_CPU_THREADS=1` keep the attention island on one CPU
thread. Each slot restarts at a short prompt and decodes up to the target
context, so every sweep crosses the 512- and 2048-key points.

Per-node `kq`, `kq_soft_max` and `kqv` times are summed for a local (256-wide)
and a global (512-wide) layer. The local layers are the 28 SWA layers and the
global layers are the 7 full layers (index 4, 9, 14, ...). Temperatures, fans
and iGPU temperature are sampled every 0.5 s; the late-60 s medians are the hot
values.

usage:
  cpu_soak.py --seconds 300 --context 2048
  cpu_soak.py --seconds 300 --context 2048 --kv-type bf16
  cpu_soak.py --seconds 20 --context 512 --allow-drift

The model uses the `build-server` llama.cpp build, as the earlier CPU rows did.
Set `LLAMA_CPP_DIR`, `SPIRAL_LLAMA_BUILD` or `SPIRAL_MODEL` to override the
defaults.
"""

import argparse
import json
import os
import re
import statistics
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
PORT = 8118
PROMPT_WORDS = 64
GLOBAL_IDX = {4, 9, 14, 19, 24, 29, 34}


def parse_args():
    p = argparse.ArgumentParser(description="CPU attention island soak")
    p.add_argument("--seconds", type=float, default=300.0)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--kv-type", choices=("f16", "bf16"), default="f16")
    p.add_argument("--log", type=Path,
                   default=Path("/tmp/opencode/cpu_attn_soak.log"))
    p.add_argument("--allow-drift", action="store_true")
    return p.parse_args()


def collect_steps(log_path):
    """Ordered decode steps: (n_kv, local mean us, global mean us)."""
    pat = re.compile(
        r"spiral cpu (kq-\d+|kqv-\d+|kq_soft_max-\d+)\s+\S+\s+"
        r"ne=\[([0-9]+),1,8,4\].*?([0-9.]+) us"
    )
    steps = []
    cur = {}
    with open(log_path, errors="replace") as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            name, nkv, us = m.group(1), int(m.group(2)), float(m.group(3))
            idx = int(name.split("-")[-1])
            kind = name.split("-")[0]
            if kind == "kq":
                if 0 in cur:
                    steps.append(cur)
                    cur = {}
                cur[idx] = {"nkv": nkv, "kq": us}
            elif idx in cur:
                cur[idx][kind] = us
    if 0 in cur:
        steps.append(cur)

    rows = []
    for st in steps:
        loc, glob, nkv = [], [], None
        for idx, d in st.items():
            if "kq" not in d:
                continue
            nkv = d["nkv"]
            total = d["kq"] + d.get("kq_soft_max", 0.0) + d.get("kqv", 0.0)
            (glob if idx in GLOBAL_IDX else loc).append(total)
        if nkv is not None and loc and glob:
            rows.append((nkv, statistics.mean(loc), statistics.mean(glob)))
    return rows


def binned(rows, target, halfwidth=32):
    sel = [r for r in rows if abs(r[0] - target) <= halfwidth]
    if not sel:
        return None
    return {
        "n": len(sel),
        "nkv_median": statistics.median(r[0] for r in sel),
        "local_median_us": round(statistics.median(r[1] for r in sel), 1),
        "global_median_us": round(statistics.median(r[2] for r in sel), 1),
    }


def main():
    args = parse_args()
    hostconfig.require(args.allow_drift)
    paths = hostconfig.sensor_paths()
    cpu_c, igpu_c, fans = paths["cpu_c"], paths["igpu_c"], paths["fans"]

    base_t = (sensors.rd(cpu_c) or 0) / 1000
    print(f"idle {base_t:.1f} C fans {sensors.fans(fans)}", flush=True)
    cool = sensors.wait_cool(cpu_c, fans, limit=42.0, timeout=600)
    print(f"cooldown {cool}", flush=True)

    prompt = " ".join(
        ("The quick brown fox jumps over the lazy dog. " * 64).split()
        [:PROMPT_WORDS])
    env = dict(os.environ, SPIRAL_PROFILE_CPU="1", SPIRAL_CPU_THREADS="1")
    cmd = [
        str(LLAMA_BIN / "llama-server"), "-m", MODEL,
        "--device", "Spiral0", "-ngl", "999", "-np", "4", "-c", "16384",
        "-b", "4096", "-ub", "4096", "-t", "8", "-fa", "off",
        "-ctk", args.kv_type, "-ctv", args.kv_type, "--host",
        "127.0.0.1", "--port", str(PORT), "--no-webui", "--ignore-eos",
        "-lv", "4",
    ]
    log = open(args.log, "w")
    proc = subprocess.Popen(cmd, cwd=str(LLAMA_BIN), env=env,
                            stdout=log, stderr=subprocess.STDOUT)

    samples = []
    stop = threading.Event()

    def sampler():
        t0 = time.monotonic()
        while not stop.is_set():
            samples.append((time.monotonic() - t0, sensors.rd(cpu_c),
                            sensors.rd(igpu_c), sensors.fans(fans)))
            time.sleep(0.5)

    cycles = 0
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

        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        start = time.monotonic()

        def one(n_predict):
            body = json.dumps({
                "prompt": prompt, "n_predict": n_predict,
                "temperature": 0.0, "cache_prompt": False, "stream": False,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/completion", data=body,
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=1200) as r:
                    r.read()
            except Exception:
                pass

        n_predict = args.context - PROMPT_WORDS
        while True:
            left = args.seconds - (time.monotonic() - start)
            if left <= 0:
                break
            ts = [threading.Thread(target=one, args=(n_predict,), daemon=True)
                  for _ in range(4)]
            for t in ts:
                t.start()
            for t in ts:
                remaining = args.seconds - (time.monotonic() - start)
                if remaining <= 0:
                    break
                t.join(timeout=remaining)
            cycles += 1
            print(f"cycle {cycles} done at {time.monotonic()-start:.1f}s",
                  flush=True)
            if any(t.is_alive() for t in ts):
                break
        stop.set()
        th.join(timeout=2)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()

    run_t = [s for s in samples if s[0] <= args.seconds]
    temps = [(s[1] or 0) / 1000 for s in run_t]
    ig = [(s[2] or 0) / 1000 for s in run_t]
    fan_series = [max(s[3]) for s in run_t]
    times = [s[0] for s in run_t]
    pi = sensors.plateau(times, temps, fan_series)
    Path(str(args.log) + ".samples.json").write_text(json.dumps(
        [{"t": round(s[0], 2), "tctl_c": s[1], "igpu_c": s[2],
          "fans": s[3]} for s in samples]))
    late = [s for s in run_t if s[0] >= args.seconds - 60]
    late_t = [(s[1] or 0) / 1000 for s in late]
    late_f = [max(s[3]) for s in late]

    rows = collect_steps(args.log)
    # The first cycle starts cold; the later half is the hot window.
    hot_rows = rows[len(rows) // 2:] if len(rows) > 100 else rows
    report = {
        "seconds": args.seconds,
        "cycles": cycles,
        "steps": len(rows),
        "tctl_peak_c": max(temps) if temps else None,
        "tctl_plateau_c": None if pi is None else temps[pi],
        "plateau_at_s": None if pi is None else times[pi],
        "tctl_late60_median_c": statistics.median(late_t) if late_t else None,
        "igpu_peak_c": max(ig) if ig else None,
        "fan_peak": max(fan_series) if fan_series else None,
        "fan_late60_max": max(late_f) if late_f else None,
        "nkv_range": [rows[0][0], rows[-1][0]] if rows else None,
    }
    for label, target in (("512", 512), ("2048", 2048)):
        report[label] = binned(hot_rows, target)
    if report["512"] and report["2048"]:
        loc = report["512"]["local_median_us"]
        loc2048 = report["2048"]["local_median_us"]
        glob = report["2048"]["global_median_us"]
        report["mix_local512_global2048_us"] = round((28 * loc + 7 * glob) / 35, 1)
        report["mix_cpu_actual_us"] = round((28 * loc2048 + 7 * glob) / 35, 1)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
