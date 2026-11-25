#!/usr/bin/env python3
"""Parallel-task soak: N concurrent greedy requests against one engine.

This is the slot (multi-task) sibling of `soak.py`.  It starts and stops the
engine itself, verifies the machine configuration, samples Tctl, the iGPU
temperature, both fans and the NPU/iGPU clocks, and reports per-slot latency
plus aggregate throughput.

Correctness is within an engine: each slot's text must match the same prompt
run alone at N=1, and every information-retrieval task must return its own
access code.  Prompts are distinct per slot, so a slot that reads another
slot's state returns the wrong code.

usage:
  slots.py --engine spiral --workload short --slots 4
  slots.py --engine rocm --workload long --slots 4 --tokens 128
  slots.py --engine flm --slots 1 --workload long
  slots.py --list

Workloads:
  short   ~128-token document with a per-slot access code
  long    ~3000-token document with a per-slot access code

The document length is the budget that differs between the workloads; the
answer budget is `--tokens` (default 128) and is the same for both.

FLM is capped at one slot unless `--flm-queued` is given: it is expected to
serialise requests, so a multi-slot FLM row is a queueing study, not a
batched-decode comparison.

`--attach URL` uses an already-running server instead of starting one; the
harness then cannot verify the server configuration, so pass `--allow-drift`
and treat the identity line as the record.
"""

import argparse
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import hostconfig
import sensors
from xdna import Xdna

HOME = os.path.expanduser("~")
REPO = Path(__file__).resolve().parents[3]
LLAMA_CPP = Path(os.environ.get("LLAMA_CPP_DIR", f"{HOME}/Projects/llama.cpp"))
# llama.cpp engines always get an explicit local GGUF through `-m`; resolve
# it once so a relative override cannot fall back to a server-side default.
MODEL = os.path.abspath(os.environ.get(
    "SPIRAL_MODEL", f"{HOME}/Projects/models/gemma-4-E2B_q4_0-it.gguf"))
PROGRAM_BUILD = Path(os.environ.get(
    "SPIRAL_PROGRAM_BUILD_DIR", REPO / "src/program/build-production"))
FLM_MODEL = os.environ.get("FLM_MODEL", "gemma4-it:e2b")

ROCM_LIBS = "/opt/rocm/lib:/opt/rocm/core-10.0/lib:/opt/rocm/lib64"
ROCM_ENV = {"HIP_VISIBLE_DEVICES": "0", "LD_LIBRARY_PATH": ROCM_LIBS}

FILLER = ("The archive records that during the {n}th survey the northern "
          "district reported steady rainfall, moderate winds, and no damage "
          "to the irrigation channels.")
CODES = ["7419", "2841", "9637", "5072", "3186", "8504", "6725", "1498"]


# --------------------------------------------------------------------------
# Workloads


def build_prompt(slot, context_tokens):
    """A deterministic IR document for one slot: (prompt, expected code).

    Every section names the task, so two slots never share a long prefix; a
    prefix cache cannot turn an N-slot run into one prefill.
    """
    code = CODES[slot % len(CODES)]
    # The filler tokenises at about 4.5 characters per token; the actual
    # count is read from the server's usage and recorded.
    target_chars = max(160, int(context_tokens * 4.5))
    head = (f"Read the documents for task {slot} and answer the question at "
            f"the end. Reply with the access code only.")
    question = f"Question: what is the vault access code for task {slot}?"
    sections = []
    total = len(head) + len(question) + 40
    n = 0
    while total < target_chars:
        n += 1
        sections.append(
            f"Document {slot}, section {n}: {FILLER.format(n=n)}")
        total += len(sections[-1]) + 1
    mid = max(1, len(sections) // 2)
    sections.insert(
        mid,
        f"Document {slot}, section {mid}: the vault access code for task "
        f"{slot} is {code}.")
    prompt = (head + "\n\n" + "\n".join(sections) + "\n\n" + question +
              "\nAnswer:")
    return prompt, code


WORKLOADS = {"short": 128, "long": 3000}


# --------------------------------------------------------------------------
# Streaming client


@dataclass
class Result:
    index: int = 0
    text: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    count_method: str = ""
    start: float = 0.0
    first: float = 0.0
    last: float = 0.0
    end: float = 0.0
    error: str = ""


def _post_stream(url, payload, timeout):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def request(base, model, prompt, tokens, extra, index=0, timeout=1800):
    payload = {"model": model, "prompt": prompt, "max_tokens": tokens,
               "temperature": 0.0, "stream": True}
    payload.update(extra)
    result = Result(index=index)
    result.start = time.monotonic()
    chunks = 0
    usage = {}
    try:
        with _post_stream(base + "/v1/completions", payload, timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            if "event-stream" not in ctype:
                obj = json.loads(resp.read())
                choice = (obj.get("choices") or [{}])[0]
                result.text = choice.get("text") or ""
                usage = obj.get("usage") or {}
                now = time.monotonic()
                result.first = result.last = now
                result.end = now
                result.output_tokens = int(usage.get("completion_tokens") or 0)
                result.prompt_tokens = int(usage.get("prompt_tokens") or 0)
                result.count_method = "usage" if usage else "none"
                return result
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                now = time.monotonic()
                if obj.get("usage"):
                    usage = obj["usage"]
                choice = (obj.get("choices") or [{}])[0]
                piece = choice.get("text")
                if piece is None:
                    piece = (choice.get("delta") or {}).get("content")
                if piece:
                    if result.first == 0.0:
                        result.first = now
                    result.last = now
                    result.text += piece
                    chunks += 1
    except (urllib.error.URLError, OSError, ValueError) as exc:
        result.error = str(exc)
    result.end = time.monotonic()
    if result.first == 0.0:
        result.first = result.end
        result.last = result.end
    result.output_tokens = int(usage.get("completion_tokens") or chunks)
    result.prompt_tokens = int(usage.get("prompt_tokens") or 0)
    result.count_method = "usage" if usage else "chunks"
    return result


# --------------------------------------------------------------------------
# Engines


class Engine:
    name = ""
    extra_payload = {}
    max_slots = 0  # 0 = no harness cap
    model = ""

    def __init__(self, slots, ctx, port, log_dir, pull=False,
                 force_tokens=False):
        self.slots = slots
        self.ctx = ctx
        self.port = port
        self.log_dir = Path(log_dir)
        self.pull = pull
        self.force_tokens = force_tokens
        self.url_override = None
        self.proc = None
        self.log_path = self.log_dir / f"{self.name}-{port}-n{self.slots}.log"

    @property
    def base(self):
        return self.url_override or f"http://127.0.0.1:{self.port}"

    def check(self):
        return None

    def command(self):
        raise NotImplementedError

    def env(self):
        return dict(os.environ)

    def cwd(self):
        return None

    def start(self):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.command(), cwd=self.cwd(),
                                     env=self.env(), stdout=log,
                                     stderr=subprocess.STDOUT, text=True)
        self._log = log

    def ready(self, timeout=180):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                tail = self._tail()
                raise SystemExit(f"{self.name}: server exited early\n{tail}")
            try:
                with urllib.request.urlopen(self.base + "/v1/models",
                                            timeout=5):
                    return
            except (urllib.error.URLError, OSError):
                time.sleep(0.5)
        raise SystemExit(f"{self.name}: server did not become ready; log "
                         f"{self.log_path}")

    def identity(self):
        try:
            with urllib.request.urlopen(self.base + "/props", timeout=5) as r:
                props = json.loads(r.read())
            nested = props.get("default_generation_settings") or {}
            n_ctx = props.get("n_ctx") or nested.get("n_ctx")
            return (f"build {props.get('build_info', '?')} "
                    f"slots {props.get('total_slots', '?')} "
                    f"n_ctx {n_ctx or '?'}")
        except (urllib.error.URLError, OSError, ValueError):
            pass
        try:
            with urllib.request.urlopen(self.base + "/v1/models",
                                        timeout=5) as r:
                models = [m["id"] for m in json.loads(r.read()).get("data", [])]
            return f"models {','.join(models[:3])}" if models else "models ?"
        except (urllib.error.URLError, OSError, ValueError):
            return "identity unavailable"

    def stop(self):
        if self.proc is None:
            return
        self.proc.send_signal(signal.SIGINT)
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)
        try:
            self._log.close()
        except (AttributeError, OSError):
            pass
        self.proc = None

    def _tail(self, lines=20):
        try:
            return "\n".join(self.log_path.read_text(errors="replace")
                             .splitlines()[-lines:])
        except OSError:
            return ""


class LlamaServer(Engine):
    def __init__(self, *args, binary=None, device="", threads=8, fa=None,
                 env=None, cwd=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.binary = binary
        self.device = device
        self.threads = threads
        self.fa = fa
        self._env = env or {}
        self._cwd = cwd
        self.model = MODEL
        self.extra_payload = {
            "cache_prompt": False,
            "stream_options": {"include_usage": True},
        }

    def check(self):
        if not self.binary or not Path(self.binary).is_file():
            raise SystemExit(
                f"{self.name}: llama-server not found at {self.binary}. "
                "Build the target with `cmake --build <dir> --target "
                "llama-server`, or set the *_SERVER environment override.")
        if not Path(self.model).is_file():
            raise SystemExit(f"{self.name}: model not found: {self.model}")

    def command(self):
        cmd = [str(self.binary), "-m", self.model, "--device", self.device,
               "-ngl", "999", "-np", str(self.slots), "-c", str(self.ctx),
               "-b", "4096", "-ub", "4096", "-t", str(self.threads),
               "--host", "127.0.0.1", "--port", str(self.port),
               "--no-webui"]
        if self.fa is not None:
            cmd += ["-fa", self.fa]
        return cmd

    def env(self):
        env = dict(os.environ)
        env.update(self._env)
        return env

    def cwd(self):
        return self._cwd


class SpiralServer(LlamaServer):
    name = "spiral"

    def check(self):
        super().check()
        if self._cwd is None:
            raise SystemExit(
                "spiral: aie.xclbin not found; build src/program or set "
                "SPIRAL_PROGRAM_BUILD_DIR")

    def __init__(self, *args, **kwargs):
        binary = (os.environ.get("SPIRAL_SERVER")
                  or first_existing(LLAMA_CPP / "build-server/bin/llama-server",
                                    LLAMA_CPP / "build-spiral/bin/llama-server"))
        # Leave the fallback thread policy to the backend: one thread for
        # decode, SPIRAL_PREFILL_THREADS (or 8) for prefill.  Setting
        # SPIRAL_CPU_THREADS in the environment forces one value for both.
        env = {}
        cwd = spiral_cwd()
        super().__init__(*args, binary=binary, device="Spiral0", env=env,
                         cwd=cwd, fa="on", **kwargs)


class RocmServer(LlamaServer):
    name = "rocm"

    def __init__(self, *args, **kwargs):
        binary = (os.environ.get("ROCM_SERVER")
                  or str(LLAMA_CPP / "build-rocm/bin/llama-server"))
        super().__init__(*args, binary=binary, device="ROCm0", threads=8,
                         fa="on", env=ROCM_ENV,
                         cwd=str(LLAMA_CPP / "build-rocm/bin"), **kwargs)


class FlmServer(Engine):
    name = "flm"
    max_slots = 1
    # FLM reports usage in a final SSE chunk only when asked for it.
    extra_payload = {"stream_options": {"include_usage": True}}

    def __init__(self, *args, queued=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.binary = os.environ.get("FLM_BIN") or shutil.which("flm")
        self.model = FLM_MODEL
        self.queued = queued
        if queued:
            self.max_slots = 0

    def check(self):
        if self.binary is None:
            raise SystemExit("flm not found; set FLM_BIN")
        res = subprocess.run([self.binary, "check", self.model],
                             capture_output=True, text=True)
        if res.returncode != 0 and not self.pull:
            hint = (f"; download it with `{self.binary} pull {self.model}` "
                    "or pass --pull")
            raise SystemExit(f"flm: model {self.model} is not installed{hint}")

    def start(self):
        if self.pull:
            res = subprocess.run([self.binary, "pull", self.model])
            if res.returncode != 0:
                raise SystemExit("flm pull failed")
        super().start()

    def command(self):
        return [self.binary, "serve", self.model, "--pmode", "turbo",
                "-p", str(self.port), "--host", "127.0.0.1",
                "--ctx-len", str(max(4096, self.ctx)),
                "-s", str(max(1, self.slots)),
                "-q", str(max(1, self.slots)), "--preemption", "0"]

    def ready(self, timeout=240):
        """FLM answers /v1/models before the model is loaded, so probe with a
        one-token completion instead."""
        deadline = time.monotonic() + timeout
        payload = json.dumps({"model": self.model, "prompt": "ok",
                              "max_tokens": 1, "temperature": 0,
                              "stream": False}).encode()
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise SystemExit(f"{self.name}: server exited early\n"
                                 f"{self._tail()}")
            try:
                req = urllib.request.Request(
                    self.base + "/v1/completions", data=payload,
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30):
                    return
            except (urllib.error.URLError, OSError):
                time.sleep(1.0)
        raise SystemExit(f"{self.name}: server did not answer a probe; log "
                         f"{self.log_path}")

    def identity(self):
        try:
            res = subprocess.run([self.binary, "version", "-j"],
                                 capture_output=True, text=True, timeout=15)
            version = json.loads(res.stdout).get("version", "?")
        except (OSError, ValueError, subprocess.SubprocessError):
            version = "?"
        return f"flm {version} model {self.model} (NPU2, own quantisation)"


ENGINES = {"spiral": SpiralServer, "rocm": RocmServer, "flm": FlmServer}


def first_existing(*paths):
    for path in paths:
        if Path(path).is_file():
            return str(path)
    return None


def spiral_cwd():
    for candidate in (PROGRAM_BUILD, LLAMA_CPP / "build-server/bin",
                      LLAMA_CPP / "build-spiral/bin"):
        if (Path(candidate) / "aie.xclbin").is_file():
            return str(candidate)
    return None


# --------------------------------------------------------------------------
# Sampler


class Sampler(threading.Thread):
    def __init__(self, paths, interval=0.5):
        super().__init__(daemon=True)
        self.paths = paths
        self.interval = interval
        self.rows = []
        self._stop_event = threading.Event()
        self._xdna = None
        try:
            self._xdna = Xdna()
        except OSError:
            pass
        self.peak_fans = [0] * len(paths["fans"])

    def run(self):
        while not self._stop_event.is_set():
            values = sensors.fans(self.paths["fans"])
            for i, value in enumerate(values):
                self.peak_fans[i] = max(self.peak_fans[i], value)
            clocks = (self._xdna.clocks() if self._xdna else (None, None))
            self.rows.append((
                time.monotonic(), sensors.rd(self.paths["cpu_c"]),
                sensors.rd(self.paths["igpu_c"]), values, *clocks,
                (sensors.rd(self.paths["igpu_mhz"]) or 0) // 1000000))
            self._stop_event.wait(self.interval)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=5)
        if self._xdna:
            self._xdna.close()

    def summary(self):
        cpu = [(r[1] or 0) / 1000 for r in self.rows]
        igpu = [(r[2] or 0) / 1000 for r in self.rows]
        mp = [r[4] for r in self.rows if r[4] is not None]
        h = [r[5] for r in self.rows if r[5] is not None]
        ig = [r[6] for r in self.rows if r[6]]
        return {
            "tctl_peak": max(cpu, default=0.0),
            "igpu_peak": max(igpu, default=0.0),
            "fan_peak": self.peak_fans,
            "npu_mp": (min(mp), max(mp)) if mp else None,
            "npu_h": (min(h), max(h)) if h else None,
            "igpu_sclk": (min(ig), max(ig)) if ig else None,
            "samples": self.rows,
        }


# --------------------------------------------------------------------------
# Cells


def _pct(values, q):
    values = sorted(values)
    if not values:
        return 0.0
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def run_concurrent(engine, prompts, tokens, timeout):
    n = len(prompts)
    results = [Result(index=i) for i in range(n)]
    barrier = threading.Barrier(n)

    def worker(i):
        barrier.wait()
        results[i] = request(engine.base, engine.model, prompts[i][0], tokens,
                             engine.extra_payload, index=i, timeout=timeout)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    t0 = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results, t0, time.monotonic()


def overlap(results):
    """Fraction of the shortest generation window covered by all slots."""
    windows = [(r.first, r.last) for r in results if not r.error]
    if len(windows) < 2:
        return 1.0
    lo = max(w[0] for w in windows)
    hi = min(w[1] for w in windows)
    shortest = min(w[1] - w[0] for w in windows)
    return max(0.0, hi - lo) / shortest if shortest > 0 else 0.0


def evaluate(results, baselines, codes, engine_name):
    ok = True
    flags = []
    identical = 0
    for r, base, code in zip(results, baselines, codes):
        if r.error:
            ok = False
            flags.append(f"slot{r.index}:error")
            continue
        if code not in r.text:
            ok = False
            flags.append(f"slot{r.index}:wrong-code")
        if r.text == base.text:
            identical += 1
        elif engine_name != "flm":
            ok = False
            flags.append(f"slot{r.index}:differs")
    if results and all(r.error for r in results):
        flags.append("all-failed")
    return ok, identical, flags


def execute_cell(engine, workload, slots, tokens, reps, paths, timeout,
                 baselines=None, quiet=False, context=None):
    ctx_tokens = context or WORKLOADS[workload]
    prompts = [build_prompt(i, ctx_tokens) for i in range(slots)]
    codes = [p[1] for p in prompts]

    # Warm the weights with a short request, then baseline every prompt alone.
    request(engine.base, engine.model, prompts[0][0], min(8, tokens),
            engine.extra_payload, timeout=timeout)
    texts = []
    cache = baselines if baselines is not None else {}
    for index, (prompt, _) in enumerate(prompts):
        key = (engine.name, workload, index)
        if key not in cache:
            cache[key] = request(engine.base, engine.model, prompt, tokens,
                                 engine.extra_payload, timeout=timeout)
        texts.append(cache[key])

    cells = []
    for rep in range(reps):
        sampler = Sampler(paths)
        sampler.start()
        results, t0, t1 = run_concurrent(engine, prompts, tokens, timeout)
        sampler.stop()
        thermal = sampler.summary()
        ok, identical, flags = evaluate(results, texts, codes, engine.name)
        good = [r for r in results if not r.error]
        produced = sum(r.output_tokens for r in good)
        wall = t1 - t0
        agg = produced / wall if wall > 0 else 0.0
        per_slot = [r.output_tokens / (r.last - r.first)
                    for r in good if r.last > r.first]
        ttft = [r.first - r.start for r in good]
        e2e = [r.end - r.start for r in good]
        tpot = [(r.last - r.first) / max(1, r.output_tokens - 1)
                for r in good if r.last > r.first]
        ov = overlap(results)
        if slots > 1 and ov < 0.5:
            flags.append(f"serialised({ov:.2f})")
        row = {
            "engine": engine.name,
            "model": engine.model,
            "command": engine.command() if engine.proc is not None else None,
            "workload": workload,
            "slots": slots,
            "tokens": tokens,
            "rep": rep,
            "aggregate_tps": agg,
            "slot_tps_median": statistics.median(per_slot) if per_slot else 0.0,
            "ttft_p50": _pct(ttft, 0.5),
            "ttft_p95": _pct(ttft, 0.95),
            "e2e_p50": _pct(e2e, 0.5),
            "tpot_p50": _pct(tpot, 0.5),
            "wall": wall,
            "produced": produced,
            "prompt_tokens": statistics.median(
                [r.prompt_tokens for r in good]) if good else 0,
            "overlap": ov,
            "identical": identical,
            "ok": ok,
            "flags": flags,
            "thermal": thermal,
            "slots_detail": [r.__dict__ for r in results],
        }
        cells.append(row)
        peak = "/".join(map(str, thermal["fan_peak"]))
        if not quiet:
            print(f"{engine.name:<6} {workload:<5} n={slots} tok={tokens:<4} "
                  f"rep={rep}  agg {agg:6.1f} t/s  slot "
                  f"{row['slot_tps_median']:6.1f}  ttft {row['ttft_p50']:6.2f}s  "
                  f"out {row['produced'] / max(1, slots):4.0f}  "
                  f"e2e {row['e2e_p50']:5.2f}s  "
                  f"tpot {row['tpot_p50'] * 1000:6.1f}ms  Tctl "
                  f"{thermal['tctl_peak']:5.1f}C fans {peak}  "
                  f"{'ok' if ok else 'FAIL'} {','.join(flags)}", flush=True)
    return cells


# --------------------------------------------------------------------------
# CLI


def build_engine(args, context=None):
    cls = ENGINES[args.engine]
    per_slot_ctx = (context or WORKLOADS[args.workload]) + args.tokens + 256
    ctx = per_slot_ctx * args.slots
    kwargs = {}
    if args.engine == "flm":
        kwargs["queued"] = args.flm_queued
    engine = cls(args.slots, ctx, args.port, args.log_dir,
                 pull=args.pull, **kwargs)
    if args.engine == "flm" and args.slots > engine.max_slots and not args.flm_queued:
        raise SystemExit(
            f"flm is capped at {engine.max_slots} slot (it is expected to "
            "serialise); pass --flm-queued to measure queueing instead")
    if args.force_tokens and args.engine != "flm":
        engine.extra_payload["ignore_eos"] = True
    return engine


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", choices=sorted(ENGINES), default="spiral")
    parser.add_argument("--workload", choices=sorted(WORKLOADS), default="short")
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=128,
                        help="answer budget, shared by the workloads")
    parser.add_argument("--context", type=int, default=0,
                        help="override the workload's document length")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--log-dir", default="/tmp/spiral-slots")
    parser.add_argument("--json", default=None)
    parser.add_argument("--allow-drift", action="store_true")
    parser.add_argument("--force-tokens", action="store_true",
                        help="ignore EOS on llama.cpp engines and emit the "
                             "whole answer budget")
    parser.add_argument("--pull", action="store_true",
                        help="let the FLM adapter download a missing model")
    parser.add_argument("--flm-queued", action="store_true",
                        help="allow N>1 FLM slots (queueing study)")
    parser.add_argument("--attach", default=None,
                        help="use a running server URL instead of starting one")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)

    if args.list:
        for name in sorted(ENGINES):
            cls = ENGINES[name]
            print(f"{name:<6} cap {cls.max_slots or 'none'}")
        print("workloads: " + ", ".join(
            f"{k}~{v}tok" for k, v in sorted(WORKLOADS.items())))
        return 0

    ports = {"spiral": 18080, "rocm": 18081, "flm": 18082}
    args.port = args.port or ports[args.engine]
    hostconfig.require(args.allow_drift)

    context = args.context or WORKLOADS[args.workload]
    if args.attach:
        engine = build_engine(args, context)
        engine.url_override = args.attach.rstrip("/")
        identity = engine.identity()
        print(f"attached to {engine.base}: {identity}", flush=True)
        paths = hostconfig.sensor_paths()
        cells = execute_cell(engine, args.workload, args.slots, args.tokens,
                             args.reps, paths, args.timeout, context=context)
    else:
        engine = build_engine(args, context)
        engine.check()
        print(f"starting {engine.name}: {engine.command()}", flush=True)
        engine.start()
        try:
            engine.ready()
            identity = engine.identity()
            print(f"identity: {identity}", flush=True)
            paths = hostconfig.sensor_paths()
            cells = execute_cell(engine, args.workload, args.slots,
                                 args.tokens, args.reps, paths, args.timeout,
                                 context=context)
        finally:
            engine.stop()

    if args.json:
        with open(args.json, "w") as out:
            json.dump({"argv": sys.argv[1:], "identity": identity,
                       "cells": cells}, out, indent=1)
        print(f"wrote {args.json}", flush=True)
    return 0 if all(cell["ok"] for cell in cells) else 1


if __name__ == "__main__":
    sys.exit(main())
