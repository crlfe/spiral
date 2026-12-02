> Role: orientation. Current as of 2026-12-01. History: `git log -- tests/bench/README.md`.

# Bench experiments

Small standalone experiments that answer one question at a time about the AMD
XDNA2 NPU. This is a staging area for understanding and optimisation, not a
test suite:

- nothing under `src/` imports these files;
- nothing here is gated by CI;
- a proven helper moves to `src/quants/common/`;
- a confirmed finding is recorded in
  [`MEASUREMENTS.md`](MEASUREMENTS.md) and, if it is a production technique, in
  `src/quants/DESIGN.md`.

## Experiments

| file                 | question                                                                                                                                                                            |
| :------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `float16_support.py` | Which float16 operations does the compiler and XDNA2 accept?                                                                                                                        |
| `float16_convert.py` | How fast is raw float16 to f32?                                                                                                                                                     |
| `float16_scale.py`   | How do we split and apply float16-derived scales with two or three bf16 terms?                                                                                                      |
| `mul/`               | How do bf16 mmul shapes and a dedicated single-vector matvec compare on the same tile, and what do accumulator chains and lane width buy?                                           |
| `mmul_q4_0.py`       | How do Q4_0 dequant + emulated mmul formulations compare when operands start in L1, and does reusing a dequantized tile across row groups pay?                                      |
| `tile/flow.py`       | How does an 8-group x 4-index 256x16 dataflow budget L1, schedule the reduce-right cascade, and what weight bandwidth does the transport reach?                                     |
| `overlay/`           | Can one packetized 32-tile write replace 32 blockwrites for a 4 KiB program-memory slot? The synthetic overlap is a transport measurement; the real tail is written at a lock wait. |
| `packets/`           | Can one shim MM2S carry weights while the other carries packetized inputs/config and one broadcast slot-control rule, and where does the channel map stop working?                  |
| `slots/`             | Do our own resident and the real Q4_0/Q6_K dequant-mmul tails fit the 8 KiB + 2 x 4 KiB program-memory split?                                                                       |

Numbers for all of these experiments are in [`MEASUREMENTS.md`](MEASUREMENTS.md).
Each experiment's README explains the method, layout and caveats; production
numbers stay in [`../../docs/measurements.md`](../../docs/measurements.md).

The `mul/` probes isolate the bf16 multiply: `mmul_support.py` for `aie::mmul`
shapes and chains, `mv.py` for the dedicated single-vector matvec, and
`mv_tile.py` for the row-pair tile matvec. The chain model, the peeling API and
the design levers are in [`mul/README.md`](mul/README.md).

The overlay experiment is a directory with a driver, host harness and device
sources; its layout and transactions are in
[`overlay/README.md`](overlay/README.md).

The `packets/` probe is the one-column channel map for the next-gen flow:
weights circuit, inputs/config packet-switched, and one broadcast slot-control
rule sharing the input channel. The generic per-row control overlay hits the
four-packet-rule limit; the broadcast rule compiles and passes its maskpolls on
device. A copy-kernel run verifies that the packetized input reaches all four
compute tiles, and a real Q4_0 mmul consumer verifies through the same path. See
[`packets/README.md`](packets/README.md).

The `slots/` demo keeps our own resident and real `src/quants` tails inside the
2 x 4 KiB slots. The kept array demo streams a single-format weight object per
stage, builds both formats for both slot bases, and alternates Q4_0/Q6_K across
the two slots on all 32 tiles. A slot write is safe only while the tile is
blocked on a lock; a concurrent write during execution is not safe. No core
disable is needed for the lock-wait form. See
[`slots/README.md`](slots/README.md).

Each experiment is a Python driver plus a `.aie.cc` kernel shim. Shared
compile/run/trace code is in `bench_common.py`; shared device helpers are in
`float16_bench.aie.h`. Every probe reports cycles, values per iteration, a
correctness number against a NumPy reference, and the compiler diagnostic for
anything that does not build.

## Running

```sh
source tools/env.sh
cd tests/bench
python float16_scale.py
```

Useful flags:

```sh
python float16_scale.py --list            # probe names
python float16_scale.py --compile-only    # no device or tracing
python float16_scale.py --probe float16_shift_split_bf16
python float16_scale.py --seed 7
```

`--compile-only` uses the same Peano invocation as the JIT path, so it needs the
AIE environment but not the device. The trace ring occasionally drops the
closing `event1()`; the driver retries that run up to three times.

## Best choices

| condition                                                                           | choice                                                           |
| :---------------------------------------------------------------------------------- | :--------------------------------------------------------------- |
| Canonical two-byte float16 scales, exact, denorms required                          | exponent-add denorm, 32-wide: `float16_expadd_split_bf16_denorm` |
| Canonical two-byte float16 scales, exact, denorms can be flushed or host pre-biased | exponent-add flush, 32-wide: `float16_expadd_split_bf16_flush`   |
| Host may re-encode the scale bytes, ~0.1% scale error is acceptable                 | packed 16-bit encoding, 32-wide: `float16_packed16_split_bf16`   |
| Exact host-precomputed pair, and two extra bytes per scale is affordable            | host bf16 hi/lo planes, as used by `q4_0_hilo`                   |
| Three-term Q6_K scale preparation                                                   | rounded hardware split with the 32-lane `q6k_3term_prep`         |
| Two-term int8 scale application                                                     | `int8_scale_bf16_2term`                                          |

The default probes are 32-wide because 32 bf16 lanes is the native 512-bit
width; `_x8` and `_x16` names remain for history and format-shaped cases. The
packed 16-bit format is the fastest two-term path and handles denormals without
a device branch, but it is not bit-exact. Cycles and error numbers are in
[`MEASUREMENTS.md`](MEASUREMENTS.md).

## Device and soak harnesses

`soak/` measures whole-system behaviour (`Tctl`, iGPU temperature, both fan
tachometers, NPU clocks) for the CPU, iGPU and NPU paths. The measurement
configuration, procedure and acceptance bar are in
[`../../docs/measurements.md`](../../docs/measurements.md); the harnesses verify
that configuration first and refuse to measure when it drifts.

| file                 | purpose                                                                                                                   |
| :------------------- | :------------------------------------------------------------------------------------------------------------------------ |
| `soak/hostconfig.py` | read and verify the measurement configuration; prints restore commands and exits 2 on drift (`--allow-drift` to override) |
| `soak/soak.py`       | long generation per device (`cpu`, `npu`, `igpu`) until temperatures and fan RPM plateau, then cool back to idle          |
| `soak/headsoak.py`   | NPU-only busy loop (`src/program ./test --head-soak`) with no CPU fallback                                                |
| `soak/device_ab.py`  | one short generation per device with cooldown and temperature/fan sampling                                                |
| `soak/endpoint.py`   | soak any local OpenAI-compatible endpoint, so servers can be compared on the same machine state                           |
| `soak/slots.py`      | N concurrent greedy tasks against one engine, with per-slot latency, concurrency and within-engine correctness checks     |
| `soak/slotmatrix.py` | the engine × slot-count × workload matrix, rotated and cooled back between engines                                        |
| `soak/xdna.py`       | read NPU clocks and power mode through `DRM_IOCTL_AMDXDNA_GET_INFO`                                                       |

```sh
python3 tests/bench/soak/hostconfig.py
python3 tests/bench/soak/soak.py npu 3000
python3 tests/bench/soak/headsoak.py
python3 tests/bench/soak/device_ab.py cpu 300
python3 tests/bench/soak/slots.py --engine spiral --workload short --slots 4
python3 tests/bench/soak/slots.py --engine spiral --workload long --context 2048 --slots 1
python3 tests/bench/soak/slotmatrix.py --engines spiral,rocm,flm --slots 1,4
```

`slots.py` starts and stops the engine itself and verifies the machine
configuration first. Workloads are information-retrieval documents of about
128 (`short`) or 3000 (`long`) tokens with a per-slot access code; each slot
gets a distinct document, so cross-slot state shows up as the wrong code.
Correctness is within an engine: a slot must match its own single-slot
baseline, and the answer must contain that slot's code. The answer stops
naturally at EOS, so both engines do the same task; `--force-tokens` adds
`ignore_eos` to the llama.cpp engines when a fixed decode length is wanted.
The scripts print per-slot and aggregate throughput, TTFT, end-to-end time,
TPOT, the peak `Tctl`/fans and a concurrency overlap factor. FLM is capped at
one slot by default because it is expected to serialise; `--flm-queued`
measures that explicitly instead of pretending it is batched decode, and the
overlap column shows whether a run actually did run in parallel. The FLM
adapter serves `$FLM_MODEL` (default `gemma4-it:e2b`) with `--pmode turbo` and
`--ctx-len max(4096, context)`, and probes with one token because `/v1/models`
answers before the model is loaded; `--pull` downloads a missing model. Both
llama.cpp adapters always pass an explicit local GGUF (`$SPIRAL_MODEL`,
resolved to an absolute path) with `-m`; they never rely on a server-side
default. They also pin `-fa on`. The Spiral backend uses one fallback CPU
thread for decode and `min(8, cores)` for prefill (`SPIRAL_CPU_THREADS` forces
one value, `SPIRAL_PREFILL_THREADS` tunes the prefill count), which takes a
3k-token prompt from 13.3 s to 10.1 s. `--context N` overrides the workload's
document length for a prefill sweep.

The llama.cpp adapters need a `llama-server` in the Spiral and ROCm build
directories (`cmake --build <dir> --target llama-server`). The Spiral adapter
runs the server from the directory that holds `aie.xclbin`
(`$SPIRAL_PROGRAM_BUILD_DIR`). `--attach URL` points the client at a server
someone else started; the harness then cannot verify that server's flags, so
the identity line is the record.

Paths are resolved from the repo and from hwmon names, not fixed indices. The
harnesses take `LLAMA_CPP_DIR`, `SPIRAL_MODEL` and `SPIRAL_PROGRAM_BUILD_DIR`
overrides for the llama.cpp checkout, the GGUF and the device build; defaults
are relative to the repository and `$HOME` and are listed in the script
docstrings. Power is deliberately not measured.

## Deferred

- **`MEMORY_STALL` trace event.** The default trace records it (AIE2P value
  23) but it has never fired for these probes. Revisit only if a kernel shows
  an unexplained cycle gap that looks like bank contention; the experiment is a
  matched same-bank/separate-bank pair with identical instruction counts.
- **Phasing out `_x8`/`_x16` probes** once no consumer needs them. The narrow
  variants remain for format-shaped cases such as a Q4_0 block's eight column
  scales.
- **A full 4-subgroup Q6_K apply demo** consuming the 32-lane prepared terms,
  if the Q4_0/Q6_K work needs it.
