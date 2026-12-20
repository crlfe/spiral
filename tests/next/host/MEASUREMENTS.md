> Role: record. Measured 2026-12-16. History:
> `git log -- tests/next/host/MEASUREMENTS.md`.

# Next host runner measurements

Measured with `python tests/next/host/run.py` on the attached NPU. The test
builds the 1x1 and 8x4 designs, runs one and three K-step waves, and submits two
train tickets in flight.

## Build

| case           | format | groups | computes | bands | waves | idle groups |
| :------------- | :----- | -----: | -------: | ----: | ----: | ----------: |
| Q4_0 bring-up  | q4_0   |      1 |        1 |     4 |     1 |           0 |
| Q4_0 8x4       | q4_0   |      8 |        4 |     2 |     3 |           1 |
| Q4_0 E2B shape | q4_0   |      8 |        4 |     2 |    24 |           4 |
| Q6_K bring-up  | q6_k   |      1 |        1 |     4 |     1 |           0 |
| Q6_K 8x4       | q6_k   |      8 |        4 |     2 |     3 |           1 |

The Q4_0 build uses 576-byte split objects and 512-byte input objects. Q6_K
uses 3392-byte split objects and 2048-byte input objects. The 8x4 cases idle the
last group.

The measured xclbin hashes were `ee251e05f3bc` (Q4 1x1), `ff48ce139040` (Q4
8x4 and E2B shape), `88aef8936e2b` (Q6 1x1), and `1f73409a25c0` (Q6 8x4). The
E2B shape is a 1536x512 Q4_0 matmul: 24 reduction waves, four active groups, two
bands, and four idle groups. The first ticket of that run took 4153.8 us; the
steady value above is the second ticket.

## Wall time

Steady submission, second sequential ticket. Times include host buffer upload,
command build, start, wait, and output sync; they are not kernel-only.

| case              | total (us) | wait (us) | upload (us) | start (us) |
| :---------------- | ---------: | --------: | ----------: | ---------: |
| Q4_0 1x1          |      122.1 |     109.8 |         1.5 |        9.3 |
| Q4_0 8x4, 3 waves |      305.6 |     276.8 |         6.7 |       13.1 |
| Q4_0 E2B 24 waves |      968.3 |     788.5 |        72.2 |       59.8 |
| Q6_K 1x1          |      144.8 |     126.2 |         1.7 |       15.1 |
| Q6_K 8x4, 3 waves |      362.8 |     265.2 |        23.5 |       56.7 |

The first ticket in each process is slower because it pays device wake and
first dispatch; those values are in the test log and are not repeated here.

## Kernel size

| kernel    | `.text` (bytes) | worker stack (bytes) |
| :-------- | --------------: | -------------------: |
| Q4_0 tile |            2400 |                 8192 |
| Q6_K tile |            3600 |                 8192 |

No cycle counter or weights/cycle figure is recorded yet. The test measures
wall time only; the numbers above must not be converted to cycles with a
nominal clock.

## Next backend E2B decode

Measured 2026-12-16 on the attached NPU, short runs (no `Tctl`/fan soak), with
llama.cpp `build-spiral` at `d26efdb`, next commits `3767d0c` and `98aa20f`,
and the mixed template at xclbin hash `0648569f5121c38584cf9b1b`. Model:
`gemma-4-E2B_q4_0-it.gguf`, `-dev Spiral0 -ngl 999`, `SPIRAL_CPU_THREADS=1`.

Command profile, `llama-completion --temp 0 -n 4 -p Hello`, steady call 5:

| category              | entries | NPU entry sum (us) | avg per entry (us) |
| :-------------------- | ------: | -----------------: | -----------------: |
| FFN chains (35)       |      35 |            21923.8 |              626.4 |
| O-projection (35)     |      35 |             4509.2 |              128.8 |
| QKV (35)              |      35 |             4681.7 |              133.8 |
| Q6_K head             |       1 |             5858.4 |             5858.4 |
| **NPU total**         | **106** |        **36973.1** |                  - |

The same steady call took 41.55 ms total with 4.32 ms in CPU fallback
(1283 nodes); `llama-bench -p 0 -n 16 -r 5` measured `tg16` at
23.62 ± 0.48 t/s. A 24-token greedy completion was byte-identical to the
saved co-scheduling backend library (same boot, sequential short runs:
23.28 vs 21.05 t/s completion eval).

The fused FFN smoke (`run_ffn_smoke.py`, 256->6144->1536) passed against the
bf16 GEGLU reference with relative error 0.0053, matching the production
GEGLU chain tolerance.

### Fused head softcap

Build: next commit `3f0be59`, mixed template xclbin hash
`09c2c74df49569a2129c9b66`, measured 2026-12-16 on the attached NPU, short
runs (no soak). The final scale/tanh/scale chain is fused into the Q6_K head
epilogue, removing 3 CPU fallback nodes (1283 -> 1280 per token).

| metric                                 |           before |            after |
| :------------------------------------- | ---------------: | ---------------: |
| `tg16` (`llama-bench -p 0 -n 16 -r 5`) | 23.62 ± 0.48 t/s | 25.28 ± 0.50 t/s |
| 24-token completion eval               |        23.28 t/s |        24.88 t/s |
| steady profile total (`-n 4`)          |         41.55 ms |         39.64 ms |

Repeat short runs later drifted to 24.72 ± 0.45 t/s `tg16`, so treat the
difference as short-run A/B evidence rather than a soaked absolute rate.
24-token greedy completions for both `Hello` and the medium prompt were
byte-identical before and after fusion.

| property                        |                               value |
| :------------------------------ | ----------------------------------: |
| compute-tile `.text`            |        10,816 B of 16,384 B (66.0%) |
| free program memory             |                             5,568 B |
| softcap kernel symbol           |                               368 B |
| softcap smoke error (`256x512`) | 0.0375 relative (5e-2 golden limit) |

### Multi-row Q4_0 prefill prototype

Build: next commit `0fd5d7e`, measured 2026-12-16 on the attached NPU, short
runs (no soak). The multi-row template used `--groups 8 --computes 4
--max-col-tiles 32 --output-col-tiles 16 --wave-rows 256 --batch-rows 4
--format mixed` (xclbin hash `f418e7e2ce2317b1bc589e59`); the batch-1 baseline
used the same layout with `--wave-rows 1024 --batch-rows 1` (hash
`ab41551f6c60ce9338ac1cf9`). Q4_0 tiles are unpacked once into a local bf16
tile buffer and reused across the batch rows; the single-row decode path keeps
the fused dequant/MAC kernel.

| prompt           | tokens | prefill batch 1 | prefill batch 4 | prefill gain |
| :--------------- | -----: | --------------: | --------------: | -----------: |
| technical prompt |    320 |       75.08 t/s |      129.64 t/s |        1.73x |
| docs excerpt     |   1534 |       69.96 t/s |      110.76 t/s |        1.58x |

`llama-bench -p 0 -n 16 -r 5` decode A/B in the same boot:

| template          | batch rows |           `tg16` |
| :---------------- | ---------: | ---------------: |
| decode layout     |          1 | 24.04 ± 0.31 t/s |
| prefill prototype |          4 | 22.88 ± 0.33 t/s |
| compromise layout |          2 | 23.77 ± 0.42 t/s |

The batch-4 template costs ~5% decode throughput from larger per-entry
input/output spans; batch-2 costs ~1% and gave 95.96 t/s on the 320-token
prompt. All tested greedy completions were byte-identical between templates.
The multi-row smoke (`run_row_smoke.py`) passed a 4-row Q4_0 matmul with ULP 0
and a 4-row FFN chain with 0.0083 relative error.

Program size for the batch-4 template: `.text` 14,016 B of 16,384 B (85.5%),
2,368 B free; `q4_0_tile` symbol 4,336 B with a 2 KiB unpacked-tile stack
buffer.

### Dynamic decode/prefill geometry budgets

Build: next commits `4e094bf` and `6399895`, measured 2026-12-16 on the
attached NPU, short runs (no soak). One mixed template was built with
`--groups 8 --computes 4 --max-col-tiles 24 --output-col-tiles 4
--wave-rows 256 --batch-rows 4` (xclbin hash
`bd3ca6a87d4dfb76f8687992`), giving budgets of 16 output tiles, 96
accumulator tile-rows and 1024 input values. Planner-selected geometry:

| case          | batch rows | wave rows | output cols | max col tiles |
| :------------ | ---------: | --------: | ----------: | ------------: |
| decode / head |          1 |      1024 |          16 |            32 |
| prefill       |          4 |       256 |           4 |            24 |

| metric                            | batch-1 template | budgeted template |
| :-------------------------------- | ---------------: | ----------------: |
| decode `tg16` (`-p 0 -n 16 -r 5`) | 24.86 ± 0.44 t/s |  24.66 ± 0.32 t/s |
| 320-token prompt prefill          |        76.31 t/s |        182.12 t/s |
| 1534-token prompt prefill         |        70.07 t/s |        145.70 t/s |

The budgeted-template prefill gains are 2.39x and 2.08x over the batch-1
template with byte-identical greedy completions. Program size for this template
is 14,160 B of 16,384 B (86.4%), with 2,224 B free.

### Buffer budget sweep

Build: next commit `180fab7`, measured 2026-12-16 on the attached NPU,
sequential short runs (no soak; ~few-percent run variance). All templates used
groups 8, computes 4, mixed format, batch rows 4; only the listed slot budgets
varied. Decode was `llama-bench -p 0 -n 16 -r 5`; prompt rates were
`llama-completion --temp 0 -n 4`. Greedy medium output was verified
byte-identical on the restored current template.

| input | output | accum |       `tg16` |  pp320 | pp1534 |
| ----: | -----: | ----: | -----------: | -----: | -----: |
|  1024 |     16 |    96 | 24.07 ± 0.67 | 182.81 | 159.54 |
|  2048 |     16 |    96 | 24.40 ± 0.52 | 177.73 | 151.14 |
|  1024 |     32 |   128 | 22.21 ± 0.42 | 177.43 | 142.17 |
|  2048 |     32 |   128 | 21.80 ± 0.35 | 176.72 | 141.19 |
|  1024 |     16 |   128 | 24.90 ± 0.46 | 183.52 | 154.50 |

The 32-tile output budget loses ~8% decode and also slows prefill; doubling the
input budget to 2048 values slightly lowers prefill and does not improve
decode; raising only the accumulator budget to 128 tile-rows is neutral within
short-run noise. Keep input 1024 / output 16 / accum 96.

### Parallel-row and accumulator sweep

Build: next commit `180fab7`, measured 2026-12-16 on the attached NPU,
sequential short runs (no soak).

The batch-8 template used groups 8, computes 4, max col tiles 24, output col
tiles 4, wave rows 256, batch rows 8 (xclbin `76ab5095`), giving budgets of
2048 input values, 32 output tiles and 192 accumulator tile-rows. Greedy
320-token and 1534-token outputs were byte-identical.

| metric             |        batch 4 |                       batch 8 |
| :----------------- | -------------: | ----------------------------: |
| 320-token prefill  |     183.18 t/s |                    214.77 t/s |
| 1534-token prefill |     153.92 t/s |                    188.41 t/s |
| decode `tg16`      | ~24.1-24.9 t/s | 19.38 t/s (320-prompt decode) |

The batch-8 decode number is not a fair template comparison: the 32-tile
output budget makes 15 hidden-6144 FFN layers fall back before the FFN
geometry-fit fix (121 entries vs 106), and after keeping those layers chained
the larger 32-tile output / 2048-value input and config spans still leave
medium decode at ~19.0 t/s (repeat prefill 220 t/s), so single-template batch 8
trades decode for prefill. A batch-16 template failed buffer placement in the
core tile's 64 KiB data memory: accumulator 49,152 B + two 8,192 B input slots
+ output ring + 8,192 B stack already exceed the tile, even before config;
fitting it needs smaller budgets/rings or stack.

Boosting the accumulator budget alone on the batch-4 template (192 tile-rows,
xclbin `2d6809fb`) was neutral: `tg16` 24.40 ± 0.60 t/s, 175.96 t/s
320-token, 154.90 t/s 1534-token. Accumulator 96 is already past the threshold
where FFN chunk selection stops changing, so extra storage buys no work.

### Fixed-budget batch-size sweep

Build: next commit `8133a43`, measured 2026-12-16 on the attached NPU,
sequential short runs (no soak). All templates used explicit decoupled budgets,
groups 8, computes 4, mixed format, and input budget 1024. Prompt rates are
`llama-completion --temp 0 -n 4`; decode is `llama-bench -p 0 -n 16 -r 5`.
Greedy medium and long outputs were byte-identical to baseline on every
template.

| output | accum | max rows | xclbin     |       `tg16` |  pp320 | pp1534 |
| -----: | ----: | -------: | :--------- | -----------: | -----: | -----: |
|     32 |   192 |        4 | `9058fd69` | 20.40 ± 0.42 | 178.54 | 152.50 |
|     32 |   192 |        8 | `59cc9f29` | 20.28 ± 0.38 | 210.54 | 193.08 |
|     64 |   256 |        4 | `5b5bfbf9` | 15.67 ± 0.16 | 130.97 | 117.93 |
|     64 |   256 |        8 | `09481459` | 15.70 ± 0.07 | 214.58 | 166.37 |
|     64 |   256 |       16 | `d5e61e19` | 15.49 ± 0.40 | 243.72 | 203.63 |

Holding budgets fixed isolates the batch effect: raising max rows 4 to 8 at
32/192 lifts the two prefill rates 18% and 27%, while raising max rows 8 to 16
at 64/256 lifts them 14% and 22%. Decode is unchanged within each fixed-budget
pair. The larger 64/256 template costs decode throughput (20.3 to 15.6 t/s)
and changes planner geometry; at batch 4 it selects 16 output columns, which
leaves fewer active FFN groups and regresses prefill. Batch 16 now builds
because decoupling keeps the input budget at 1024 and accumulator at 256.

### Planner geometry override check

Build: next commit `5b7472f`, measured 2026-12-16 on the attached NPU,
sequential short runs (no soak). The fixed 1024/64/256 template with
`max_batch_rows=8` (xclbin `09481459`) was run through the runtime
`SPIRAL_NEXT_GEOMETRY` override so the physical buffers never changed. Greedy
medium and long outputs were byte-identical in every case.

| override                             |  pp320 | pp1534 |
| :----------------------------------- | -----: | -----: |
| `rows=4` (planner defaults to 16)    | 121.60 | 111.86 |
| `rows=4,output_cols=8`               | 173.63 | 139.97 |
| `rows=4,output_cols=8,wave_rows=256` | 168.16 | 155.33 |

This confirms the batch-4/64 prefill regression is planner selection: at batch
4 the default picks 16 output columns, giving the FFN gate/up wave only 3 active
groups, while overriding to 8 output columns gives 6 active groups and recovers
38-43% at 320 tokens and 25-39% at 1534 tokens within the same xclbin. The
override applies to all trains in the process, so only the prompt-eval rates
are compared here.

### FFN chain geometry scoring

Build: next commit `521da6f`, measured 2026-12-16 on the attached NPU,
sequential short runs (no soak; ~few-percent variance). The FFN selector now
evaluates every feasible `(output_cols, chunks)` pair and prefers more active
groups, then larger wave rows, wider columns and fewer chunks instead of taking
the first widest candidate.

| case                        | previous selector | score-all selector |
| :-------------------------- | ----------------: | -----------------: |
| fixed-64 / `rows=4`, pp320  |        121.60 t/s |         169.17 t/s |
| fixed-64 / `rows=4`, pp1534 |        111.86 t/s |         140.85 t/s |
| production decode `tg16`    |  24.66 ± 0.32 t/s |   25.77 ± 0.48 t/s |

The fixed-64 test used the same `09481459` xclbin and only
`SPIRAL_NEXT_GEOMETRY=rows=4`; the new selector chose FFN output 8 columns with
6 active groups instead of 16 columns with 3. Production decode likewise
switches FFN from 16 columns / 3 groups / wave 1024 to 8 columns / 6 groups /
wave 512, while batch-4 prefill geometry is unchanged. Greedy medium and long
outputs remained byte-identical, and `run_row_smoke.py` and
`run_ffn_smoke.py` passed.

### FFN balanced uneven chunk distribution

Build: next commit `834d14d`, measured 2026-12-16 on the attached NPU,
short run (no soak). The selector now minimizes work per group with the fewest
groups that reach that critical path, and supports per-group chunk counts.
E2B's FFN shapes are hidden 6144 and 12288. Hidden 6144 has 12 chunks at
output-column width 4, so the best critical path is 2 chunks and 6 balanced
groups; waking 8 groups cannot lower that path. Hidden 12288 already uses 8
groups. Production geometry is therefore unchanged; the sanity run gave
`tg16` 26.82 ± 0.52 t/s, medium-prompt 175.53 t/s prefill and 25.10 t/s
decode, with byte-identical greedy output (within short-run drift of the
earlier score-all row). The new hidden-7680 smoke selects the uneven 8-group
plan (7 groups with 2 chunks and 1 with 1) and passes with 0.0057 relative
error; the fixed-64/batch-4 regression asserts the balanced 6-group output-8
geometry.

### Single-token RMSNorm-gain prelude probe

Build: `python tests/next/host/run_prenorm_smoke.py`, 2026-12-17,
production-shaped mixed template (groups 8, computes 4, budgets 1024/16/96,
xclbin `2cd96caa`). The planner skips RMSNorm + gain host nodes feeding a
single-token Q4_0 matmul; the backend applies the f32 normalization and gain
while converting the activation row to bf16 for the existing packed input
path. No device-side prenorm code remains and `wave_rows` keeps the full input
budget.

| property        |                   prenorm |          clean `bd3ca6a8` |
| :-------------- | ------------------------: | ------------------------: |
| `.text`         | 10432 B / 16384 B (63.7%) | 14160 B / 16384 B (86.4%) |
| max stack frame |           4544 B per core |           4544 B per core |

The `1536x512` smoke fixture with a random `1 ± 0.1` gain gives
`f32_max_abs=1.61`, `f32_max_ref=589.61`, `f32_rel=0.00273`,
`f32_rms_rel=0.00170`, and `bf16_max_abs=0` against the host-normalized
reference. All host smokes and planner tests pass, and the long 4-token greedy
output matches the clean baseline.

Measured `llama-bench -p 0 -n 64 -r 3`: the earlier device-fused prenorm path
gave 22.19/21.51 t/s; moving normalization into activation packing gives
22.51/23.17 t/s, matching the clean baseline at 22.42/22.84 t/s. The host pack
removes the repeated per-compute-tile gain multiply/square sum and the
half-budget weight repack penalty.

## Attention layer wall time and build size

Measured 2026-12-18 on the attached NPU, short runs (no soak), Q4_0
attention-capable template built with `run_attention_test.py` geometry
(`--format q4_0`, 8 groups, 4 computes, 32 col tiles, 16 output col tiles,
1024 wave rows; cache directory hash `f5596d263fce15e4e97f187c`). The
hand-built layer train contains one preprocess wave and one attention wave;
each value is the median of 20 steady submits after 3 warm-up submits, with
the cache BO preloaded and no host cache sync in the loop.

| case                   | wait (us) | total (us) |
| :--------------------- | --------: | ---------: |
| SWA D=256, 512 keys    |     219.0 |      229.2 |
| dense D=512, 2048 keys |     571.0 |      608.3 |

`wait` is the XRT kernel wait after submit; `total` adds start and output sync.
The fixture is the same as `run_attention_test.py`; correctness errors are in
that script's output. These are wall-clock timings, not clock-converted cycles.

Q4_0 attention template program size after the shrink:

| property                           |                                                      value |
| :--------------------------------- | ---------------------------------------------------------: |
| compute-tile `.text`               |                                       15,328 B of 16,384 B |
| free program memory                |                                                    1,056 B |
| worker (`core_0_2`)                |                                                    3,296 B |
| `next_config_copy`                 |                                                      480 B |
| `decode_head_preprocess`           |                                                    1,344 B |
| `decode_stream_attention_state_op` | 2,864 B body + 432 B `fast_exp` + 224 B shared `next_smul` |
| `decode_stream_attention_write`    |                                                      400 B |
| `q4_0_tile`                        |                                                    4,288 B |

The preprocess wave's KV append now writes its chunk to both output slots on
all four computes and drains the same cache row 2 times (D=512) or 4 times
(D=256), consuming all eight output slots so the compute output ring and the
memtile output ring return to their starting slot after the wave. Before that
fix, a second submit of the same attention train timed out waiting on the
shifted output ring.


## Q4_0/Q6_K compute-tile overlay

Built 2026-12-19 on the attached NPU, mixed Q4_0/Q6_K template with the
attention geometry (`--groups 8 --computes 4 --max-col-tiles 32
--output-col-tiles 16 --wave-rows 1024 --format mixed`; cache hash
`e4d49925addfb2596221fee9`).

| property                          |         value |
| :-------------------------------- | ------------: |
| resident compute-tile `.text`     |      10,976 B |
| resident limit (`0x2c80`)         |      11,392 B |
| resident headroom                 |         416 B |
| Q4_0 slot image                   |       4,448 B |
| Q6_K slot image                   |       2,512 B |
| slot capacity (`0x1380`)          |       4,992 B |
| slot headroom (Q4_0 / Q6_K)       | 544 / 2,480 B |
| control stream (`program` buffer) |   3,750 words |

`SPIRAL_OVERLAY_REPS=25 python tests/next/host/run_overlay_test.py` alternated
Q4_0 (256x512, 704x512, 2816x512) and Q6_K (512x512) through one Runner for
100 submissions with 100 overlay transitions; all 100 passed with worst bf16
ULP <= 1. `run_mixed_smoke.py` (Q4_0 256x512 ULP 0, Q6_K 512x512 ULP 0),
`run_smoke.py`, and `run_attention_test.py` also pass with the overlay
templates. The attention layer fixture also passes when compiled against the
mixed overlay xclbin.

A separate K=2816 Q6_K fixture (`token_embd` head shape) currently differs
from the strict smoke ULP gate by 23 bf16 ULP at one near-zero element
(abs 0.0007); it is independent of the overlay (the non-overlay Q6_K template
shows the same value) and was not adopted as an overlay acceptance case.

## Attention planner/backend integration and vector norm gains

Measured 2026-12-19 on the attached NPU. Gemma 4's per-head Q/K RMS norm
weights are per-dimension vectors, so the head preprocess kernel now takes a
`q_gain[D] | k_gain[D]` payload and applies the vector gains in f32 before the
NEOX half rotation; the scalar-gain path is retained only for the standalone
probes. The attention template gains one input packet for those vectors. The
Q/K/V projection, preprocess, cache append, streaming attention, and O
projection are fused into one four-wave train per layer (wave 0 matmul,
wave 1 preprocess, wave 2 attention, wave 3 matmul).

Build (`run_attention_test.py` geometry, Q4_0 template, cache hash
`384932082ec15c1896d0fa1b`):

| property                           |                                                       value |
| :--------------------------------- | ----------------------------------------------------------: |
| compute-tile `.text`               |                                        15,584 B of 16,384 B |
| free program memory                |                                                       800 B |
| `decode_head_preprocess_gain`      |                                                     1,552 B |
| preprocess stack frame             |                                                       576 B |
| max tile stack frame (`q4_0_tile`) |                                                     4,544 B |
| attention fixture errors           |     SWA 0.0118383 / dense 0.00790373 (unchanged tolerances) |

The mixed overlay template keeps the resident `.text` at 11,232 B against the
11,392 B resident limit (`0x2c80`), leaving 160 B resident headroom; the Q4_0
and Q6_K slot images are unchanged (4,448 B / 2,512 B, slot capacity 4,992 B).
`run_smoke.py`, `run_attention_test.py`, `run_mixed_smoke.py`, and
`SPIRAL_OVERLAY_REPS=5 python tests/next/host/run_overlay_test.py` pass.

End-to-end Gemma 4 E2B Q4_0 check with the mixed template (cache hash
`7b7c03c9d1db70ccf97f738e`) and
`llama-completion -m gemma-4-E2B_q4_0-it.gguf --device Spiral0 -ngl 999
-no-cnv --ignore-eos --temp 0 -n 64 -p "The capital of France is"`:

| device                | prompt eval, 6 tokens | eval, 63 runs | generated text |
| :-------------------- | --------------------: | ------------: | :------------- |
| NPU (`Spiral0`)       |             131.97 ms |    2864.78 ms | equal          |
| CPU (`--device none`) |              26.47 ms |    1385.40 ms | baseline       |

The 64-token greedy output is byte-identical between NPU and CPU. These are
measured wall-clock values; no clock conversion is implied.

The matcher fuses all 35 attention layers and skips their norm/RoPE/cache/flash
nodes on the CPU fallback. `SPIRAL_NEXT_NO_ATTN=1` restores the matmul-only
planner path for A/B comparison.

## Attention train wave breakdown

Measured 2026-12-19 with the mixed template (`7b7c03c9d1db70ccf97f738e`) via
`SPIRAL_NEXT_PROFILE_WAVES=1 SPIRAL_NEXT_PROFILE=1` on Gemma 4 E2B Q4_0
(`-n 1 -p "Hi"`). Each attention wave is replayed as its own XRT run on the
same IO/config/weights buffers, so the per-wave values include roughly 40 us of
extra launch/prelude/upload work per wave; the fused entry totals are about
430 us (SWA) and 640 us (D512) per row. Median values across 28 SWA and 7 dense
layers:

| layer class | QKV wave | preprocess wave | attention wave | O wave |
| :---------- | -------: | --------------: | -------------: | -----: |
| SWA D=256   |   240 us |          132 us |         108 us | 118 us |
| dense D=512 |   398 us |          132 us |         107 us | 152 us |

The QKV wave dominates, and shared-KV layers pay the same attention wave cost
as owning layers. The preprocess and attention waves are roughly size
independent at small key counts; a larger cache grows only the attention wave.

## Dense Q split across two groups

Measured 2026-12-19 on the attached NPU with the same mixed template
(`7b7c03c9d1db70ccf97f738e`). For D=512 layers whose Q/K/V and O weights
share a format, Q now splits into two adjacent active-16 group spans on groups
0 and 1; group 2 carries K/V plus the duplicate-Q-tail overlap trick. Groups
2..7 still run the O wave, so group 2 carries both K/V and O weight streams
across waves (its wave-0 final flag is clear and wave 3 consumes the combined
stream tail). Shared dense layers use groups 0 and 1 for Q and skip K/V.

Fused attention entry medians, 28 SWA and 7 dense layers (`SPIRAL_NEXT_PROFILE=1`,
call 9 decode):

| layer                       | before |  after |
| :-------------------------- | -----: | -----: |
| SWA D=256 attention train   | 426 us | 426 us |
| dense D=512 attention train | 640 us | 465 us |

Split-wave replay of the shared dense layers puts their QKV wave at ~249 us
(was ~398 us); owning dense layers are not split-wave replayed because one
group carries two matmul waves.

End-to-end E2B Q4_0, `-n 64 -p "The capital of France is"`, 64-token greedy
output byte-identical to CPU:

| device            |      prompt eval, 6 tok |            eval, 63 runs |
| :---------------- | ----------------------: | -----------------------: |
| NPU before        | 131.97 ms (45.47 tok/s) | 2864.78 ms (21.99 tok/s) |
| NPU split dense Q | 121.20 ms (49.50 tok/s) | 2743.37 ms (22.96 tok/s) |
| CPU               |  26.47 ms (226.7 tok/s) | 1385.40 ms (45.47 tok/s) |

## QKV slab-strided preprocess fill

Measured 2026-12-19 on the attached NPU. Each QKV matmul group is active-8 and
writes one 4096 B slab (8 output slots x 128 words) of which the first 64
words per slot carry Q/K/V data. The preprocess input fill uses a rank-3 TAP
(`sizes [6, 8, 64]`, `strides [1024, 128, 1]` words) to gather six slabs into
the dense preprocess stream: D=256 uses 2 Q slabs, 1 KV slab, 2 padding slabs
and 1 RoPE slab; D=512 uses 4 Q slabs, 1 KV slab and 1 RoPE slab. RoPE is
host-filled strided into the RoPE slab, and only that slab is uploaded from
the host in the planner path.

Build (`run_attention_test.py` geometry, cache hash
`cad21e7f0d25676d9b85e805`; mixed overlay template cache hash
`05750e27e83fe0908cf904e0`):

| property                           |                            value |
| :--------------------------------- | -------------------------------: |
| attention compute-tile `.text`     |             15,584 B of 16,384 B |
| attention free program memory      |                            800 B |
| `decode_head_preprocess_gain`      |                          1,552 B |
| preprocess stack frame             |                            576 B |
| max tile stack frame (`q4_0_tile`) |                          4,544 B |
| mixed resident `.text`             |             11,232 B of 11,392 B |
| mixed resident headroom            |                            160 B |
| attention fixture errors           | SWA 0.0118383 / dense 0.00790373 |

`run_smoke.py`, `run_attention_test.py`, `run_mixed_smoke.py`, and
`SPIRAL_OVERLAY_REPS=5 python tests/next/host/run_overlay_test.py` pass.

Shared SWA wave replay medians (`SPIRAL_NEXT_PROFILE_WAVES=1
SPIRAL_NEXT_PROFILE=1`, 32 shared-layer entries across two calls):

| wave       | this build | previous |
| :--------- | ---------: | -------: |
| QKV        |   170.4 us |   240 us |
| preprocess |   131.4 us |   132 us |
| attention  |   107.4 us |   108 us |
| O          |   118.8 us |   118 us |

Fused attention entry medians (`SPIRAL_NEXT_PROFILE=1`, call 9 decode):

| layer                       | this build | previous |
| :-------------------------- | ---------: | -------: |
| SWA D=256 attention train   |   352.1 us |   426 us |
| dense D=512 attention train |   392.0 us |   465 us |

The preprocess kernel stays the shared 10-row implementation; per-head
specialization left the preprocess wave unchanged at ~131-134 us while adding
code (`docs/rejected.md`).

End-to-end E2B Q4_0, `-n 64 -p "The capital of France is"`, three runs, all
64-token greedy outputs byte-identical to CPU:

| metric (ms)       |   run 1 |   run 2 |   run 3 |  median |
| :---------------- | ------: | ------: | ------: | ------: |
| prompt eval (6)   |  113.41 |  106.60 |  116.89 |  113.41 |
| eval (63 runs)    | 2580.94 | 2582.86 | 2613.31 | 2582.86 |

All times are milliseconds; median prompt eval is 52.90 tok/s and median eval
is 24.39 tok/s.

Compared with the previous mixed-template run (121.20 ms prompt eval,
2743.37 ms eval), the 64-token eval improves from 22.96 to 24.39 tok/s.

## FFN wave profiling

Measured 2026-12-19 on the attached NPU with the mixed template (cache hash
`05750e27e83fe0908cf904e0`). `SPIRAL_NEXT_PROFILE_WAVES=1
SPIRAL_NEXT_PROFILE=1` on E2B Q4_0 now profiles multi-wave all-matmul trains as
well as attention trains. A chained FFN train shares each group's weight stream
across its two waves, so the replays prepare the two waves separately from the
same canonical `WeightSource` tiles, patch each standalone wave's final/tail
config words, and warm up once before taking the median of three replays. The
numbers below are from single-row decode calls; the warm-up discard matters
because the host repack between waves otherwise leaves the NPU idle.

E2B FFN layers use input width 1536 with two GEGLU intermediate widths:

| width | layers |   wave 0 |   wave 1 | wave sum | fused wait |
| ----: | -----: | -------: | -------: | -------: | ---------: |
|  6144 |     15 | 313.5 us | 191.2 us | 511.9 us |   392.7 us |
| 12288 |     20 | 503.1 us | 347.8 us | 851.5 us |   669.3 us |

Wave 0 (gate+up+GEGLU) is ~61% of the 6144-width standalone wave time and
~59% of the 12288-width time; wave 1 is the down projection. The standalone
replays add per-wave launch/prelude/epilogue overhead (~60-90 us each)
relative to the fused train. The 35 fused FFN train
waits sum to `15 * 392.7 + 20 * 669.3 = 19.28 ms` per decode token, matching
the ~19.8 ms FFN share seen in whole-token profiling. This is the largest
remaining component of E2B decode (~41 ms/token).

## Compute-tile program-memory trim

Measured 2026-12-20 on the attached NPU. The mixed overlay template uses cache
hash `53c6918d2d2960b7b6d81c66`; the attention template uses `1e721853b9828898493b4ccb`. Changes: compact
sequential `next_config_copy`, vectorized 64-byte `next_copy_*` kernels, a
shared accumulator clear and activation base/stride in `q4_0_tile`,
compile-time `NEXT_TILES_PER_SLOT` (no `__divsi3` in the Q4_0 image), and a
slot moved to fit the smaller image.

| property                           |       before |        after |
| :--------------------------------- | -----------: | -----------: |
| resident compute-tile `.text`      |      11232 B |      10864 B |
| resident limit (`slot` offset)     |      11392 B |      12288 B |
| resident headroom                  |        160 B |       1424 B |
| Q4_0 slot capacity                 |       4992 B |       4096 B |
| Q4_0 slot image                    |       4448 B |       3712 B |
| Q6_K slot image                    |       2512 B |       2512 B |
| slot headroom (Q4_0 / Q6_K)        | 544 / 2480 B | 384 / 1584 B |
| control stream (`program` buffer)  |       3750 w |       3078 w |
| `next_config_copy`                 |        480 B |        304 B |
| `next_copy_ring_to_scratch`        |        208 B |        112 B |
| `next_copy_scratch_to_ring`        |        208 B |        112 B |
| `q4_0_tile` overlay symbol         |       4288 B |       3712 B |
| max Q4_0 tile stack frame          |       4544 B |       4032 B |

The Q4_0 image is 3712 B when `output_col_tiles / 4` is a power of two and
4000 B for non-power-of-two values (still inside the 4096 B slot). The Q4_0
tile cycles and `weights/cycle` are in
[`../../tests/bench/MEASUREMENTS.md`](../../tests/bench/MEASUREMENTS.md) §
Next-design Q4_0 tile. Attention layer wait medians (25 steady submits after
four warmups on the existing `attention_runner_test` fixtures, wall-clock
`wait_us`):

| layer                         | before (us) | after (us) |
| :---------------------------- | ----------: | ---------: |
| SWA D=256, 512 keys           |       186.4 |      170.7 |
| dense D=512, 2048 keys        |       523.9 |      506.5 |

`run_attention_test.py` (SWA `0.0118383` / dense `0.00790373`),
`run_mixed_smoke.py` (Q4_0 and Q6_K ULP 0), `run_smoke.py`,
`run_q6_smoke.py`, `run_softcap_smoke.py`, and
`SPIRAL_OVERLAY_REPS=5 python tests/next/host/run_overlay_test.py` pass. The
row smoke passes its single-row and multi-row Q4_0 cases; its FFN case times
out on both this build and the untouched baseline.

## Attention active-4 QKV for D=256

Measured 2026-12-19 on the attached NPU. SWA D=256 QKV now uses four Q groups
at active-4 column tiles plus one KV group (5/8 active groups, previously 2/8
shared-KV and 3/8 owning-KV). The owning KV group emits exactly the 32 K/V
column tiles once instead of duplicating them across active-8 slots. The
preprocess input fill keeps a rank-3 TAP and patches its inner wrap from 64 to
32 words at runtime; D=256 therefore uses twelve half-width slabs (rope at
slab 10) while D=512 keeps six slabs at 64 words per slot.

Build: mixed overlay template cache hash `e49e869736c47fa61f0a29bb`, attention
template cache hash `49cb10ce3905a0a5bf710f89`; kernel sources and `.text`
sizes are unchanged from the Stage 2 build. `run_attention_test.py` (SWA
0.0118383 / dense 0.00790373), `run_smoke.py`, `run_mixed_smoke.py`, and
`run_planner.py` pass.

Fused attention entry wait medians (`SPIRAL_NEXT_PROFILE=1`, decode calls 10
and 11):

| layer                       |   before |    after |
| :-------------------------- | -------: | -------: |
| SWA D=256 attention train   | 316.1 us | 279.1 us |
| dense D=512 attention train | 356.1 us | 357.0 us |

The SWA drop is ~37 us/layer, or ~1.0 ms/token across 28 SWA layers.

End-to-end E2B Q4_0, `-n 64 -p "The capital of France is"`, three runs, all
64-token greedy outputs byte-identical to CPU:

| metric                     |   run 1 |   run 2 |   run 3 |  median |
| :------------------------- | ------: | ------: | ------: | ------: |
| prompt eval, 6 tokens (ms) |  104.47 |  102.23 |  102.05 |  102.23 |
| eval, 63 runs (ms)         | 2554.55 | 2500.14 | 2525.56 | 2525.56 |

Median prompt eval is 58.69 tok/s and median eval is 24.94 tok/s, up from
112.89 ms prompt eval and 24.28 tok/s in the previous recorded run.

## Preprocess inactive-group transfer trim

Measured 2026-12-19 on the attached NPU. The preprocess control chunk now
emits transfers only for groups that participate in preprocessing: `g0` gets
the full owning-KV path, `g4` the shared-KV path without cache drains, and the
other six groups receive only config plus the pad slot consumed by wave-kind
3. This cuts the preprocess block from 64 descriptors to 24 per wave.

Build: mixed template cache hash `63342c1d284ce35c8cfe4305`; attention
template cache hash `61e71524a1cc59e8c9331c7e`. `.text` is unchanged.
`run_attention_test.py` (SWA 0.0118383 / dense 0.00790373), `run_smoke.py`,
`run_mixed_smoke.py`, `run_planner.py`, and
`SPIRAL_OVERLAY_REPS=5 python tests/next/host/run_overlay_test.py` pass.

Fused attention entry wait medians (`SPIRAL_NEXT_PROFILE=1`, decode calls 10
and 11):

| layer                       |   before |    after |
| :-------------------------- | -------: | -------: |
| SWA D=256 attention train   | 279.0 us | 246.7 us |
| dense D=512 attention train | 357.6 us | 328.8 us |

That is ~32 us/layer on SWA and ~29 us/layer on dense, or **~1.1 ms/token**
across 35 layers.

End-to-end E2B Q4_0, `-n 64 -p "The capital of France is"`, three runs, all
64-token greedy outputs byte-identical to CPU:

| metric                     |   run 1 |   run 2 |   run 3 |  median |
| :------------------------- | ------: | ------: | ------: | ------: |
| prompt eval, 6 tokens (ms) |  108.99 |  108.50 |  106.67 |  108.50 |
| eval, 63 runs (ms)         | 2566.68 | 2508.21 | 2489.01 | 2508.21 |

Median eval is 39.81 ms/token, 25.12 tok/s.

## Asymmetric two-band O/down column split

Measured 2026-12-20 on the attached NPU. Attention O and FFN down output
column tiles now split across all eight groups with band 0 taking two 16-column
tiles and band 1 taking one (per compute), using optional band-1 config
overrides in words 48..50 (source words 112..114). Planner sources are packed
per ring slot by `Runner::prepare`, and `emit_matmul` selects band-1 tail words
and store column counts. `SPIRAL_NEXT_NO_BAND_ASYM=1` restores the uniform
schedule.

This also fixes a Q4_0 chained-input regression from the program-memory trim:
the compile-time `NEXT_TILES_PER_SLOT` ignored the planner's per-wave
`output_col_tiles`, corrupting E2B decode. The kernel now computes
`output_col_tiles >> 2` and derives slot/remainder with a subtract loop (no
`__divsi3`) while retaining runtime geometry.

Build: mixed template cache hash `3703e62ac34987c594c7ae94`; attention template
cache hash `16dc0afbc27f438f2ca939af`. Same-boot profile medians
(`SPIRAL_NEXT_PROFILE=1`, decode calls 4 and 5):

| layer                       |  uniform | asymmetric |
| :-------------------------- | -------: | ---------: |
| SWA D=256 attention train   | 227.3 us |   225.5 us |
| dense D=512 attention train | 296.6 us |   294.4 us |
| 35 FFN train waits, sum     | 17.89 ms |   17.75 ms |

The per-group weight stream shrinks ~22-25%, but the measured wave reduction
is only ~0.2 ms/token overall; O/down are limited by total weight bandwidth,
compute, and fixed wave work rather than per-group stream length. End-to-end
E2B `-n 64` three runs (all outputs byte-identical to CPU): median prompt eval
96.28 ms (62.32 tok/s), median eval 2338.33 ms (37.12 ms/token, 26.94 tok/s);
the uniform control run measured 2338.42 ms.

Passed: `run_attention_test.py`, `run_mixed_smoke.py`, `run_smoke.py`,
`run_planner.py`, `run_ffn_smoke.py`,
`SPIRAL_OVERLAY_REPS=5 python run_overlay_test.py`. The FFN-chain smoke timeout
was an overlay synchronization bug: FFN wave 0 left groups outside the active
GEGLU set without config/activation input, so the first-format overlay gate
never loaded on them. The planner now feeds zero-active configs and the
activation span to all groups on wave 0.

## Host activation packing and upload overhead

Measured 2026-12-20 on the attached NPU with mixed template cache hash
`3703e62ac34987c594c7ae94`. Values are averages of `SPIRAL_NEXT_PROFILE=1`
decode calls 4 and 5, excluding NPU wait:

| component                 |  before |   after |
| :------------------------ | ------: | ------: |
| build_command             | 0.15 ms | 0.14 ms |
| upload inputs/config/inst | 0.65 ms | 0.39 ms |
| kernel start              | 0.37 ms | 0.34 ms |
| output sync               | 0.18 ms | 0.18 ms |
| host pack/unpack          | 1.30 ms | 0.59 ms |
| total non-wait            | 2.64 ms | 1.63 ms |

The before column is the asymmetric-band build; the after column adds host
path changes:

- Skip packing and host upload for waves marked `Train::wave_chained_input`
  (device-produced intermediates are overwritten before use).
- Pack BF16 activations directly into the train IO span, without the
  intermediate activation or per-wave packed buffers.
- Copy only the live 128-word prefix of each 512-word config object; the worker
  reads words 0..114.
- Precompute entry output ids, unpack deferred outputs directly into their
  deferred bit buffers, and reuse the primary-output scratch buffer.

Weight repack remains a one-time `Runner::prepare` cost on the first plan miss
(~3.87 s for all E2B weights in this run); steady decode calls are plan hits
and do not repack weights.

End-to-end E2B Q4_0 `-n 64 -p "The capital of France is"`, three runs, all
outputs byte-identical to CPU: median prompt eval 98.84 ms (60.70 tok/s),
median eval 2297.27 ms (36.46 ms/token, 27.42 tok/s), versus the earlier
2338.33 ms median. Passed `run_planner.py`, `run_smoke.py`,
`run_mixed_smoke.py`, `run_ffn_smoke.py`, `run_attention_test.py`, and
`SPIRAL_OVERLAY_REPS=5 python run_overlay_test.py`.
