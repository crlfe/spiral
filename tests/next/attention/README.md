> Role: reference. Current as of 2026-12-17. History: `git log -- tests/next/attention/README.md`.

# Decode attention contract (Gemma 4 E2B)

Target: a compact single-query decode attention path for `src/next` that can
be fused behind the QKV projection and before the O projection. This file
freezes the model contract and the cache/ownership assumptions before device
code is written.

## Model parameters

From `gemma-4-E2B_q4_0-it.gguf` metadata:

| key                             |                                   value |
| :------------------------------ | --------------------------------------: |
| layers                          |                                      35 |
| embedding length                |                                    1536 |
| output heads                    |                                       8 |
| KV heads                        |                                       1 |
| SWA head dim (`key_length_swa`) |                                     256 |
| dense head dim (`key_length`)   |                                     512 |
| sliding window                  |                                     512 |
| RMS epsilon                     |                                    1e-6 |
| RoPE dim, SWA / dense           |                               256 / 512 |
| RoPE base, SWA / dense          |                             10000 / 1e6 |
| shared KV layers                |                      20 (layers 15..34) |
| attention scale                 | 1.0 (`f_attention_scale`, no pre-scale) |

The layer pattern is `[SWA, SWA, SWA, SWA, dense]` repeated seven times:
dense layers are 4, 9, 14, 19, 24, 29, 34.

## KV-cache sharing

Only layers 0..14 produce and store KV:

- layers 0..14 use their own cache (`kv_source(il) == il`);
- layers 15..34 have no K/V projection or cache write;
- a shared SWA layer reads cache layer 13;
- a shared dense layer reads cache layer 14.

So there are **15 physical KV caches** (12 SWA, 3 dense), not 35. The dense
caches depend on context length; the SWA caches only need a 512-key ring.

## Attention graph per layer

```text
attn_norm = RMSNorm(x) * attn_norm.weight
Q = Qcur projection
Q -> reshape [head_dim, 8]
Q -> RMSNorm * attn_q_norm.weight
Q -> RoPE(position, layer rope params)

if layer has KV:
    K = Kcur projection
    V = Vcur projection
    K/V -> reshape [head_dim, 1]
    K -> RMSNorm * attn_k_norm.weight
    V -> RMSNorm (no gain)
    K -> RoPE(position, layer rope params)
    K/V -> write cache at position

attn_out[head_dim, 8] = FLASH_ATTN_EXT(
    Q, cache_k, cache_v,
    scale = 1.0,
    causal, sliding_window = 512 for SWA / full for dense)

kqv_out = reshape(attn_out, [8 * head_dim])
O = kqv_out @ attn_output.weight     # Q4_0
```

The production cache type should be BF16 (`-ctk bf16 -ctv bf16`); the NPU
kernels operate on BF16 activations/cache values. Q/K/V after projection are
F32 in the generic graph; the attention path may round Q/K/V to BF16 when
staging them, matching the existing parity fixture.

`attn_q_norm.weight` and `attn_k_norm.weight` are constant across their
head_dim in this checkpoint: Q gain is ~0.95-1.04 and K gain is ~0.12 for SWA
or ~0.06 for dense. That keeps `scale = 1.0` logits in a small range; synthetic
fixtures must apply the K gain (or the fast vector-exp path overflows).

RoPE details still to confirm from the CPU dump:

- dense layers use `rope_freqs.weight` `[256]` F32 (proportional RoPE);
- SWA layers use the standard RoPE base 10000 with full rotary dimension;
- dense layers use base 1e6 with full rotary dimension plus rope factors.

## Cache memory contract

The AIE memory tiles are too small for the KV cache (~4 MiB total), so the
cache lives in host memory.

- Cache storage is a persistent host-memory XRT buffer (or a region of one),
  not a per-train IO slot that is reset every dispatch.
- It must remain device-accessible for the whole generation.
- On the decode path the CPU must not map, read, write, or call
  `XCL_BO_SYNC_BO_*` on the cache. Device kernels append K/V and attention
  kernels read K/V directly.
- Prefill may keep the existing CPU cache/attention path. The first decode
  step needs a one-time handoff into the persistent cache BO; after that the
  CPU never touches it.
- Proposed dense-cache layout is key-major `[layer][key][head_dim]` BF16 with
  64/512-byte alignment; SWA layers use a 512-key ring and pass wrap-aware
  start/count values.
- Query heads share one KV head. A head chain must not read the cache eight
  times; use the existing group/column MemTile broadcast so each K/V key
  partition feeds four compute rows, accepting at most the two-column-set
  duplication of the current eight-chain topology.

## Dispatch chain target

To actually remove NPU dispatches, the decode train must fuse:

```text
wave 0: Q/K/V projections -> raw Q/K/V scratch (host IO region, device-only)
wave 1: head-local QK/V norm + RoPE + cache append + attention -> scratch
wave 2: O projection (chained input)
```

That turns each layer from `QKV + O + FFN` (three dispatches) into
`QKV+attention+O + FFN` (two dispatches): 106 -> 71 dispatches/token.

QK-norm is intentionally moved out of the QKV projection epilogue. Each Q head
vector is `D = 256` or `512` BF16 values (0.5–1 KiB), so the attention wave can
load the full head from the raw Q/K/V scratch, sum squares, apply gain/RoPE and
cache append locally without any cross-core reduction.

## QKV group alignment (for raw scratch production)

The projection unit is 128 columns. Assign one complete Q head per group:

- `D=256`: Q uses 2 units/group; K/V contribute 4 units total distributed one
  unit to four groups, preserving the current balanced `[3,3,3,3,2,2,2,2]`
  group load while each Q head stays in one group.
- `D=512`: Q uses 4 units/group; K/V contribute 8 units, one to each group,
  preserving the current 5-unit-per-group load.

K/V heads are then split across two groups (`D=256`) or four groups (`D=512`);
the attention wave gathers each K/V head from those groups while Q remains
group-local.

## Reference fixtures

`gen_decode_fixture.py` generates a synthetic BF16 Q/K/V + cache fixture with
an FP32 softmax reference for both `D=256` SWA and `D=512` dense cases. It is
the first oracle for a standalone attention kernel; real model dumps from
`tests/poc/attention/chain4/fa_dump.py` remain the end-to-end input to the CPU
operator parity test.

```sh
source tools/env.sh
python tests/next/attention/gen_decode_fixture.py \
    --out /tmp/opencode/attn_swa512 --head-dim 256 --keys 512 --window 512
python tests/next/attention/gen_decode_fixture.py \
    --out /tmp/opencode/attn_dense2048 --head-dim 512 --keys 2048 --window 0
```

## Host-cache probes

`cache_probe.py` exercises a persistent host-memory `InOut` BO through IRON
ObjectFifos: the device reads, increments with an external kernel, and drains
back into the same buffer. With 32 chunks of 16 KiB (512 KiB total), 8
successive dispatches left every word carrying the expected value without any
CPU access between calls. The measured `npu` median was ~653 us for that
sequential fill/drain sequence.

`cache_bandwidth_probe.py` streams the same 512 KiB persistent cache through a
single compute tile in 32 x 16 KiB chunks, with an external checksum kernel and
a depth-2 ObjectFifo. Every chunk checksum matched; `npu` median was ~118 us
(4.15 GiB/s, end-to-end dispatch minus empty-dispatch floor). Depth 4/8 were
slightly slower (~129 us). This is a single-tile read-path measurement; the
multi-tile attention layer will need broadcast/streaming measurements.

`cache_multitile_probe.py` splits the 512 KiB cache across 8 compute tiles
(one per column, 64 KiB each). All checksums matched; `npu` median was
~`24.8 us` (~`19.7 GiB/s` aggregate).

`cache_broadcast_probe.py` exercises the full 8-column x 4-row topology:
four 128 KiB key partitions are each streamed once per column half and
broadcast to the four compute rows, producing 1 MiB of host cache traffic
(2x the 512 KiB SWA cache). All tile checksums matched; `npu` median was
~`58.8 us` (~`16.6 GiB/s`). The duplication matters for dense layers: a
4 MiB dense K/V cache becomes ~8 MiB of host traffic per attention pass,
roughly 0.5 ms at this rate before compute overlap.

`eight_chain_probe.py` packs a generated fixture into the existing chain4
eight-head prototype (existing PoC kernel, not the compact production addon):
SWA 512x256 matched with relative error `0.0060` at ~`139.7 us`; dense
2048x512 matched with relative error `0.0071` at ~`817.4 us`. The prototype
program-memory use remains the known ~11.6 KiB constraint.

`decode_attention_probe.py` is a compact standalone decode-attention kernel
with one compute tile looping over the eight query heads and streaming all key
tiles. It matches the fixtures (`0.0073` SWA rel, `0.0064` dense rel). It is a
size/correctness probe, not the production topology: serializing the heads
gives ~`3.4 ms` SWA and ~`19.6 ms` dense NPU medians.

`merge_probe.py` validates a single-row four-tile east-cascade merge with
synthetic partial `(m, l, acc)` states for both `D=256` and `D=512`; it
matches the CPU merge within `0.0024` relative error. Making `fast_exp`
out-of-line in each translation unit cut the attention tile from `3360 B` to
`3024 B` and `decode_merge_recv` from `2096 B` to `1552 B` (including the
shared-in-TU `784 B` `fast_exp`). Folding state zeroing into the first key
tile (`reset` flag) keeps the same total bytes as tile+zero (`3024 B`) but
removes the separate `decode_attention_zero` kernel and call.

`attention_ops.aie.cc` is the production-candidate shell: one external
`decode_attention_state_op(q, kv, state, mode, reset)` kernel contains tile
(mode 0), cascade send (mode 1), and cascade merge (mode 2) in one translation
unit, sharing a single copy of `fast_exp`. Measured `.text`: `3184 B` for the
dispatch body plus `784 B` for `fast_exp` = `3968 B`; the separate
`decode_attention_write` is `416 B`. Production kernel addition is therefore
`4384 B`, leaving `1568 B` of the current `5952 B` `.text` reserve before
worker/control changes. The standalone probe program is `8800 B` with a
`640 B` max stack frame.

`cascade_attention_probe.py` wires the unified state op and write kernel
into the full 32-tile eight-chain topology (8 heads x 4 key partitions, K/V
partition broadcast per column, east cascade merge per head). Both fixtures
match the FP32 reference:

| fixture    |  rel error | `npu` median |
| :--------- | ---------: | -----------: |
| SWA 512    | `0.006032` |   `148.6 us` |
| dense 2048 | `0.006112` |   `628.2 us` |

The 32 compute cores top out at `8784 B` per-core program `.text` and `640 B`
stack in the probe. The cascade probe uses depth 1 for the 512-dim K/V stream
because a single BF16 K/V tile is `32768 B`; depth 2 is used for 256-dim SWA.

`cache_recurrence_probe.py` exercises device appends into a persistent
host-cache BO followed by attention over that cache across token dispatches.
The cache uses a tile-aligned `[slot][K row, V row]` BF16 layout, so each
16-key tile is a contiguous object for attention while the append offset is a
simple `slot = token % max_keys` drain from a `DispatchTime` scalar. An append
program (`decode_cache_append_one`, currently a row copy where norm/RoPE will
live) and the compact attention program share the same device-resident cache
BO; the CPU never touches it between dispatches. Starting from the 512-key SWA
fixture and rewinding token 511's own row, the probe matches the fixture
oracle (`rel=0.007269`) and four subsequent ring-wrap tokens (`512..515`,
worst `rel=0.007269`). A final CPU readback verifies every cache row matches
by exact BF16 equality. Add-on `.text` for the cache attention variant is
`3984 B` plus `416 B` write and `192 B` append.

`head_preprocess_probe.py` validates the Q/K/V head transform against the
real model gains and RoPE parameters: Q (8 heads) and shared K use RMSNorm
with their layer gains (`attn_q_norm`/`attn_k_norm`, uniform per-tensor values
in this checkpoint) and RoPE; V uses RMSNorm without gain. SWA (`D=256`,
base 10000) and dense (`D=512`, base 1e6, `rope_freqs` equal to `1` for the
first 64 frequencies and `1e30` for the rest so only 128 dims rotate) both
match the f32 reference within `rel <= 0.0114`.

To keep the kernel compact, Q/K raw projection columns must use the
pair-split layout `[even dims | odd dims]`; attention dot products are
unchanged when Q and cached K share this permutation, while RoPE becomes
lane-wise (`even*cos - odd*sin`, `even*sin + odd*cos`) with no shuffles. The
per-token cos/sin table is supplied as bf16 (same half-split convention), and
the kernel takes `head_dim`, `inv_dim`, Q gain, and K gain from a config
buffer so one compiled kernel covers both SWA and dense layers. Setting the
accumulator conversion rounding mode to round-to-even inside the kernel cut
the transform error to `rel <= 0.0061`; the dynamic kernel `.text` is
`1312 B`; combined with cache attention (`3984 B`) and write (`416 B`) that is
`5712 B`, leaving `240 B` of the `5952 B` reserve before production
worker/control changes.

`preprocess_recurrence_probe.py` wires the real head transform into the
persistent-cache recurrence path: `decode_head_preprocess` writes the pair-
split Q scratch and appends the normed/RoPE'd K and normed V row directly into
the cache BO, then attention consumes that device-resident Q scratch and cache
without a CPU round-trip. Starting from a host-prefilled reference cache for
slots `0..511` (with each key pre-rotated at its own position), token 511 and
four ring-wrap tokens `512..515` match the f32 reference (`worst rel=0.015928`);
the cache BO stays device-resident throughout. Final cache readback differs
from the host reference by at most `rel=0.003676`, reflecting bf16 table/AU
rounding while confirming device appends persisted.

`dense_recurrence_probe.py` extends the recurrence coverage to the dense
`D=512` linear cache: 2048 historical keys are pre-rotated at their own
positions into a 2064-slot cache BO, then 16 new tokens append one row each
into the next physical tile. At token 2063 attention reads all `2064 / 16 =
129` cache tiles, matching the f32 reference (`rel=0.009250`); final cache
readback has `rel=0.003333`. The single-tile attention cache FIFO uses depth
1 for `D=512` because one 16-key KV tile is `32768 B`.

`tail_attention_probe.py` covers unaligned valid-key counts: `D=256` with
257 keys (1 valid key in the final tile) and `D=512` with 2057 keys (9 valid
keys in the final tile), with invalid cache rows filled by large non-zero
values. Masking the tail scores before softmax matches the reference over only
the valid prefix: `rel=0.004197` SWA and `rel=0.004133` dense. The valid count
is read by the attention op through a config pointer, adding `32-48 B`:
attention state op is now `4016 B` (`D=256`) / `4032 B` (`D=512`); with
preprocess `1312 B` and write `416 B`, the one-dimension add-on is `5760 B`,
leaving `192 B` of the `5952 B` reserve. A production kernel still needs
runtime `head_dim` selection so SWA and dense share one compiled copy.

`stream_attention_probe.py` validates the row-streaming Option B kernel.
Each cache object is row-interleaved `[K D | V D]`, one key per object at
`D=512` (2 KiB) or two keys per object at `D=256` (also 2 KiB), matching the
existing 2 KiB broadcast slot. One streamed `fill` feeds all rows through a
depth-2 ObjectFifo; the compute kernel performs per-key online softmax with
conditional accumulator rescale and accepts runtime `head_dim`, scale, and
rows-per-object config. Both fixtures match the existing tile kernel exactly:
`rel=0.007269` SWA (1 and 2 rows/object) and `rel=0.006430` dense. Single-tile
serials are `~3.8 ms` SWA and `~19.8 ms` dense; this is a correctness/size
probe, not the 32-tile production topology.

The streaming op is one compiled kernel for both dims: `.text` is `3664 B`
(`2880 B` body + `784 B` `fast_exp`), `368 B` smaller than the 16-key tile
op because it removes the score array and valid-tail mask. With write (`416 B`)
and dynamic head preprocess (`1312 B`) the add-on is `5392 B`, leaving
`560 B` of the `5952 B` reserve. Attention state `(16 + D)` f32 fits inside the
existing `4096 B` `accum` buffer during attention waves.

## Open items before integration

- Confirm dense `rope_freqs.weight` application against a real CPU dump.
- Confirm the cache buffer can be device-written and re-read across repeated
  submissions without CPU `sync` or cache flush.
- Confirm BF16 K/V cache policy and attention tolerance against
  `FLASH_ATTN_EXT`.
- Wire the row-streaming attention kernel and its cache/Q/preprocess command
  chunks into the production template and planner/backend, including
  pair-split Q/K projection packing and per-token cache offsets/counts.
