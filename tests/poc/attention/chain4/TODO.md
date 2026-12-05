> Role: tasks. Current as of 2026-12-05.
> History: `git log -- tests/poc/attention/chain4`.

# Four-tile chain tasks

`chain4` is the cascade length. The directory has two entry points: one head
on four tiles, and eight heads on all 32 tiles. Both share the device kernels.
The prototype is correct and measured; the work below turns it into the
production topology and settles the CPU gate.

## Status

Working today:

- one head split into four key partitions, and eight heads on all 32 tiles;
- one compute tile per group per head, columns 0-3 and 4-7;
- one Q broadcast stream per head;
- per-column K/V partition streams, broadcast down four rows;
- east cascade carrying header `(m,l)` and the f32 output accumulator;
- vectorized f32 merge and bf16 output store;
- only the chain ends write the head outputs;
- chain-level cycles from one event pair per worker, plus a nested pair around
  the cascade merge;
- verified at 64, 512 and 2048 keys against the f32 reference, seeds 1-3 at
  64 and 512 for one chain, seeds 1-5 at 512 for eight chains.

Measured chain cycles, one head, four tiles:

| keys | chain cycles | cycles/key | end-tile merge |
| ---: | -----------: | ---------: | -------------: |
|   64 |      173,969 |      2,718 |         72,196 |
|  512 |      900,859 |      1,759 |         72,783 |
| 2048 |    3,360,468 |      1,641 |         65,159 |

Chain cycles vary by about 1% between runs; compare within a boot. The merge
is now ~21k cycles per hop and ~8% of a 512-key chain. Local
attention is linear at ~103k cycles per 16-key tile. Peak `.text` is 10,576 B
of 16 KiB (64.6%) on the chain-end core; max stack frame 1,344 B.

The 2048 run fails the `max(1e-3, 1e-2 * scale)` probe policy at ratio 1.109,
the same boundary as the GQA probe (1.114).

The eight-chain layer is now measured in
[`attention_eight_chains.py`](attention_eight_chains.py): 908,801 cycles at
512 keys, within 1% of
this one-chain result, with all 32 tiles active.

Not modeled yet:

- Q through the per-group split weight stream (the eight chains still use one
  broadcast Q FIFO per head);
- per-slot KV caches;
- sliding-window partitions;
- KV append, Q/K norm and RoPE;
- output projection consumption;
- production integration.

## 1. Measurement

- [x] Add chain-level trace markers around the whole worker: one event pair
      per body, nested pair around the merge.
- [x] Keep the common tile events disabled in the chain build so the trace has
      one body interval per worker.
- [x] Report total chain cycles, local body cycles and merge cycles
      separately.
- [x] Measure 64, 512 and 2048 keys. Compare the 512-key result with the GQA
      8-tile probe (~3.03M cycles/layer) and the CPU island (627 us/layer by
      the direct method).
- [x] Reject the trace-cycle clock calibration. The two-iteration loop
      measured 2.11 GHz, above the device's reported 1.8 GHz max NPU clock;
      the trace timer is not a clean core-clock reference. See
      `docs/rejected.md` and the time rule in `AGENTS.md`.
- [x] Measure the device wall time with `run_iters` (5 warm-up, 20 timed).
      `bench.npu` is the host-clock submit-to-completion time less the empty
      dispatch, not a clock conversion: 100/451/1,668 us for one chain at
      64/512/2048 keys and 111/451/1,627 us for eight chains. The ~4-6 ms
      e2e floor is host staging.
- [x] Add in-sequence rounds (`--rounds`, `--reclaim-bds`) as a cross-check.
      The min per-round slope is 454 us at 512 and 1,619 us at 2048, matching
      `run_iters` within 1%. The late median is the power-limited state.
- [x] Repeat the `run_iters` measurement in a sustained 180 s soak with Tctl
      and fan RPM recorded. `soak.py` holds 452 us/round at 512 (Tctl 67.2 C,
      fans 2607) and 1,670 us at 2048 (Tctl 47.6 C, fans 0). Performance holds
      within 3% of the warm 5+20 runs; the 512 host batch rate is the hotter
      case.
- [ ] Soak the CPU attention island with the same 4-slot shape so the gate
      ratio has a matched thermal baseline.
- [ ] Count bytes explicitly: header 64 B + `4 * 512 * 4` B accumulator per
      hop, plus the final 4 KiB bf16 output. Confirm the hop time against the
      cascade rate instead of inferring it.
- [x] Record the measurement in this README, not `docs/measurements.md`,
      until the full 8-chain topology is measured.

## 2. Full static topology

- [ ] Replace the one broadcast Q FIFO with the mmul-like per-group weight
      split: each of the four compute rows in a group receives a different Q.
      This is the one remaining transport difference from mmul.
- [x] Put four compute tiles in each group; use the group input broadcast for
      the K/V key partition. See `attention_eight_chains.py`.
- [x] Replicate the chain across all four compute rows, then add the second
      chain per row in columns 4-7: eight chains, 32 active tiles, measured.
- [x] Route K/V partition `i` to the tile at chain position `i` across every
      head. Q is still a per-head broadcast stream.
- [ ] Keep the static FIFO/NoC declaration identical for mmul and attention.
      The Q stream is still a FIFO, so this is not yet true.
- [x] Ensure only columns 3 and 7 send output to their DMA channels; no
      intermediate cascade state reaches main memory.
- [ ] Verify the cascade order and the chain-end output mapping with a
      synthetic "sum of key partitions" test before attention.

## 3. Correctness and numeric policy

- [x] Resolve the 2048-key numeric boundary for the chain. Splitting the
      softmax weight into bf16 hi/lo limbs before the V accumulation took the
      eight-chain dense 2048 ratio from 1.114 to 0.799, at about a 2% warm
      cost. Skipping the rescale when the running max does not change avoids
      needless bf16 round trips. The chain builds enable this through
      `ATTN_PRECISE_ACCUM`; the single-tile GQA and single-head probes leave
      the flag off and remain above the policy on dense 2048.
- [ ] Add a per-slot mode: four rows with four independent K/V caches, matching
      the 4-slot llama.cpp shape. The current prototype shares one K/V.
- [x] Add the sliding-window clip: `--window N` keeps the last N keys and
      repartitions them four ways. At `--keys 2048 --window 512` the layer
      runs 512 effective keys and takes 456 us, matching the dense 512 layer;
      the eight-head sample now passes at ratio 0.559.
- [ ] Measure the E2B mix on the device: 28 SWA layers at `--window 512` and
      7 full layers dense 2048. The SWA head width is still 512 in the probe,
      so the mix remains indicative until a 256-dim variant exists.
- [ ] Extend the reference to the full layer (8 heads, GQA, per-slot KV,
      window) and not just one head.
- [x] Test seeds 1-5 at 512 keys and seed 2 at 2048. The chain minimum is 64
      keys while each partition stays a multiple of 16; a 16-key case still
      needs a different partition rule.
- [ ] Add a chain-merge invariant test: merging local partials must be
      independent of partition order within the numerical policy.

## 4. Performance

- [x] Measure the east merge fraction. With a vectorized merge it is ~21k
      cycles per hop, ~8% of a 512-key chain and ~2% at 2048.
- [x] Check L1 for the full group: all 32 tiles fit with 11,200 B peak
      `.text` (68.4%) and 1,344 B stack; one chain is 10,816 B.
- [x] Measure all 32 tiles active with K/V broadcast. Eight chains cost
      within 1.2% of one chain at 512 keys (931,112 vs 919,914 cycles), so the
      merge and the vertical broadcast do not serialize the array.
- [x] Measure a dense 2048-key CPU layer directly. Four slots, `-fa off`, one
      fallback thread, the seven full layers: 1735-1795 us, mean 1754 us. The
      same method gives 627 us at 512 keys.
- [x] Decide the gate (provisional). In the 180 s soak the eight-chain device
      time is 472 us at 512 keys against the CPU's 627 us (~1.33x faster) and
      1,779 us at 2048 against 1,754 us (~1.4% slower); the E2B mix is ~734 us
      against 852 us (~1.16x, indicative because the SWA head width differs).
      The 512 and mix cases pass; dense 2048 does not clear the short-run CPU.
      The CPU is a one-node-view upper bound, not a CPU soak.
- [ ] Revisit dense 2048. The sustained NPU time is at parity with the
      short-run CPU; a matched CPU soak and a cheaper accurate accumulation
      are the two levers. If neither closes it, test a two-key-partition chain
      per row before abandoning the design.

## 5. Integration, only after the gate

- [ ] Add KV append and RoPE to the chain prelude.
- [ ] Make the chain output feed the existing Q4_0 `attn_output` projection,
      ideally without a host round trip.
- [ ] Add the backend matcher / one-call attention link.
- [ ] Keep prefill attention on the CPU until decode attention is proven.

## Acceptance

The prototype is ready for production wiring when:

- eight heads run as eight east chains on all 32 tiles;
- the static configuration is the same one used by mmul, with no per-call
  ObjectFifo/NoC reconfiguration;
- 512-key per-layer wall-clock time is at or below the CPU attention island
  (provisional: 451 vs 627 us);
- the 2048 SWA/full mix wall-clock time is at or below the CPU equivalent
  (provisional: ~686 vs 852 us);
- no time figure is derived from an assumed or inferred NPU clock;
- the reference matches within a named policy and greedy text is unchanged;
- there are no hangs or AMD-Vi faults;
- the measured numbers and thermal context are recorded here (NPU soak done;
  CPU soak still open).

## Risks

- The cascade merge was the bottleneck with scalar math; it is now small.
  A full 8-chain layout adds NoC and K/V multicast pressure that four tiles
  do not exercise, so the one-chain number is optimistic until measured.
- K/V multicast across eight chains can consume NoC/L1 bandwidth even when the
  DRAM read is shared.
- Q through the weight stream must stay small enough and not collide with the
  mmul weight-stream budget.
- The chain sequence is unidirectional. There is no reverse broadcast for a
  global max; the online `(m,l,y)` merge is the only supported form.
- The 2048 numeric boundary is now reproduced by both probes; a full-layer
  result cannot be claimed until it is resolved.
- The POC runtime has a ~4 ms whole-call floor that hides the attention
  kernel. Until the kernel time is isolated, the CPU comparison rests on
  cycles alone and the gate is open.
- Marker-only kernels can lose their marker to the compiler (the first
  `chain4_begin` compiled its `event0` after `ret`). Keep markers inside
  kernels that do real work, and validate the trace balance before quoting
  cycles.
