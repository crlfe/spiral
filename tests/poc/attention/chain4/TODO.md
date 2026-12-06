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

Current results are in [`README.md`](README.md): one-chain and eight-chain
cycles, the warm `run_iters` wall times, the 180 s NPU soak, and the matched
four-slot CPU soak. With independent slot caches the production layer is ~2.5x
the CPU at full 2048, ~3.1x at SWA 512/256 and ~2.8x on the 28/7 mix.

Not modeled yet:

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
- [x] Measure and soak the CPU attention island at the actual 4-slot shape
      (`1 token x 4 sequences`). Four concurrent slots give `ne=[n_kv,1,8,4]`;
      `-fa off`, one fallback thread. The 300 s sweep restarts a 64-token
      prompt so each pass crosses 512 and 2048 keys. Late-60 s medians:
      global 2048 2,226.8 us, local 512 400.4 us, local 2048 1,143.4 us.
      Thermal: 71.5 C peak (68.0 C late median), 3583 fan peak (2902 late),
      iGPU 49 C. The old 1,754/335/619 us were a 4-token batch and normalized
      by rows.
- [ ] Count bytes explicitly: header 64 B + `4 * 512 * 4` B accumulator per
      hop, plus the final 4 KiB bf16 output. Confirm the hop time against the
      cascade rate instead of inferring it.
- [x] Depth/tile-size study. L2 depth 2 and L1 depth 2 are best for the
      256-wide 16-key tile (142.6 us vs 150-153 at lower depths). The
      512-wide 16-key tile cannot double-buffer; the placer rejects it. A
      512-wide 8-key tile fits but needs an 8-key vector exponential; the
      scalar fallback is 460 us.
- [x] Record the measurement in this README, not `docs/measurements.md`,
      until the full 8-chain topology is measured.

## 2. Full static topology

- [x] Replace the per-head Q broadcast with the mmul-like per-group split:
      one group stream per column, split to the four compute rows through the
      MemTile. Each row receives its head's Q.
- [x] Put four compute tiles in each group; use the group input broadcast for
      the K/V key partition. See `attention_eight_chains.py`.
- [x] Replicate the chain across all four compute rows, then add the second
      chain per row in columns 4-7: eight chains, 32 active tiles, measured.
- [x] Route K/V partition `i` to the tile at chain position `i` across every
      head.
- [x] Keep the static FIFO/NoC declaration identical for mmul and attention.
      Q uses the group MemTile split, K/V uses the column MemTile forward, and
      the mode rides a config prelude as the first input object. All four
      computes in a group share it. The cascade mask/boundary edge remains the
      one static difference from mmul.
- [x] Watch program memory. The independent-slot eight-chain build peaks at
      11,632 B of 16 KiB (71.0%) with a 1,856 B stack; the one-row tile kernel
      is smaller than the four-row kernel.
- [x] Ensure only columns 3 and 7 send output to their DMA channels; no
      intermediate cascade state reaches main memory.
- [x] Join the four chain-end outputs per side at the column MemTile, matching
      the flow output join. The host drains two 16 KiB objects instead of
      eight 4 KiB objects.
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
- [x] Add the per-slot mode: four independent K/V caches, one per query row,
      with `attention_tile_row` processing one slot at a time. The column
      input stream is `[config][slot 0][slot 1][slot 2][slot 3]`; the four
      heads in the column share those caches.
- [x] Add the sliding-window clip and the 256-wide SWA variant:
      `--window 512 --head-dim 256` runs 512 effective keys in the E2B SWA
      shape at 396 us warm and 366 us soaked (ratio 0.534).
- [x] Measure the E2B mix: 28 SWA layers at 512/256 plus 7 full layers at
      2048/512. The early scalar/shared-K/V mix was parity; the vector softmax
      and independent caches moved it to the matched gate below.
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
- [x] Measure a dense 2048-key CPU layer directly (4-token batch). Four
      slots, `-fa off`, one fallback thread, the seven full layers: 1735-1795
      us, mean 1754 us. The same method gives 627 us at 512 keys. These are
      superseded by the matched one-token four-slot rows above.
- [x] Decide the gate (matched CPU). With independent slot caches the full
      2048 layer is 874 us against the matched CPU's 2,227 us (~2.5x faster),
      the production 256-wide SWA layer is 128 us against 400 us (~3.1x), and
      the 28/7 mix is ~277 us against 766 us (~2.8x). Charging the CPU its
      actual `-fa off` full-cache cost for the SWA layers (1,143 us) makes the
      mix gate ~4.9x, but the 2.8x row is the symmetric-window comparison.
- [x] Optimize the 256-wide SWA layer. The vector softmax (now the default)
      evaluates 32-lane exponents with the bf16 exp polynomial and an f32
      hi/lo exponent. The SWA layer is 143 us warm / 139 us soaked at ratio
      0.535; the full 2048 layer is 640 / 626 us at 0.799. The scalar
      `fast_exp` was the bottleneck, not the output or tile height.
- [x] Soak the CPU side for a matched comparison: 300 s at the four-slot,
      one-token shape, late-60 s medians, Tctl 71.5 C peak, 3583 fan peak.
- [x] Switch the attention path to a BF16 KV cache (`-ctk bf16 -ctv bf16`).
      The cache is still 2 bytes/element, `FLASH_ATTN_EXT` sees BF16 K/V, and
      a 16-token greedy completion is byte-identical to F16. The NPU kernel's
      bf16-input parity is 0.945; the F16-input op row is 1.090 because of the
      conversion. The CPU BF16 matmul path is ~1.6x faster than F16, so the
      gate narrows: 1.52x full 2048, 1.97x SWA 512/256, 1.69x mix (2.98x if
      the CPU is charged its actual 2048-key local cost). BF16 CPU soak:
      70.3 C peak, 67.0 C late median, 3337 fan peak.
- [x] Resolve the masked-key contract. The unified-cache `kv_rows` path gives
      the per-sequence rows; the local layer is a 512-row SWA window and the
      global layer 2049 rows. `fa_parity.py` compacts the valid rows and pads
      the tail to 64; the kernel masks the padding lanes from the per-slot
      valid counts in config words 1-4. Real parity: local 0.478, global
      0.551 against the CPU op. The separate per-slot path does not use the
      SWA window at decode, so `--kv-unified` is the production target.
- [ ] Measure the host gather/compaction cost per layer and decide whether
      the device should gather the `kv_rows` list instead.
- [x] Make the vector softmax the default and re-run the one-chain baseline
      through it: 75.6 / 201.9 / 648.8 us at 64 / 512 / 2048. The scalar path
      remains behind `--scalar-exp` for comparison and for the older probes.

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
- the production 256-wide SWA layer is at or below the CPU attention island
  (met: 128 vs 400 us F16, 253 us BF16);
- the 2048 SWA/full mix is at or below the CPU equivalent (met: 277 vs
  766 us F16 symmetric, 468 us BF16 symmetric, or 1,360/824 us as the CPU
  `-fa off` actually runs at 2048);
- no time figure is derived from an assumed or inferred NPU clock;
- the reference matches within a named policy and greedy text is unchanged;
- there are no hangs or AMD-Vi faults;
- the measured numbers and thermal context are recorded here (NPU and CPU
  soaks both done).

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
