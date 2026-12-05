> Role: tasks. Current as of 2026-11-25. History: `git log -- integrations/llama.cpp/TODO.md`.

# `ggml-spiral` tasks

Open work only. Design and matchers are in [`DESIGN.md`](DESIGN.md), build
steps in [`README.md`](README.md), numbers in
[`../../docs/measurements.md`](../../docs/measurements.md).

## Repository hygiene

- [x] Backend sources and this task list live in `integrations/llama.cpp`, not
      in the llama.cpp tree.
- [x] `SPIRAL_PROGRAM_DIR` defaults to the sibling `src/program`.
- [x] `llama-hooks.patch` is the only tracked llama.cpp delta.
- [ ] Re-verify `llama-hooks.patch` on each llama.cpp rebase: the registry
      include/registration and two CMake lines are the whole seam.
- [ ] Reconfigure `build-spiral`/`build-both` after a move or rebase; their
      CMake caches hold absolute paths.
- [ ] Decide whether to upstream the backend once the NPU path is competitive;
      until then it stays a patch on a local checkout.

## Verification still open

- [ ] Handle an NPU TDR/caught error by draining the pipeline, then retrying or
      failing cleanly. A timeout may leave the device unusable for subsequent
      processes until the driver resets; the transient TDR cascade seen while
      bringing up `llama-batched-bench` is the motivating case.
- [ ] Fix the internal CPU fallback for graphs that contain unsupported
      matmuls. `gemma-4-E2B-it-bf16.gguf --device Spiral0 -ngl 999` decodes
      garbage (and `gemma-4-E2B_q4_0-it.gguf --device Spiral0 -ngl 0` does the
      same); the identical command with `SPIRAL_MATMUL_ONLY=1`, which leaves
      the glue on the real CPU backend, is correct, and `--device none` is
      correct. The fallback claims the whole graph and executes thousands of
      nodes, so the defect is in the fallback graph views or the mixed-device
      assignment, not in the model or the NPU path.
- [ ] Greedy divergence from the CPU starts late rather than never: on a
      24-token prompt and a 64-token completion, NPU and CPU agree to character
      112 (~25 tokens) and then differ (`inherent` vs `physical`).
      `SPIRAL_NO_PRENORM=1` gives the same divergence point, so it is the
      native-Q4_0/Q6_K rounding, not the prelude. Record match lengths per
      prompt before treating "same greedy text" as a general claim.
- [ ] Record per-op NPU time and pack/dispatch/sync per token. Aggregate
      decode numbers are now in `docs/measurements.md`.

## Next work

1. **Chain hardening.**
   - [ ] Pipeline the chain row chunks; decode has one chunk and the chain runs
         synchronously because the output staging is shared.
   - [ ] Share the per-op weight streams with the chain BO instead of
         duplicating ~32 MB per 12288 FFN block.
2. **Graph-level fusion.**
   - [x] Softcap epilogue.
   - [x] FFN gate+up chained with GEGLU into the down matmul.
   - [ ] Q/K/V fusion for the 15 KV layers, only if the QK-norm/RoPE ordering
         can be respected (see the aliasing rule in `DESIGN.md`).
   - [ ] Keep the per-shape fallback for shared-KV layers (Q only).
3. **Broader decode path.**
   - [x] Measure backend splits/token and the CPU segments between them. The
         decode forward is one Spiral split; the current breakdown is in
         `docs/measurements.md` § 2.
   - [ ] Move RMS norm, RoPE and attention to the device. The backend no
         longer splits at those ops; the remaining cost is CPU execution inside
         the one graph. Device-side links belong to `src/program/TODO.md`.
   - [x] RMS-norm prelude matcher and dynamic switch (production only,
         `SPIRAL_NO_PRENORM=1` is the A/B switch). It covers the FFN gate+up
         chain. The attention norm stays on the host: Q/K/V are non-adjacent
         (indices 9/14/19, RoPE and reshapes between them) and one path has a
         ROPE consumer, so they cannot form one wide call. The graph view is not
         the blocker: all consumers are visible, and a real split boundary
         inserts a copy so the pattern stops matching safely.
4. **RMS-norm prelude inside fused calls.** The FFN chain now carries the
   prelude on op0: `prenorm=595`, `chains`/`ffn_chains` unchanged, CPU nodes
   20536 -> 19346, greedy text identical. The device cost is ~3.5 us on the
   synchronous chain, measured as +1.2% wall and no fan change in the soak.
   The remaining gap is the attention norm.
   - [x] `PreparedWeights::Impl::weights_bo` is a `std::shared_ptr<xrt::bo>`
         and `Program::prepare_prenorm(base, spec)` derives the variant without
         repacking or allocating. `--prenorm-spike` is bit-identical; the
         standalone backend path uses it (no duplicate BO, no +0.8 s prep).
   - [x] `prepare_chain` accepts the prelude on op0 (from a prenorm
         `PreparedWeights`) and writes the gain into op0's config. The
         concatenated TXN reuses the shared BO; no repack.
   - [x] `spiral_weight_chain` caches the shared-BO variant and
         `spiral_run_chain` stages the residual; the FFN gate+up pair uses it.
         No standalone QKV chain exists on this graph.
   - [x] `spiral_ffn_chain` caches the prenorm `PreparedChain` and
         `spiral_run_ffn_chain` stages the residual. E2B: `prenorm=595`,
         `chains`/`ffn_chains` unchanged at 595, CPU nodes 20536 -> 19346,
         greedy text identical. Wall is +0.7 ms/token (+1.4%).
   - [x] Plan grouping: a norm/gain feeding one contiguous wide chain is
         eligible; the variant is built at the first fused call and every
         fallback runner carries the same input.
   - [x] Standalone matmuls stay on the host norm; the grouping only takes a
         norm that one contiguous chain covers.
   - [x] Fused-prenorm cases are in `host/test.cc --prenorm-spike`: a
         2-segment wide call and a 2-op chain, both bit-exact against the
         host-normalized reference (see `docs/measurements.md`).
   - [x] 3000-token soak: prelude off 179.5 s / 17.29 t/s / Tctl 74.9 C /
         fans 4834/4667; prelude on 181.5 s / 17.09 t/s / Tctl 74.0 C /
         fans 4845/4667. So 1.2% slower, no fan change. Leave it on by
         default on the assumption that covering the attention norm will bring
         it to neutral or positive; `SPIRAL_NO_PRENORM=1` is the A/B switch.
   - [ ] Attention norm: Q/K/V are non-adjacent and one path has a ROPE
         consumer. Covering it needs a grouping across ROPE/reshape nodes or a
         shared normalized activation, not a per-matmul prelude.
5. **CPU fallback.** Softcap and GEGLU are on the device now. The remaining
   fallback is norms, RoPE, attention and small elementwise ops; do not
   optimize it before the chain/norm/attention links. The 4-slot E2B soak
   (54.4 t/s at 67.2 C, ~2.8k RPM; iGPU 87.9 t/s at 60.9 C and ~3.6k RPM)
   shows the remaining heat is host work, so device-side norm/RoPE/attention
   is the next E2B lever before adding slots or A4B.
   - [x] Claim host `MUL_MAT`s that cannot be packed as Q4_0/Q6_K (attention
         matmuls, F16 `per_layer_model_proj`) so they run in the internal
         fallback and the scheduler keeps the decode graph as one Spiral split.
         `SPIRAL_NO_CLAIM_CPU_MATMUL=1` is the A/B; numbers are in
         `docs/measurements.md` § 3. Do not claim Q4_0/Q6_K host weights: the
         loader uses `supports_op` to choose the Spiral weights buft.
   - [x] Soak the one-graph path. Single-stream 3000-token: 17.09 t/s at
         62.1 C. Four long-context slots: 53.66 t/s at 73.5 C, flat against
         the old 54.44 but hotter and still rising; the single-threaded
         internal attention is the limit.
   - [ ] Move attention off the single-threaded fallback (device link or a
         threaded CPU island) before adding slots.

## Open questions

1. Should per-handle BO ownership stay in `PreparedWeights` (current) or move to
   a backend-side map?
2. Is the K-multiple-of-256 contract sufficient for the E2B target, or is
   generic K padding required?
3. How should combined gate+up/QKV be exposed to the ggml scheduler: a graph
   rewrite, a custom op, or a backend graph-plan callback?
4. How do we bound "productive but quiet"? `Tctl`, iGPU temperature, fan RPM and
   CPU utilisation have a repeatable harness; the acceptance bar is proposed,
   not agreed (see `docs/measurements.md`).

## Risks

- **Weight BO residency:** one resident BO per prepared handle is in place;
  combined chains duplicate their segment weights. A prenorm variant of a
  fused handle must share that BO, not repack it.
- **Prenorm chain TXN:** `txn_concat` patches per-op offsets, so op0's prenorm
  base TXN must be generated before concatenation and only op0 may carry the
  extra input fill.
- **Padding:** canonical padded N=256 copies must be byte-identical to the
  reference golden cases.
- **Views/aliases:** weights must be dense and contiguous; view handling is
  deferred.
- **Scheduler isolation:** supporting only `MUL_MAT` creates many backend
  splits per token. The internal CPU backend reduces this to one split for the
  prompt graph; the decode graph still has boundaries.
- **XRT resources:** hundreds of resident BOs and one exclusive hw context must
  be validated for the native-quant weight set.
- **Numerics:** native Q4_0/Q6_K should be closer to CPU than dequantized bf16
  weights, but validate with greedy generation.
- **Head chunking:** 11 launches per token at 48 bands per chunk; a one-launch
  expansion needs a much larger weight BO and more fill parts.
- **Stale artifacts:** the old `hacking-spiral-1` design and its `fw/` output are
  not part of this backend. Do not resurrect or link them.

## Definition of done

- `ggml-spiral` builds cleanly with `-DGGML_SPIRAL=ON`.
- llama.cpp offloads all Gemma 4 E2B matmuls with
  `--device Spiral0 -ngl 999`.
- Q4_0 and Q6_K weights stay in native canonical form on the host; resident
  prepared BOs are reused across token steps.
- Greedy token output matches the CPU for a representative completion.
- pp/tg and backend splits are recorded and compared with the old prototype.
- A 300-token generation runs at a usable rate with both fan tachometers and
  `Tctl` staying near the idle baseline, recorded for CPU and NPU runs.
- The combined gate+up/QKV path has either a measured graph-level integration
  or a documented reason it remains benchmark-only.
