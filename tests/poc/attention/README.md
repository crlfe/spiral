> Role: index.

# Attention probes

- [`common/`](common/) — shared attention tile, zero and final kernels.
- [`single_head/`](single_head/README.md) — one-head, four-row decode attention
  probe with streamed K/V and a f32 reference.
- [`gqa/`](gqa/README.md) — eight-head GQA program with shared K/V.
- [`chain4/`](chain4/README.md) — four-tile east cascade; one-chain and
  eight-chain entry points.
