#!/usr/bin/env python3
"""Generate a hand-built preprocess+attention Runner case."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

BC_W = 512
GROUPS = 8
COMPUTES = 4
OUT_W = 128
Q_OBJ_WORDS = 2 * COMPUTES * OUT_W
SLAB_WORDS = 2 * COMPUTES * OUT_W  # one group output slab: 8 slots x 128 words
HEADS = 8
MAX_DIM = 512


def f32_bits(value: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(value)))[0]


def bf16_round(x):
    x = np.asarray(x, dtype=np.float32)
    b = x.view(np.uint32)
    lsb = (b >> 16) & 1
    b = b + 0x7FFF + lsb
    return (b >> 16).astype(np.uint16)


def bf16_to_f32(bits):
    bits = np.asarray(bits, dtype=np.uint16).astype(np.uint32)
    return (bits << 16).view(np.float32)


def rope_table(head_dim: int, position: int, base: float) -> np.ndarray:
    pairs = head_dim // 2
    theta_scale = np.float32(base) ** np.float32(-2.0 / head_dim)
    angles = np.empty(pairs, dtype=np.float32)
    theta = np.float32(position)
    for j in range(pairs):
        angles[j] = theta
        theta = np.float32(theta * theta_scale)
    cs = np.concatenate([
        np.cos(angles, dtype=np.float32),
        np.sin(angles, dtype=np.float32),
    ])
    return bf16_round(cs)


def bf16_f32_round(x):
    return bf16_to_f32(bf16_round(x)).astype(np.float32)


def ref_norm_rope(x, gain, cs_bits, eps=1e-6):
    x = bf16_to_f32(bf16_round(x)).astype(np.float64)
    half = x.shape[0] // 2
    scale = gain / np.sqrt(np.mean(x * x) + eps)
    ev = (x[:half] * scale).astype(np.float32)
    od = (x[half:] * scale).astype(np.float32)
    cs = bf16_to_f32(cs_bits)
    c = cs[:half]
    s = cs[half:]
    out = np.empty_like(x, dtype=np.float32)
    out[:half] = ev * c - od * s
    out[half:] = ev * s + od * c
    return out


def ref_norm_copy(x, eps=1e-6):
    x = bf16_to_f32(bf16_round(x)).astype(np.float64)
    return (x / np.sqrt(np.mean(x * x) + eps)).astype(np.float32)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--head-dim", type=int, choices=(256, 512), default=256)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--keys", type=int, default=512)
    p.add_argument("--position", type=int, default=None)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    D = args.head_dim
    keys = args.keys
    position = keys - 1 if args.position is None else args.position
    window = args.window
    max_keys = keys if window > 0 else keys
    if max_keys % 4:
        raise SystemExit("max_keys must be divisible by 4")
    rng = np.random.default_rng(args.seed)
    q_gain = 0.984375
    k_gain = 0.12695312
    inv_dim = 1.0 / D
    base = 10000.0 if D == 256 else 1000000.0
    eps = 1e-6

    # Raw projection layout: [8 Q heads | K | V], each D bf16. Q/K columns are
    # already pair-split; V is normal.
    raw_q = rng.normal(0.0, 1.0, (HEADS, D)).astype(np.float32)
    raw_k = rng.normal(0.0, 1.0, (D,)).astype(np.float32)
    raw_v = rng.normal(0.0, 1.0, (D,)).astype(np.float32)
    raw_qkv = np.concatenate([raw_q.reshape(-1), raw_k, raw_v])
    raw_bits = bf16_round(raw_qkv)
    raw_f32 = bf16_to_f32(raw_bits)
    raw_q_b = raw_f32[: HEADS * D].reshape(HEADS, D)
    raw_k_b = raw_f32[HEADS * D : HEADS * D + D]
    raw_v_b = raw_f32[HEADS * D + D :]
    cs_bits = rope_table(D, position, base)
    q_ref = np.stack([ref_norm_rope(raw_q_b[h], q_gain, cs_bits, eps)
                      for h in range(HEADS)])
    k_ref = ref_norm_rope(raw_k_b, k_gain, cs_bits, eps)
    v_ref = ref_norm_copy(raw_v_b, eps)

    # Historical cache rows in physical partitioned layout.
    hist_k = rng.normal(0.0, 1.0, (keys, D)).astype(np.float32)
    hist_k /= np.sqrt(np.mean(hist_k.astype(np.float64) ** 2, axis=1,
                              keepdims=True))
    hist_k = bf16_f32_round(hist_k * k_gain)
    hist_v = rng.normal(0.0, 1.0, (keys, D)).astype(np.float32)
    hist_v /= np.sqrt(np.mean(hist_v.astype(np.float64) ** 2, axis=1,
                              keepdims=True))
    hist_v = bf16_f32_round(hist_v)
    cache_k = hist_k.copy()
    cache_v = hist_v.copy()
    slot = position % max_keys
    cache_k[slot] = k_ref
    cache_v[slot] = v_ref

    rows_per_part = (max_keys + 3) // 4
    cache_in = np.zeros((max_keys * D,), dtype=np.uint32)
    cache_words = cache_in.view(np.uint16)
    for logical in range(max_keys):
        part = logical % 4
        row = logical // 4
        flat = (part * rows_per_part + row) * 2 * D
        cache_words[flat : flat + D] = bf16_round(cache_k[logical])
        cache_words[flat + D : flat + 2 * D] = bf16_round(cache_v[logical])

    # Attention reference over the full logical cache.
    qf = q_ref.astype(np.float32)
    kf = cache_k.astype(np.float32)
    vf = cache_v.astype(np.float32)
    if window > 0:
        count = min(position + 1, max_keys)
        start = max(0, count - window)
        kf = kf[start:count]
        vf = vf[start:count]
    scores = qf @ kf.T
    scores -= scores.max(axis=1, keepdims=True)
    w = np.exp(scores)
    w /= w.sum(axis=1, keepdims=True)
    expected_out = (w @ vf).astype(np.float32)

    # IO layout: D=256 uses twelve half-width slabs gathered as 32 words per
    # slot (active-4 QKV); D=512 keeps six slabs at 64 words per slot.
    active = 4 if D == 256 else 8
    valid_words = active * 8
    slab_count = 12 if active == 4 else 6
    slab_region_words = slab_count * SLAB_WORDS
    q_scratch0_word = slab_region_words
    q_scratch1_word = q_scratch0_word + Q_OBJ_WORDS
    out0_word = q_scratch1_word + Q_OBJ_WORDS
    out1_word = out0_word + Q_OBJ_WORDS
    gains_word = out1_word + Q_OBJ_WORDS
    io_words_total = gains_word + BC_W
    slab_stream_words = 8 * valid_words
    stream_total_words = slab_count * slab_stream_words
    io_words = np.zeros(io_words_total, dtype=np.uint32)
    stream_bytes = np.zeros(stream_total_words * 4, dtype=np.uint8)
    raw_nbytes = raw_bits.size * 2
    raw_u8 = raw_bits.tobytes()
    stream_bytes[:raw_nbytes] = np.frombuffer(raw_u8, dtype=np.uint8)
    rope_word_off = 5 * BC_W * 4
    cs_u8 = cs_bits.tobytes()
    stream_bytes[rope_word_off : rope_word_off + cs_bits.size * 2] = (
        np.frombuffer(cs_u8, dtype=np.uint8)
    )
    stream_words = stream_bytes.view(np.uint32)
    for wi in range(stream_total_words):
        slab = wi // slab_stream_words
        in_slab = wi % slab_stream_words
        out_slot = in_slab // valid_words
        word = in_slab % valid_words
        dst_word = slab * SLAB_WORDS + out_slot * OUT_W + word
        io_words[dst_word] = stream_words[wi]
    gain_off = gains_word * 2
    io_bf = io_words.view(np.uint16)
    q_gain_bits = np.full(D, bf16_round([q_gain])[0], dtype=np.uint16)
    k_gain_bits = np.full(D, bf16_round([k_gain])[0], dtype=np.uint16)
    io_bf[gain_off : gain_off + D] = q_gain_bits
    io_bf[gain_off + D : gain_off + 2 * D] = k_gain_bits
    # Q scratch/output regions start zeroed.

    # Train plan and configs.
    wave_count = 2
    config_words = np.zeros((wave_count * GROUPS * BC_W,), dtype=np.uint32)
    def cfg_base(wave, g):
        return (wave * GROUPS + g) * BC_W
    for wave in range(wave_count):
        for g in range(GROUPS):
            b = cfg_base(wave, g)
            if wave == 0:
                active = g in (0, 4)
                config_words[b + 107] = 1 if active else 3
                if active:
                    config_words[b + 96] = D
                    config_words[b + 97] = window
                    config_words[b + 98] = max_keys
                    config_words[b + 99] = 0
                    config_words[b + 100] = f32_bits(1.0)
                    config_words[b + 101] = f32_bits(q_gain)
                    config_words[b + 102] = f32_bits(k_gain)
                    config_words[b + 103] = f32_bits(eps)
                    config_words[b + 104] = (1 if g == 0 else 0) | 4
                    config_words[b + 105] = 2 if D == 256 else 1
                    config_words[b + 106] = f32_bits(inv_dim)
            else:
                config_words[b + 107] = 2
                config_words[b + 96] = D
                config_words[b + 97] = window
                config_words[b + 98] = max_keys
                config_words[b + 99] = 0
                config_words[b + 100] = f32_bits(1.0)
                config_words[b + 105] = 2 if D == 256 else 1
                config_words[b + 106] = f32_bits(inv_dim)

    meta = {
        "head_dim": D,
        "keys": keys,
        "position": position,
        "window": window,
        "max_keys": max_keys,
        "q_scratch0_word": q_scratch0_word,
        "q_scratch1_word": q_scratch1_word,
        "out0_word": out0_word,
        "out1_word": out1_word,
        "out_w": OUT_W,
        "q_obj_words": Q_OBJ_WORDS,
        "cache_row_word_offset": (slot % 4) * rows_per_part * D + (slot // 4) * D,
        "cache_region_words": max_keys * D,
        "gains_word": gains_word,
        "preprocess_tap_wrap": valid_words,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (args.out / "meta.txt").write_text(
        "\n".join(f"{k} {v}" for k, v in meta.items()) + "\n"
    )
    (args.out / "io.bin").write_bytes(io_words.tobytes())
    (args.out / "cache_in.bin").write_bytes(cache_in.tobytes())
    (args.out / "expected_out.bin").write_bytes(expected_out.tobytes())
    (args.out / "expected_cache_row.bin").write_bytes(
        np.concatenate([bf16_round(k_ref), bf16_round(v_ref)]).tobytes()
    )
    (args.out / "configs.bin").write_bytes(config_words.tobytes())
    print(f"wrote {args.out} (D={D}, keys={keys}, position={position})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
