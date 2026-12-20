"""Command-template chunking shared by the generator and the train probe.

The device control program is emitted as one instruction stream. This module
decodes that stream, cuts the prelude/wave/epilogue chunks, locates the
descriptor words the host patches, and writes the C++ template header.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from aie.utils import txn_trace

PATCH_KINDS = (
    ("split", "kSplit"),
    ("bcast", "kBcast"),
    ("out", "kOut"),
    ("all", "kGlobal"),
    ("config", "kConfig"),
    ("input", "kInput"),
    ("all_config", "kAllConfig"),
    ("all_input", "kAllInput"),
    ("cache_input", "kCacheInput"),
    ("cache_output", "kCacheOutput"),
    ("cache_output1", "kCacheOutput1"),
    ("cache_output2", "kCacheOutput2"),
    ("cache_output3", "kCacheOutput3"),
    ("cache_pad", "kCachePad"),
    ("pad", "kPad"),
    ("overlay", "kOverlay"),
)
KINDS = {name: index for index, (name, _) in enumerate(PATCH_KINDS)}

LAYOUT_FIELDS = (
    ("kGroups", "groups", None),
    ("kComputes", "computes", 1),
    ("kRingSlots", "ring_slots", 2),
    ("kColTiles", "col_tiles", 1),
    ("kOutputColTiles", "output_col_tiles", None),
    ("kObjectTiles", "tiles_per_object", 1),
    ("kFormatCode", "format_code", 2),
    ("kTileRows", "tile_rows", 64),
    ("kWaveRows", "wave_rows", None),
    ("kDefaultBatchRows", "default_batch_rows", 1),
    ("kMaxBatchRows", "max_batch_rows", 1),
    ("kInputValueBudget", "input_value_budget", None),
    ("kOutputTileBudget", "output_tile_budget", None),
    ("kAccumTileRowBudget", "accum_tile_row_budget", None),
    ("kBroadcastAll", "broadcast_all", 0),
    ("kMaxWaves", "max_waves", None),
    ("kBcW", "bc_w", None),
    ("kSpW", "sp_w", None),
    ("kOutW", "out_w", None),
    ("kBufWords", "buf_words", None),
    ("kSplitWords", "split_words", None),
    ("kCacheWords", "cache_words", None),
)


def op_words(ops) -> list[int]:
    words: list[int] = []
    for op in ops:
        words.extend(op.words)
    return words


def split_stream(words):
    """Return (header, prelude, wave block, epilogue) op lists."""
    ops = txn_trace.decode(words)
    if ops[0].kind != "header":
        raise RuntimeError("missing TXN header")
    body = ops[1:]
    first_wave = next(
        i
        for i, op in enumerate(body)
        if op.kind == "blockwrite" and (op.addr & 0xFFF) == 0x020
    )
    first_split_wait = next(
        i
        for i, op in enumerate(body)
        if op.kind == "tct" and ((op.words[3] >> 24) & 0xFF) == 1
    )
    return (
        words[:4],
        body[:first_wave],
        body[first_wave:first_split_wait],
        body[first_split_wait:],
    )


def preprocess_layout():
    """Per-transfer (group, kind) order for the preprocess control block.

    Only g0 (owning KV) and g4 (shared KV) perform preprocess work. Other
    groups receive just a config and the pad slot consumed by wave-kind 3,
    instead of full input/output/cache/gain descriptors.
    """
    layout = []
    for g in range(8):
        if g == 0:
            kinds = ("config", "input", "out", "cache_output",
                     "cache_output1", "cache_output2",
                     "cache_output3", "pad")
        elif g == 4:
            kinds = ("config", "input", "out", "pad")
        else:
            kinds = ("config", "pad")
        layout.extend((g, kind) for kind in kinds)
    return layout


def split_stream_attention(words, groups: int):
    """Split the production-stream template into all wave-kind chunks.

    The control program emits per-task-group waits after each block: the
    matmul block has three transfers per group followed by its wait ops, the
    preprocess block has eight transfers per group, the attention block has
    five, and an overlay-capable template follows attention with one Q4_0 and
    one Q6_K per-group transfer block. The split prelude waits close the
    epilogue.
    """
    ops = txn_trace.decode(words)
    if ops[0].kind != "header":
        raise RuntimeError("missing TXN header")
    body = ops[1:]

    def take_transfers(count: int):
        nonlocal pos
        out = []
        for _ in range(count):
            start = pos
            kinds = [op.kind for op in body[start : start + 5]]
            if (len(kinds) < 4 or kinds[0] != "blockwrite" or
                    kinds[1] != "patch"):
                raise RuntimeError("unexpected transfer op sequence")
            end = start + 2
            if body[end].kind == "maskpoll32":
                end += 1
            if [op.kind for op in body[end : end + 2]] != [
                "maskwrite32", "write32"
            ]:
                raise RuntimeError("unexpected transfer op sequence")
            end += 2
            out.extend(body[start:end])
            pos = end
        return out

    def take_waits(count: int):
        nonlocal pos
        out = body[pos : pos + count]
        if len(out) != count or any(op.kind != "tct" for op in out):
            raise RuntimeError("missing task waits")
        pos += count
        return out

    pos = 0
    prelude = take_transfers(groups)
    group = take_transfers(groups * 3)
    wait = take_waits(groups * 3)
    group.extend(wait)
    preprocess_count = len(preprocess_layout())
    preprocess = take_transfers(preprocess_count)
    wait = take_waits(preprocess_count)
    preprocess.extend(wait)
    attention = take_transfers(groups * 5)
    wait = take_waits(groups * 5)
    attention.extend(wait)
    overlay_q4 = []
    overlay_q6 = []
    if pos < len(body) and body[pos].kind == "blockwrite":
        overlay_q4 = take_transfers(groups)
        wait = take_waits(groups)
        overlay_q4.extend(wait)
        overlay_q6 = take_transfers(groups)
        wait = take_waits(groups)
        overlay_q6.extend(wait)
    epilogue = list(body[pos:])
    if not epilogue or any(op.kind != "tct" for op in epilogue):
        raise RuntimeError("missing split epilogue waits")
    if len(epilogue) != groups:
        raise RuntimeError("unexpected split epilogue wait count")
    return (words[:4], prelude, group, preprocess, attention,
            overlay_q4, overlay_q6, epilogue)

def patches(ops, chunk: str, kinds=None):
    """Descriptor patch points in one chunk, relative to the chunk start.

    ``kinds`` names the patch kinds in a repeated group block. The train probe
    uses ``("bcast", "out")``; the production wave block uses
    ``("config", "input", "out")``.
    """
    out = []
    word_at = 0
    ordinal = 0
    if chunk == "group" and kinds is None:
        kinds = ("bcast", "out")
    for index, op in enumerate(ops):
        if op.kind != "blockwrite" or index + 1 >= len(ops):
            word_at += len(op.words)
            continue
        nxt = ops[index + 1]
        if nxt.kind != "patch":
            word_at += len(op.words)
            continue
        if chunk == "prelude":
            kind = "split"
            group = (op.addr >> 25) & 0xFF
        elif chunk == "preprocess":
            layout = preprocess_layout()
            if kinds is not None:
                group = ordinal // len(kinds)
                kind = kinds[ordinal % len(kinds)]
            elif ordinal >= len(layout):
                raise ValueError("preprocess patch count exceeds layout")
            else:
                group, kind = layout[ordinal]
            ordinal += 1
        elif chunk in ("group", "attention"):
            if kinds is None:
                if chunk == "attention":
                    kinds = (
                        "config", "input", "cache_input", "cache_pad", "out"
                    )
            kind = kinds[ordinal % len(kinds)]
            group = ordinal // len(kinds)
            ordinal += 1
        elif chunk == "all":
            if ordinal == 0:
                kind = "all"
                group = -1
            else:
                kind = "out"
                group = ordinal - 1
            ordinal += 1
        elif chunk in ("overlay", "overlay_q4", "overlay_q6"):
            kind = "overlay"
            group = ordinal
            ordinal += 1
        elif chunk == "broadcast_all":
            if ordinal == 0:
                kind = "all_config"
                group = 0
            elif ordinal == 1:
                kind = "all_input"
                group = 0
            else:
                kind = "out"
                group = ordinal - 2
            ordinal += 1
        else:
            raise ValueError(f"unknown chunk {chunk!r}")
        arg, plus = nxt.data
        out.append(
            {
                "chunk": chunk,
                "kind": kind,
                "group": int(group),
                "arg": int(arg),
                "length_word": word_at + 4,
                "offset_word": word_at + len(op.words) + 10,
                "offset_high_word": word_at + len(op.words) + 11,
                "canonical_offset": int(plus),
            }
        )
        word_at += len(op.words)
    return out


def assemble(header, chunks, op_counts):
    words = list(header)
    for chunk in chunks:
        words.extend(op_words(chunk))
    words[2] = sum(op_counts)
    words[3] = 4 * len(words)
    return np.asarray(words, dtype=np.uint32)


def emit_words(name: str, words) -> str:
    if len(words) == 0:
        return f"inline constexpr uint32_t {name}[] = {{0u}};"
    lines = [f"inline constexpr uint32_t {name}[] = {{"]
    row = []
    for word in words:
        row.append(f"0x{int(word):08x}u")
        if len(row) == 8:
            lines.append("    " + ", ".join(row) + ",")
            row = []
    if row:
        lines.append("    " + ", ".join(row) + ",")
    lines.append("};")
    return "\n".join(lines)


def emit_patches(name: str, entries) -> str:
    lines = [f"inline constexpr Patch {name}[] = {{"]
    for entry in entries:
        lines.append(
            "    {%d, %d, %d, %d, %d, 0x%xull},"
            % (
                KINDS[entry["kind"]],
                entry["group"],
                entry["arg"],
                entry["length_word"],
                entry["offset_word"],
                entry["canonical_offset"],
            )
        )
    lines.append("};")
    return "\n".join(lines)


def emit_patch_kinds() -> str:
    lines = ["enum PatchKind {"]
    for index, (_, name) in enumerate(PATCH_KINDS):
        lines.append(f"  {name} = {index},")
    lines.append("};")
    return "\n".join(lines)


def layout_lines(layout: dict) -> list[str]:
    lines = []
    for name, key, default in LAYOUT_FIELDS:
        if key == "wave_rows" and key not in layout:
            value = layout.get("tile_rows", 64)
        elif key == "output_col_tiles" and key not in layout:
            value = layout.get("col_tiles", 1)
        elif key == "default_batch_rows" and key not in layout:
            value = layout.get("batch_rows", 1)
        elif key == "max_batch_rows" and key not in layout:
            value = layout.get("max_batch_rows", layout.get("batch_rows", 1))
        elif default is None:
            value = layout[key]
        else:
            value = layout.get(key, default)
        lines.append(f"inline constexpr int {name} = {value};")
    return lines


def write_header(path: Path, namespace: str, table, chunks, prelude_entries,
                 group_entries, all_entries, preprocess_entries=None,
                 attention_entries=None, overlay=None) -> None:
    preprocess_entries = preprocess_entries or [
        {"kind": "pad", "group": 0, "arg": 0, "length_word": 0,
         "offset_word": 0, "canonical_offset": 0}
    ]
    attention_entries = attention_entries or [
        {"kind": "pad", "group": 0, "arg": 0, "length_word": 0,
         "offset_word": 0, "canonical_offset": 0}
    ]
    overlay = overlay or {}
    parts = [
        "// Generated by build.py; do not edit.",
        "#pragma once",
        "#include <cstdint>",
        "",
        f"namespace {namespace} {{",
        "",
        emit_patch_kinds(),
        "",
        "struct Patch {",
        "  int kind;",
        "  int group;",
        "  int arg;",
        "  int length_word;",
        "  int offset_word;",
        "  uint64_t canonical_offset;",
        "};",
        "",
        *layout_lines(table["layout"]),
        "",
        "inline constexpr int kCfgOverlayGate = 47;",
        "inline constexpr int kSrcOverlayGate = 111;",
        f"inline constexpr int kOverlayEnabled = {int(overlay.get('enabled', 0))};",
        f"inline constexpr int kOverlayProgramWords = {overlay.get('program_words', 1)};",
        f"inline constexpr int kOverlayStreamWords = {overlay.get('stream_words', 0)};",
        f"inline constexpr int kOverlayQ4Ops = {overlay.get('q4_ops', 0)};",
        f"inline constexpr int kOverlayQ6Ops = {overlay.get('q6_ops', 0)};",
        f"inline constexpr int kOverlayQ4PatchCount = {len(overlay.get('q4_patches', []))};",
        f"inline constexpr int kOverlayQ6PatchCount = {len(overlay.get('q6_patches', []))};",
        emit_words("kOverlayStreams", overlay.get("streams", [0])),
        "",
        emit_words("kHeader", table["header"]),
        "",
    ]
    for name, ops in chunks:
        parts.append(emit_words("k" + name.capitalize(), op_words(ops)))
        parts.append("")
    parts.append(emit_words("kOverlayQ4", overlay.get("q4_words", [0])))
    parts.append("")
    parts.append(emit_words("kOverlayQ6", overlay.get("q6_words", [0])))
    parts.append("")
    parts.extend(
        [
            "inline constexpr int kPreludeOps = %d;"
            % table["chunks"]["prelude"]["ops"],
            "inline constexpr int kGroupOps = %d;"
            % table["chunks"]["group"]["ops"],
            "inline constexpr int kPreprocessOps = %d;"
            % table["chunks"].get("preprocess", {"ops": 0})["ops"],
            "inline constexpr int kAttentionOps = %d;"
            % table["chunks"].get("attention", {"ops": 0})["ops"],
            "inline constexpr int kAllOps = %d;"
            % table["chunks"].get("all", {"ops": 0})["ops"],
            "inline constexpr int kEpilogueOps = %d;"
            % table["chunks"]["epilogue"]["ops"],
            "",
            emit_patches("kPreludePatches", prelude_entries),
            "",
            emit_patches("kGroupPatches", group_entries),
            "",
            emit_patches("kPreprocessPatches", preprocess_entries),
            "",
            emit_patches("kAttentionPatches", attention_entries),
            "",
            emit_patches(
                "kOverlayQ4Patches",
                overlay.get("q4_patches") or [
                    {"kind": "pad", "group": 0, "arg": 0,
                     "length_word": 0, "offset_word": 0,
                     "canonical_offset": 0}
                ],
            ),
            "",
            emit_patches(
                "kOverlayQ6Patches",
                overlay.get("q6_patches") or [
                    {"kind": "pad", "group": 0, "arg": 0,
                     "length_word": 0, "offset_word": 0,
                     "canonical_offset": 0}
                ],
            ),
            "",
        ]
    )
    if all_entries:
        parts.extend([emit_patches("kAllPatches", all_entries), ""])
    parts.extend(
        [
            f"}}  // namespace {namespace}",
            "",
        ]
    )
    path.write_text("\n".join(parts))
