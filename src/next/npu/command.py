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
        elif chunk == "group":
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
                 group_entries, all_entries) -> None:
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
        emit_words("kHeader", table["header"]),
        "",
    ]
    for name, ops in chunks:
        parts.append(emit_words("k" + name.capitalize(), op_words(ops)))
        parts.append("")
    parts.extend(
        [
            "inline constexpr int kPreludeOps = %d;"
            % table["chunks"]["prelude"]["ops"],
            "inline constexpr int kGroupOps = %d;"
            % table["chunks"]["group"]["ops"],
            "inline constexpr int kAllOps = %d;"
            % table["chunks"]["all"]["ops"],
            "inline constexpr int kEpilogueOps = %d;"
            % table["chunks"]["epilogue"]["ops"],
            "",
            emit_patches("kPreludePatches", prelude_entries),
            "",
            emit_patches("kGroupPatches", group_entries),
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
