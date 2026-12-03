#!/usr/bin/env python3
"""Compare 256x16, 64x16, and 64x32 weight tiling on the target matmuls.

The target list and quantization block sizes come from `sizes.md`. Only
formats whose block is at most 64 rows can use the 64-row tiles; the others
are reported as excluded. The comparison is per full matrix pass: expert
tensors are counted once, not by routed-token frequency.

For each shape the padded rows/cols, weight bytes, tile count, and tile size
are computed. The chain length comes from `flow.plan_stream` at the standard
8 KiB band and four tokens; the same `L` is used for every tile shape so the
comparison isolates the tile geometry. A tile of R rows and C columns rounds
the shape up to multiples of R*L and C. The script does not model the kernel
or DMA schedule; it shows where row/column padding and tile granularity
differ.

usage:
  python tests/bench/tile/tile_sizes.py
  python tests/bench/tile/tile_sizes.py --all
  python tests/bench/tile/tile_sizes.py --json out.json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import flow  # noqa: E402

DEFAULT_SIZES = HERE / "sizes.md"

TILES = (
    ("256x16", 256, 16),
    ("64x16", 64, 16),
    ("64x32", 64, 32),
)
COMPATIBLE_BLOCK_ROWS = 64


def _cells(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _clean(cell):
    return cell.replace("`", "").strip()


def _is_separator(cells):
    return all(set(cell) <= set(":- ") for cell in cells)


def _parse_number(value):
    value = _clean(value)
    return None if value in ("", "-", "—", "n/a") else int(value)


def _parse_float(value):
    value = _clean(value)
    return None if value in ("", "-", "—", "n/a") else float(value)


def parse_blocks(path):
    """Return {format: (block_rows, bits_per_weight)} from sizes.md."""
    blocks = {}
    in_table = False
    for line in Path(path).read_text().splitlines():
        if line.startswith("## Quantization blocks"):
            in_table = True
            continue
        if in_table and line.startswith("## "):
            break
        if not in_table or not line.startswith("|"):
            continue
        cells = _cells(line)
        if len(cells) < 5 or _is_separator(cells) or cells[0] == "type":
            continue
        name = _clean(cells[0]).upper()
        qk = _parse_number(cells[2])
        bits = _parse_float(cells[4])
        if qk is not None and bits is not None:
            blocks[name] = (qk, bits / 8.0)
    return blocks


def parse_targets(path, blocks):
    """Expand the target matmul table into (artifact, tensor, rows, cols, fmt)."""
    targets = []
    in_table = False
    artifact = ""
    for line in Path(path).read_text().splitlines():
        if line.startswith("## Target matmuls"):
            in_table = True
            continue
        if in_table and line.startswith("## "):
            break
        if not in_table or not line.startswith("|"):
            continue
        cells = _cells(line)
        if len(cells) < 5 or _is_separator(cells) or cells[0] == "artifact":
            continue
        if _clean(cells[0]):
            artifact = _clean(cells[0])
        tensor = _clean(cells[1])
        row_values = [
            _parse_number(value) for value in _clean(cells[2]).split("/")
        ]
        col_values = [
            _parse_number(value) for value in _clean(cells[3]).split("/")
        ]
        fmt = _clean(cells[4]).upper()
        if fmt not in blocks:
            continue
        row_values = [value for value in row_values if value is not None]
        col_values = [value for value in col_values if value is not None]
        if not row_values or not col_values:
            continue
        if len(row_values) == 1:
            pairs = [(row_values[0], col) for col in col_values]
        elif len(col_values) == 1:
            pairs = [(row, col_values[0]) for row in row_values]
        else:
            pairs = list(zip(row_values, col_values))
        for rows, cols in pairs:
            targets.append((artifact, tensor, rows, cols, fmt))
    return targets


def padded_shape(rows, cols, tile_rows, tile_cols, chain):
    row_quantum = tile_rows * chain
    padded_rows = -(-rows // row_quantum) * row_quantum
    padded_cols = -(-cols // tile_cols) * tile_cols
    return padded_rows, padded_cols


def tile_stats(rows, cols, fmt, blocks, tile_rows, tile_cols, chain):
    block_rows, bytes_per_weight = blocks[fmt]
    padded_rows, padded_cols = padded_shape(
        rows, cols, tile_rows, tile_cols, chain
    )
    useful = rows * cols * bytes_per_weight
    padded = padded_rows * padded_cols * bytes_per_weight
    tiles = (padded_rows // tile_rows) * (padded_cols // tile_cols)
    tile_bytes = tile_rows * tile_cols * bytes_per_weight
    return {
        "rows": padded_rows,
        "cols": padded_cols,
        "useful_bytes": useful,
        "padded_bytes": padded,
        "padding": padded / useful if useful else 0.0,
        "tiles": tiles,
        "tile_bytes": tile_bytes,
        "block_rows": block_rows,
    }


def compatible(fmt, blocks):
    return blocks[fmt][0] <= COMPATIBLE_BLOCK_ROWS


def print_shape_table(targets, blocks):
    print("\nPer-shape, 64-row-compatible targets")
    print(
        f"{'model':<16} {'tensor':<20} {'shape':>13} {'fmt':>6} {'L':>2} "
        f"{'256x16':>8} {'64x16':>8} {'64x32':>8} "
        f"{'tiles16':>9} {'tiles32':>9}"
    )
    print("-" * 122)
    for artifact, tensor, height, width, fmt in targets:
        if not compatible(fmt, blocks):
            continue
        chain = flow.plan_stream(height, width, 2048, 4)[1]
        values = {}
        for name, tile_rows, tile_cols in TILES:
            values[name] = tile_stats(
                height, width, fmt, blocks, tile_rows, tile_cols, chain
            )
        shape = f"{height}x{width}"
        print(
            f"{artifact:<16} {tensor[:20]:<20} {shape:>13} {fmt:>6} "
            f"{chain:>2} "
            f"{values['256x16']['padding']:>7.2f}x "
            f"{values['64x16']['padding']:>7.2f}x "
            f"{values['64x32']['padding']:>7.2f}x "
            f"{values['64x16']['tiles']:>9} "
            f"{values['64x32']['tiles']:>9}"
        )


def aggregate(targets, blocks):
    totals = {
        name: {
            "useful": 0.0,
            "padded": 0.0,
            "tiles": 0,
            "tile_bytes": 0.0,
        }
        for name, _, _ in TILES
    }
    per_model = defaultdict(
        lambda: {
            name: {"useful": 0.0, "padded": 0.0, "tiles": 0}
            for name, _, _ in TILES
        }
    )
    for artifact, _tensor, height, width, fmt in targets:
        if not compatible(fmt, blocks):
            continue
        chain = flow.plan_stream(height, width, 2048, 4)[1]
        for name, tile_rows, tile_cols in TILES:
            stats = tile_stats(
                height, width, fmt, blocks, tile_rows, tile_cols, chain
            )
            totals[name]["useful"] += stats["useful_bytes"]
            totals[name]["padded"] += stats["padded_bytes"]
            totals[name]["tiles"] += stats["tiles"]
            totals[name]["tile_bytes"] += stats["tile_bytes"]
            per_model[artifact][name]["useful"] += stats["useful_bytes"]
            per_model[artifact][name]["padded"] += stats["padded_bytes"]
            per_model[artifact][name]["tiles"] += stats["tiles"]
    return totals, per_model


def print_totals(totals):
    print("\nTotals over 64-row-compatible targets")
    print(
        f"{'tile':<8} {'useful GB':>10} {'padded GB':>10} "
        f"{'pad':>8} {'tiles':>10} {'mean tile B':>12}"
    )
    print("-" * 66)
    for name, _, _ in TILES:
        stats = totals[name]
        mean_tile = (
            stats["padded"] / stats["tiles"] if stats["tiles"] else 0.0
        )
        print(
            f"{name:<8} {stats['useful'] / 1e9:>10.3f} "
            f"{stats['padded'] / 1e9:>10.3f} "
            f"{stats['padded'] / stats['useful']:>7.3f}x "
            f"{stats['tiles']:>10} {mean_tile:>12.1f}"
        )


def print_models(per_model):
    print("\nPer-model padded weight GB (64-row-compatible tensors only)")
    print(
        f"{'model':<16} {'256x16':>10} {'64x16':>10} {'64x32':>10} "
        f"{'tiles16':>10} {'tiles32':>10}"
    )
    print("-" * 76)
    for model in sorted(per_model):
        values = per_model[model]
        print(
            f"{model:<16} {values['256x16']['padded'] / 1e9:>10.3f} "
            f"{values['64x16']['padded'] / 1e9:>10.3f} "
            f"{values['64x32']['padded'] / 1e9:>10.3f} "
            f"{values['64x16']['tiles']:>10} "
            f"{values['64x32']['tiles']:>10}"
        )


def print_excluded(targets, blocks):
    excluded = defaultdict(int)
    for _artifact, _tensor, _height, _width, fmt in targets:
        if not compatible(fmt, blocks):
            excluded[fmt] += 1
    if not excluded:
        return
    print("\nExcluded from 64-row tiling (block > 64 rows)")
    for fmt in sorted(excluded):
        block_rows = blocks[fmt][0]
        print(f"  {fmt:<8} block={block_rows:>3} rows  shapes={excluded[fmt]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sizes", type=Path, default=DEFAULT_SIZES,
        help=f"reference document (default: {DEFAULT_SIZES.name})",
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    blocks = parse_blocks(args.sizes)
    targets = parse_targets(args.sizes, blocks)
    if not targets:
        raise SystemExit(f"no target matmuls parsed from {args.sizes}")

    print_shape_table(targets, blocks)
    totals, per_model = aggregate(targets, blocks)
    print_totals(totals)
    print_models(per_model)
    print_excluded(targets, blocks)

    pad16 = totals["64x16"]["padded"]
    pad32 = totals["64x32"]["padded"]
    tiles16 = totals["64x16"]["tiles"]
    tiles32 = totals["64x32"]["tiles"]
    mean16 = pad16 / tiles16 if tiles16 else 0.0
    mean32 = pad32 / tiles32 if tiles32 else 0.0
    if pad16 and abs(pad16 - pad32) / pad16 < 1e-9:
        print(
            "\n64x16 vs 64x32: identical padded bytes; 64x32 has "
            f"{tiles16 / tiles32:.2f}x fewer tiles and "
            f"{mean32 / mean16:.2f}x larger mean tile bytes."
        )
    else:
        print(
            "\n64x16 vs 64x32: padded bytes "
            f"{pad32 / pad16:.3f}x; tiles {tiles32 / tiles16:.3f}x."
        )

    if args.json:
        payload = {
            "tiles": {
                name: totals[name] for name, _, _ in TILES
            },
            "models": {
                model: per_model[model] for model in sorted(per_model)
            },
        }
        with open(args.json, "w") as out:
            json.dump(payload, out, indent=1)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
