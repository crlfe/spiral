"""End-to-end fused unpack + bf16 mmul test for `src/quants` formats."""

import argparse
import sys
from pathlib import Path

TESTS_ROOT = Path(__file__).resolve().parent
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

import common
import numpy as np
from ml_dtypes import bfloat16


def parse_args():
    parser = argparse.ArgumentParser(description="quants mmul test")
    common.add_common_args(parser)
    parser.add_argument(
        "--tile-rows", type=int, default=None,
        help="fused tile rows: 64 tests the single-record mmul",
    )
    return parser.parse_args()


def extract_64_rows(packed, weights_cols, tile_bytes=2304):
    """Extract one 64-row record pair per 16-column tile.

    The canonical transport tile is `[rows_tile][col_pair][2304]` with four
    288-byte records per 8-column half. A 64-row pair is record 0 and record 4
    (the first local row of each half), concatenated as 576 bytes.
    """
    cols_pairs = weights_cols // 16
    tiles = packed.reshape(-1, tile_bytes)
    pairs = np.empty(cols_pairs * 2 * 288, dtype=np.uint8)
    for col_pair in range(cols_pairs):
        tile = tiles[col_pair]
        pairs[col_pair * 576 : col_pair * 576 + 288] = tile[0:288]
        pairs[col_pair * 576 + 288 : (col_pair + 1) * 576] = tile[1152:1440]
    return pairs


def make_inputs(weights_rows, seed, inputs_vecs, inputs_len_tile):
    rng = np.random.default_rng(seed + 1000)
    inputs_rows = rng.integers(
        -4, 5, (inputs_vecs, weights_rows)
    ).astype(np.float32)
    packed = np.concatenate(
        [
            inputs_rows[
                :, tile * inputs_len_tile : (tile + 1) * inputs_len_tile
            ].reshape(-1)
            for tile in range(weights_rows // inputs_len_tile)
        ]
    )
    return packed.astype(bfloat16), inputs_rows


def main():
    args = parse_args()
    fmt = common.load_format(args.format)
    tile_rows = args.tile_rows or 256
    try:
        weights_rows, weights_cols, _ = common.resolve_shape(
            fmt, args.format, args.rows, args.cols,
            rows_multiple=64 if tile_rows == 64 else None,
        )
    except ValueError as exc:
        raise SystemExit(f"invalid shape: {exc}") from exc

    if tile_rows == 64:
        if weights_rows != 64:
            raise SystemExit("--tile-rows 64 needs a 64-row shape")
        # The host repacks canonical 256-row transport tiles; keep that case
        # for its weights and reference, then extract the first 64-row pair.
        case = common.prepare_case(
            fmt, args.format, args.seed, 256, weights_cols
        )
        constants = case.constants
        inputs_vecs = constants["kMmulInputsVecs"]
        inputs_len_tile = constants["kMmulInputsLen"]
        outputs_len_tile = constants["kMmulOutputsLen"]
        cols_tiles = weights_cols // constants["kTileCols"]
        packed_weights = extract_64_rows(case.packed, weights_cols)
        weights_matrix = (
            case.expected_weights.reshape(
                cols_tiles, 256, constants["kTileCols"]
            )
            .transpose(1, 0, 2)
            .reshape(256, weights_cols)[:64]
            .astype(np.float32)
        )
        matrix_rows = 64
        weight_count = matrix_rows * weights_cols
        tiles = weight_count // (64 * constants["kTileCols"])
        print(f"format: {args.format}")
        print(f"weights: {matrix_rows} rows x {weights_cols} cols (64-row tile)")
        print(f"packed bytes: {packed_weights.size}")
    else:
        case = common.prepare_case(
            fmt, args.format, args.seed, weights_rows, weights_cols
        )
        constants = case.constants
        inputs_vecs = constants["kMmulInputsVecs"]
        inputs_len_tile = constants["kMmulInputsLen"]
        outputs_len_tile = constants["kMmulOutputsLen"]
        cols_tiles = case.weights_cols // constants["kTileCols"]
        packed_weights = case.packed
        weights_matrix = (
            case.expected_weights.reshape(
                cols_tiles, case.weights_rows, constants["kTileCols"]
            )
            .transpose(1, 0, 2)
            .reshape(case.weights_rows, case.weights_cols)
            .astype(np.float32)
        )
        matrix_rows = case.weights_rows
        weight_count = case.expected_weights.size
        tiles = case.tiles
        common.print_case_header(case)

    packed_inputs, inputs_rows = make_inputs(
        matrix_rows, args.seed, inputs_vecs, inputs_len_tile
    )
    outputs_elems = cols_tiles * inputs_vecs * outputs_len_tile

    if not common.npu_available():
        print("ERROR: no NPU device available")
        return 1

    try:
        from aie import iron

        program = common.build_mmul_program(
            case.format_name,
            packed_weights.size,
            packed_inputs.size,
            outputs_elems,
            matrix_rows,
            case.weights_cols,
            tile_rows=tile_rows if tile_rows == 64 else None,
        )
        packed_tensor = iron.tensor(packed_weights, dtype=np.uint8)
        inputs_tensor = iron.tensor(packed_inputs, dtype=bfloat16)
        outputs = iron.zeros((outputs_elems,), dtype=np.float32)
        intervals, kernel_dir = common.run_traced(
            program,
            [packed_tensor, inputs_tensor, outputs],
            f"quants_mmul_{case.format_name}_"
            f"{matrix_rows}x{case.weights_cols}",
        )
    except common.NpuUnavailable as exc:
        print(f"ERROR: {exc}")
        return 1
    except Exception as exc:
        if common.is_device_error(exc):
            print(f"ERROR: {exc}")
            return 1
        raise

    flat = common.top_level_intervals(intervals)
    cycles = common.total_cycles(flat)
    print(f"cycles: {cycles}")
    print(f"cycles/tile: {cycles / tiles:.3f}")
    print(f"weights/cycle: {weight_count / cycles:.3f}")
    print(f"trace intervals: {len(flat)}")
    common.print_program_size(kernel_dir)

    expected_outputs = inputs_rows @ weights_matrix
    actual = np.asarray(outputs, dtype=np.float32).reshape(
        cols_tiles, inputs_vecs, outputs_len_tile
    )
    actual_outputs = actual.transpose(1, 0, 2).reshape(
        inputs_vecs, case.weights_cols
    )
    error = np.abs(actual_outputs - expected_outputs)
    if hasattr(fmt, "output_tolerance"):
        tolerance = fmt.output_tolerance(expected_outputs)
    else:
        column_scale = np.abs(expected_outputs).max(axis=0)
        tolerance = np.maximum(1e-5, 1e-3 * column_scale)

    if np.all(error <= tolerance):
        print(f"verified mmul (max abs error {error.max():.6f})")
        return 0

    print(f"FAILED mmul: max abs error {error.max():.6f}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
