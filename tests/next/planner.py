"""Skeleton planner for the next-generation NPU design.

The planner compares how well the design can pack a model's matmuls with
cascade chains. It is a test harness, not part of the device build.

Group model:

- A group receives one broadcast row block; its four compute tiles divide the
  columns of that row block.
- Groups are all-or-none: once a group is active, its input broadcast, split,
  and output transfers are live. Do not idle individual compute tiles; fill
  the group with concurrent work or leave the whole group idle.
- A matrix uses an L x C grid of groups. L groups form a chain and divide the
  rows; C groups cover independent column bands. The grid uses L*C groups and
  C*COMPUTES_PER_GROUP chains of length L.
- With a 64x16 tile, (L, C) = (1, 8) covers 64x512, (2, 4) covers 128x256,
  and (8, 1) covers 512x64. Most shapes land between those extremes.
- Independent matrices can occupy disjoint group grids. Idle whole groups only
  when there is no concurrent work to fill them.

Outputs, once implemented:

- padded versus useful weight bytes;
- row and column padding;
- active and idle groups, and the split-channel count;
- chain count/length, concurrent matrices, and serial batches;
- a first-order transfer/dispatch estimate.

TODO: fill in the model and tile tables from the target artifacts, then build
the online heuristic and the slower reference/optimal planner.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

# The fixed design in src/next.
GROUPS = 8
COMPUTES_PER_GROUP = 4
COMPUTE_TILES = GROUPS * COMPUTES_PER_GROUP
COLUMN_TILE = 16


@dataclass(frozen=True)
class Matmul:
    """One matmul shape and its scheduling context.

    rows/cols are the full logical matrix dimensions: rows is the reduction
    dimension (K) and cols is the output dimension (N).

    count is the number of times this matrix occurs in one model pass. For an
    expert tensor, count is the number of experts; for a dense tensor, count
    is the number of layers that use it.

    concurrency is the number of copies that can be in flight at once. Expert
    tensors use the active-expert count; dense matmuls use 1.
    """

    name: str
    rows: int
    cols: int
    quant: str
    count: int = 1
    concurrency: int = 1

    # TODO: record per-expert scale/bias, activation layout and output kind.


@dataclass(frozen=True)
class Model:
    """A model's matmul inventory."""

    name: str
    matmuls: tuple[Matmul, ...]
    notes: str = ""

    # TODO: add the full attention and pre/post matmul set for each artifact.
    # The shapes below are a starting point from tests/bench/tile/sizes.md.


@dataclass(frozen=True)
class TileShape:
    """One supported weight tile shape."""

    quant: str
    rows: int
    cols: int

    # TODO: add packed bytes, block row granularity, and carry/alignment rules.


@dataclass(frozen=True)
class GridShape:
    """An L x C group grid for one matrix or matrix group.

    L is the number of groups in each row chain. C is the number of independent
    column bands. The four computes in a group always cover four column tiles,
    so a grid uses C*4 chains of length L.
    """

    row_groups: int
    col_groups: int
    tile: TileShape

    @property
    def groups(self) -> int:
        return self.row_groups * self.col_groups

    @property
    def rows(self) -> int:
        return self.row_groups * self.tile.rows

    @property
    def cols(self) -> int:
        return self.col_groups * COMPUTES_PER_GROUP * self.tile.cols

    @property
    def chains(self) -> int:
        return self.col_groups * COMPUTES_PER_GROUP


@dataclass(frozen=True)
class GridCost:
    """One candidate grid cost, before a matrix is placed.

    This is the per-copy cost of using an L x C grid. Multiplicity and
    concurrency are applied by the planner after it chooses candidates.
    """

    matmul: Matmul
    grid: GridShape
    row_blocks: int
    col_blocks: int
    padded_rows: int
    padded_cols: int

    @property
    def active_groups(self) -> int:
        return self.grid.groups

    @property
    def chains(self) -> int:
        return self.grid.chains

    @property
    def grids_per_copy(self) -> int:
        return self.row_blocks * self.col_blocks

    @property
    def row_padding(self) -> int:
        return self.padded_rows - self.matmul.rows

    @property
    def col_padding(self) -> int:
        return self.padded_cols - self.matmul.cols

    @property
    def useful_weight_elems(self) -> int:
        return self.matmul.rows * self.matmul.cols

    @property
    def padded_weight_elems(self) -> int:
        return self.padded_rows * self.padded_cols

    @property
    def padding_fraction(self) -> float:
        if self.padded_weight_elems == 0:
            return 0.0
        return 1.0 - self.useful_weight_elems / self.padded_weight_elems


@dataclass
class Assignment:
    """One planned matrix placement."""

    matmul: Matmul
    grid: GridShape
    batch: int

    # TODO: add the group mask, row/column block, padding, and expected tiles.


@dataclass
class PlanMetrics:
    """Padding and utilization numbers for one model plan."""

    useful_weight_bytes: int = 0
    padded_weight_bytes: int = 0
    compute_tiles_used: int = 0
    active_groups: int = 0
    idle_groups: int = 0
    idle_compute_tiles: int = 0
    row_padding: int = 0
    col_padding: int = 0
    concurrent_chains: int = 0
    serial_batches: int = 0
    bandwidth_gbps: float = 0.0
    # TODO: add tile-seconds and the transfer/compute overlap estimate.


@dataclass
class Plan:
    """A model assignment plus its metrics."""

    model: Model
    algorithm: str
    assignments: list[Assignment] = field(default_factory=list)
    metrics: PlanMetrics = field(default_factory=PlanMetrics)

    # TODO: add rejected alternatives and an explanation/score for tuning.


# TODO: verify counts and add the missing matmuls from tests/bench/tile/sizes.md.
MODELS: tuple[Model, ...] = (
    Model(
        "gemma4_e2b_q4_0",
        (
            Matmul("ffn_gate_6144", 1536, 6144, "q4_0", count=15),
            Matmul("ffn_up_6144", 1536, 6144, "q4_0", count=15),
            Matmul("ffn_down_6144", 6144, 1536, "q4_0", count=15),
            Matmul("ffn_gate_12288", 1536, 12288, "q4_0", count=20),
            Matmul("ffn_up_12288", 1536, 12288, "q4_0", count=20),
            Matmul("ffn_down_12288", 12288, 1536, "q4_0", count=20),
            Matmul("attn_k", 1536, 512, "q4_0", count=15),
            Matmul("attn_v", 1536, 512, "q4_0", count=15),
            Matmul("inp_gate", 1536, 256, "q4_0", count=35),
            Matmul("token_embd_head", 1536, 262144, "q6_k", count=1),
        ),
        "Dense target; one 64-row tile is sufficient for Q4_0.",
    ),
    Model(
        "gemma4_26b_a4b_q4_0",
        (
            Matmul("ffn_gate_up_exps", 2816, 1408, "q4_0", 128, 8),
            Matmul("ffn_down_exps", 704, 2816, "q4_0", 128, 8),
            Matmul("ffn_gate", 2816, 2112, "q4_0", count=30),
            Matmul("ffn_up", 2816, 2112, "q4_0", count=30),
            Matmul("ffn_down", 2112, 2816, "q4_0", count=30),
            Matmul("token_embd_head", 2816, 262144, "q6_k", count=1),
        ),
        "MoE target: 128 experts, 8 active; 704/2112 need 64-row tiles.",
    ),
    Model(
        "qwen3.6_35b_a3b",
        (
            Matmul("ffn_gate_exps", 2048, 512, "q4_k", 256, 8),
            Matmul("ffn_up_exps", 2048, 512, "q4_k", 256, 8),
            Matmul("ffn_down_exps", 512, 2048, "q5_k", 256, 8),
            Matmul("token_embd_head", 2048, 262144, "q6_k", count=1),
        ),
        "MoE target with K-quants; superblocks require 256-row tiles.",
    ),
    Model(
        "ista_qwen3.8_q2_0",
        (
            Matmul("ffn_gate_exps", 2560, 640, "q2_0", 512, 10),
            Matmul("ffn_up_exps", 2560, 640, "q2_0", 512, 10),
            Matmul("ffn_down_exps", 640, 2560, "q2_0", 512, 10),
        ),
        "Q2_0 expert plane; QK=64 so 64-row tiles are legal.",
    ),
)

MODEL_BY_NAME = {model.name: model for model in MODELS}


# The starting support matrix. A quant may have several candidate shapes; the
# planner should eventually sweep them.
TILE_SHAPES: dict[str, tuple[TileShape, ...]] = {
    "q4_0": (TileShape("q4_0", 64, 16),),
    "q8_0": (TileShape("q8_0", 64, 16),),
    "q2_0": (TileShape("q2_0", 64, 16),),
    "f16": (TileShape("f16", 64, 16),),
    "q4_k": (TileShape("q4_k", 256, 16),),
    "q5_k": (TileShape("q5_k", 256, 16),),
    "q6_k": (TileShape("q6_k", 256, 16),),
}

# TODO: add candidate tiles such as q4_0 128x16/256x16 and 64x32, and reject
# shapes that violate the format's block or superblock row granularity.


def row_tiles(rows: int, tile_rows: int) -> int:
    """Number of row tiles needed for a matrix."""
    return (rows + tile_rows - 1) // tile_rows


def col_tiles(cols: int, tile_cols: int) -> int:
    """Number of column tiles needed for a matrix."""
    return (cols + tile_cols - 1) // tile_cols


def chain_capacity(chain_length: int) -> int:
    """Maximum concurrent chains at a given east-cascade length."""
    if chain_length < 1 or chain_length > GROUPS:
        raise ValueError(f"chain_length={chain_length} is outside 1..{GROUPS}")
    # Each compute lane can host one chain. Length 8 gives four chains;
    # length 1 gives 32. Both cover all eight groups.
    return COMPUTES_PER_GROUP * (GROUPS // chain_length)


def grid_shape(row_groups: int, col_groups: int, tile: TileShape) -> GridShape:
    """Build and validate an L x C grid."""
    if row_groups < 1 or col_groups < 1:
        raise ValueError("grid dimensions must be positive")
    if row_groups * col_groups > GROUPS:
        raise ValueError(
            f"grid {row_groups}x{col_groups} exceeds {GROUPS} groups"
        )
    return GridShape(row_groups, col_groups, tile)


def grid_cost(
    matmul: Matmul,
    tile: TileShape,
    row_groups: int,
    col_groups: int,
) -> GridCost:
    """Cost one L x C grid for one copy of a matrix."""
    if tile.quant != matmul.quant:
        raise ValueError(
            f"{matmul.name}: tile quant {tile.quant} != {matmul.quant}"
        )
    grid = grid_shape(row_groups, col_groups, tile)
    row_blocks = row_tiles(matmul.rows, grid.rows)
    col_blocks = col_tiles(matmul.cols, grid.cols)
    return GridCost(
        matmul=matmul,
        grid=grid,
        row_blocks=row_blocks,
        col_blocks=col_blocks,
        padded_rows=row_blocks * grid.rows,
        padded_cols=col_blocks * grid.cols,
    )


def grid_candidates(matmul: Matmul, tile: TileShape) -> tuple[GridCost, ...]:
    """Enumerate all legal L x C grids for one matrix and tile."""
    candidates = []
    for row_groups in range(1, GROUPS + 1):
        for col_groups in range(1, GROUPS // row_groups + 1):
            candidates.append(grid_cost(matmul, tile, row_groups, col_groups))
    return tuple(candidates)


def print_grid_candidates(model: Model) -> None:
    """Print the candidate grid table for a model."""
    for matmul in model.matmuls:
        tiles = TILE_SHAPES.get(matmul.quant)
        if tiles is None:
            print(f"{matmul.name}: no tile shape for {matmul.quant}")
            continue
        print(f"\n{matmul.name} ({matmul.rows}x{matmul.cols} {matmul.quant})")
        print("  L  C  groups    rows    cols   rpad   cpad  chains  grids")
        for tile in tiles:
            for cost in grid_candidates(matmul, tile):
                print(
                    f"  {cost.grid.row_groups:2d} {cost.grid.col_groups:2d} "
                    f"{cost.active_groups:6d} "
                    f"{cost.padded_rows:7d} {cost.padded_cols:7d} "
                    f"{cost.row_padding:6d} {cost.col_padding:6d} "
                    f"{cost.chains:7d} {cost.grids_per_copy:6d}"
                )


# Bandwidth is a function of active groups, not active chains. Four chains of
# length 8 and 32 chains of length 1 both use all eight split-input channels.
# TODO: replace with measured values for the new design. Starting estimates:
# 1 group ~14 GB/s, 2 ~27, 4 ~41, 6 ~49, 8 ~55.5.


def plan_online(model: Model) -> Plan:
    """Greedy online planner.

    TODO:
    - order matmuls by concurrency and size;
    - choose L and C for each matrix so the L*C grid balances row padding,
      column padding, active groups and serial batches;
    - choose the smallest legal tile for each quant;
    - pack independent matrices into disjoint group grids;
    - leave only whole groups idle;
    - batch when the model's concurrency exceeds the available chain slots.
    """
    raise NotImplementedError("TODO: implement the online planner")


def plan_optimal(model: Model) -> Plan:
    """Reference planner, allowed to be slower.

    TODO:
    - search (L, C), tile shape and group placement for each matrix;
    - enforce all-or-none group activation and L*C <= GROUPS;
    - minimize padding then idle compute time, or whatever score the online
      planner is asked to approach;
    - use this as the oracle when judging the online heuristic.
    """
    raise NotImplementedError("TODO: implement the reference/optimal planner")


def evaluate(plan: Plan) -> PlanMetrics:
    """Compute padding, occupancy and batch metrics for a plan.

    TODO:
    - count useful and padded weight bytes from the logical shape and tile;
    - count active compute tiles per chain and idle tiles per batch;
    - count active groups (the split-channel count), not concurrent chains;
    - count fully idle groups; partial-group idling must be impossible;
    - count chains, matrices and serial batches separately;
    - report row padding separately from column padding.
    """
    raise NotImplementedError("TODO: implement plan evaluation")


def print_model(model: Model) -> None:
    """Print the raw inventory before planning."""
    print(f"{model.name}: {model.notes}")
    for matmul in model.matmuls:
        print(
            f"  {matmul.name:24s} rows={matmul.rows:6d} "
            f"cols={matmul.cols:7d} {matmul.quant:6s} "
            f"count={matmul.count:4d} concurrency={matmul.concurrency}"
        )
    # TODO: print the plan, per-chain occupancy and the online/optimal delta.


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="list models and their matmul inventories",
    )
    parser.add_argument(
        "--list-tiles",
        action="store_true",
        help="list the currently supported weight tile shapes",
    )
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_BY_NAME),
        help="print one model's inventory; planning is TODO",
    )
    parser.add_argument(
        "--grids",
        action="store_true",
        help="print candidate grid costs for the selected model",
    )
    parser.add_argument(
        "--algorithm",
        choices=("online", "optimal"),
        default="online",
        help="planner under test (both are TODO)",
    )
    args = parser.parse_args(argv)

    if args.list_tiles:
        for quant, shapes in TILE_SHAPES.items():
            print(quant)
            for shape in shapes:
                print(f"  {shape.rows}x{shape.cols}")
        return 0

    if args.list_models or args.model is None:
        for model in MODELS:
            print_model(model)
        return 0

    model = MODEL_BY_NAME[args.model]
    print_model(model)
    if args.grids:
        print_grid_candidates(model)
    print(f"planner={args.algorithm}: TODO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
