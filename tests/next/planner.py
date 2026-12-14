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
- The scheduling unit is one column band over all reduction rows. Row bands are
  internal to the unit, as they are inside one mmul operation; they are not
  independently schedulable because they accumulate into one output.
- A compute tile covers 512 output columns (32 transport tiles), so a group's
  four computes cover 2048 columns before slicing. With a 64-row tile,
  (L, C) = (1, 8) covers 64x16384, (2, 4) covers 128x8192, and (8, 1) covers
  512x2048. A matrix narrower than its band divides each group's four computes
  into slices, so its padded width is the matrix width rounded to 64 columns.
  Most shapes land between those extremes.
- Independent matrices can occupy disjoint group grids. Idle whole groups only
  when there is no concurrent work to fill them.
- A unit is ready only after every matrix in its ``deps`` finishes. A wave is
  one frontier, so a producer and its consumer never share a wave. The model
  graph is enforced for active scope.
- A train is a run of consecutive waves whose split values are all known when
  the train is dispatched, so its weights can be packed into one buffer. A
  ``data`` dependency may stay inside a train: split-ahead orders the next
  broadcast behind the producer's drain. A ``select`` dependency ends the train,
  because the consumer's weights are not known until the producer's output
  reaches the host.

Outputs:

- padded versus useful weight bytes;
- row and column padding;
- active and idle groups, and the split-channel count;
- chain count/length, concurrent matrices, serial waves and trains;
- buffer-rounded broadcast, split and output transport bytes;
- a first-order transfer/compute/fixed/dispatch estimate. Trains are capped by
  ``--waves-per-train`` (zero: as long as the dependencies allow) and cut at
  every ``select`` dependency.

TODO: fill in the model and tile tables from the target artifacts, then finish
the resident/active semantics.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

# The fixed design in src/next/npu.
GROUPS = 8
COMPUTES_PER_GROUP = 4
COMPUTE_TILES = GROUPS * COMPUTES_PER_GROUP
COLUMN_TILE = 16
COMPUTE_COLUMNS = 512


@dataclass(frozen=True)
class Dep:
    """A producer edge into a matrix.

    A ``data`` edge passes activations: the consumer's broadcast must follow
    the producer, but its split (weights) is already known, so both may share a
    train. A ``select`` edge chooses the consumer's weights (MoE routing, early
    exit, speculative acceptance), so a train must end at the producer because
    the split is not known until that output reaches the host.
    """

    name: str
    kind: str = "data"

    def __post_init__(self):
        if self.kind not in ("data", "select"):
            raise ValueError(f"unknown dependency kind: {self.kind!r}")


@dataclass(frozen=True)
class Matmul:
    """One matmul shape and its scheduling context.

    rows/cols are the full logical matrix dimensions: rows is the reduction
    dimension (K) and cols is the output dimension (N).

    resident_count is the number of copies whose weights must be resident or
    accounted for in one model pass. For an expert tensor it is the total
    expert count; for a dense tensor it is the number of layers.

    active_count is the number of copies that can be in flight in one
    scheduling slice. Expert tensors use the active-expert count; dense
    matmuls use 1.
    """

    name: str
    rows: int
    cols: int
    quant: str
    resident_count: int = 1
    active_count: int = 1

    # Producer matrices that must finish before this one starts. Dependencies
    # are enforced for active scope, where each matrix has one copy in flight.
    # A bare name is a ``data`` edge; use ``Dep(name, "select")`` when the
    # producer chooses this matrix's weights.
    deps: tuple[Dep, ...] = ()

    # TODO: record per-expert scale/bias, activation layout and output kind.

    def __post_init__(self):
        object.__setattr__(
            self,
            "deps",
            tuple(
                Dep(dep) if isinstance(dep, str) else dep for dep in self.deps
            ),
        )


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
    """One supported weight tile shape.

    ``cols`` is the transport tile width (16); a compute tile covers
    ``COMPUTE_COLUMNS`` output columns.
    """

    quant: str
    rows: int
    cols: int

    # TODO: add packed bytes, block row granularity, and carry/alignment rules.


@dataclass(frozen=True)
class GridShape:
    """An L x C group grid for one matrix or matrix group.

    L is the number of groups in each row chain. C is the number of independent
    column bands. The four computes in a group cover four 512-column slices, so
    a grid spans C * 4 * 512 columns before a narrow matrix is sliced.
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
        return self.col_groups * COMPUTES_PER_GROUP * COMPUTE_COLUMNS

    @property
    def chains(self) -> int:
        return self.col_groups * COMPUTES_PER_GROUP

    @property
    def bcast_all(self) -> bool:
        """A single L=1, C=all op can share one config and activation stream."""
        return self.row_groups == 1 and self.col_groups == GROUPS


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
        """Schedulable units per copy: one per column band."""
        return self.col_blocks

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

    @property
    def unit_cols(self) -> int:
        """Padded output columns in one column-band unit."""
        return self.padded_cols // self.col_blocks

    @property
    def unit_weight_bytes(self) -> int:
        bits = QUANT_BITS_PER_WEIGHT[self.matmul.quant]
        return round(self.padded_rows * self.unit_cols * bits / 8)

    @property
    def rows_per_group(self) -> int:
        """Padded reduction rows owned by one group in a chain."""
        return self.padded_rows // self.grid.row_groups

    @property
    def tile_bytes(self) -> int:
        bits = QUANT_BITS_PER_WEIGHT[self.matmul.quant]
        return math.ceil(self.grid.tile.rows * COLUMN_TILE * bits / 8)

    @property
    def tile_words(self) -> int:
        stride = self.tile_bytes // TOKEN_BYTES
        return stride // TOKEN_BYTES

    @property
    def tiles_per_object(self) -> int:
        # Keep the mmul policy: largest of 1, 2, 4, 8 tiles that fits.
        # TODO: choose from measured cost, including tail-aware sizes.
        capacity = COMPUTE_SPLIT_WORDS // self.tile_words
        if capacity < 1:
            raise ValueError(
                f"{self.matmul.name}: tile exceeds the compute split receive"
            )
        return max(size for size in (8, 4, 2, 1) if size <= capacity)

    @property
    def col_tiles_per_compute(self) -> int:
        """Transport tiles per compute in one band, after column slicing."""
        return self.padded_cols // (
            self.col_blocks * self.grid.col_groups * COMPUTES_PER_GROUP * COLUMN_TILE
        )

    @property
    def row_bands(self) -> int:
        return ceil_div(self.rows_per_group, ACTIVATION_ELEMS)

    @property
    def row_tiles(self) -> tuple[int, ...]:
        return tuple(
            ceil_div(
                min(
                    ACTIVATION_ELEMS,
                    self.rows_per_group - index * ACTIVATION_ELEMS,
                ),
                self.grid.tile.rows,
            )
            for index in range(self.row_bands)
        )

    @property
    def row_bands_config(self) -> int:
        return self.row_bands + self.row_bands % 2

    @property
    def total_tiles(self) -> int:
        return self.col_blocks * sum(
            rows * self.col_tiles_per_compute for rows in self.row_tiles
        )

    @property
    def unit_total_tiles(self) -> int:
        return sum(rows * self.col_tiles_per_compute for rows in self.row_tiles)

    @property
    def unit_total_words(self) -> int:
        return self.unit_total_tiles * self.tile_words

    @property
    def unit_slots(self) -> int:
        return ceil_div(self.unit_total_words, INPUT_SPLIT_WORDS)

    @property
    def unit_bcast_objects(self) -> int:
        # One config, the even activation objects, then the ring pad.
        return 1 + self.row_bands_config + 1

    @property
    def outs(self) -> int:
        return ceil_div(COMPUTE_COLUMNS * TOKEN_BYTES, OUTPUT_WORDS * 4)

    @property
    def bcast_all(self) -> bool:
        """A single L=1, C=all op can share one config and activation stream."""
        return self.grid.bcast_all

    @property
    def unit_bcast_bytes(self) -> int:
        streams = 1 if self.bcast_all else self.grid.groups
        return streams * self.unit_bcast_objects * INPUT_BCAST_WORDS * 4

    @property
    def unit_split_bytes(self) -> int:
        return (
            self.grid.groups
            * self.unit_slots
            * COMPUTES_PER_GROUP
            * INPUT_SPLIT_WORDS
            * 4
        )

    @property
    def unit_out_objects(self) -> int:
        return self.outs + ring_pad(self.outs)

    @property
    def unit_output_bytes(self) -> int:
        return (
            self.grid.col_groups
            * self.unit_out_objects
            * COMPUTES_PER_GROUP
            * OUTPUT_WORDS
            * 4
        )

    @property
    def unit_transport_bytes(self) -> int:
        return self.unit_split_bytes + self.unit_bcast_bytes + self.unit_output_bytes

    @property
    def transport_bytes_per_copy(self) -> int:
        return self.grids_per_copy * self.unit_transport_bytes

    @property
    def transfer_us(self) -> float:
        return self.transport_bytes_per_copy / (group_gbps(self.grid.groups) * 1e3)

    @property
    def compute_us(self) -> float:
        rows = (
            self.total_tiles
            * self.grid.groups
            * COMPUTES_PER_GROUP
            * self.grid.tile.rows
        )
        return rows * COMPUTE_NS_PER_ROW / 1e3

    @property
    def estimated_us(self) -> float:
        """Measured transfer and compute, overlapped."""
        return max(self.transfer_us, self.compute_us)

    @property
    def copies_per_wave(self) -> int:
        """Copies of this matrix that fit in one 8-group wave."""
        return GROUPS // self.active_groups

    @property
    def serial_waves(self) -> int:
        """Approximate serial waves for the resident copies."""
        concurrent = min(self.matmul.active_count, self.copies_per_wave)
        return (self.matmul.resident_count + concurrent - 1) // concurrent


def transport_share(cost: GridCost) -> tuple[int, int, int]:
    """Return one column-band unit's transport bytes."""
    return (
        cost.unit_bcast_bytes,
        cost.unit_split_bytes,
        cost.unit_output_bytes,
    )


@dataclass
class Assignment:
    """One planned matrix placement."""

    matmul: Matmul
    grid: GridShape
    wave: int

    # TODO: add the column band, copy index, padding, and expected tiles.


@dataclass(frozen=True)
class PackedItem:
    """One column-band unit scheduled in a wave."""

    matmul: Matmul
    copy_index: int
    unit_index: int
    grid: GridShape
    weight_bytes: int
    bcast_bytes: int
    split_bytes: int
    output_bytes: int
    compute_us: float

    @property
    def groups(self) -> int:
        return self.grid.groups

    @property
    def streams(self) -> int:
        """Broadcast streams needed by this item."""
        return 1 if self.grid.bcast_all else self.grid.groups

    @property
    def chains(self) -> int:
        return self.grid.chains

    @property
    def transport_bytes(self) -> int:
        return self.bcast_bytes + self.split_bytes + self.output_bytes


@dataclass(frozen=True)
class Wave:
    """One 8-group wave of column-band units."""

    items: tuple[PackedItem, ...]

    @property
    def groups_used(self) -> int:
        return sum(item.groups for item in self.items)

    @property
    def idle_groups(self) -> int:
        return GROUPS - self.groups_used

    @property
    def streams(self) -> int:
        return sum(item.streams for item in self.items)

    @property
    def fixed_us(self) -> float:
        """Wave floor plus broadcast-stream and item setup."""
        return WAVE_US + STREAM_US * self.streams + ITEM_US * len(self.items)

    @property
    def chains(self) -> int:
        return sum(item.chains for item in self.items)

    @property
    def weight_bytes(self) -> int:
        return sum(item.weight_bytes for item in self.items)

    @property
    def bcast_bytes(self) -> int:
        return sum(item.bcast_bytes for item in self.items)

    @property
    def split_bytes(self) -> int:
        return sum(item.split_bytes for item in self.items)

    @property
    def output_bytes(self) -> int:
        return sum(item.output_bytes for item in self.items)

    @property
    def compute_us(self) -> float:
        """Items occupy disjoint groups, so the wave waits on the slowest."""
        return max((item.compute_us for item in self.items), default=0.0)

    @property
    def transport_bytes(self) -> int:
        return self.bcast_bytes + self.split_bytes + self.output_bytes

    @property
    def transfer_us(self) -> float:
        """Transfer time from the aggregate and per-item bandwidth limits.

        The aggregate term keeps a balanced wave at the active-group rate. The
        per-item term stops a large narrow-grid item from riding on the other
        items' groups: a 1x1 item still gets one group's bandwidth.
        """
        groups = self.groups_used
        if groups == 0:
            return 0.0
        aggregate = group_gbps(groups)
        total_us = self.transport_bytes / (aggregate * 1e3)
        item_us = 0.0
        for item in self.items:
            alone = group_gbps(item.groups)
            fair = aggregate * item.groups / groups
            share = alone + ITEM_FAIR_BLEND * (fair - alone)
            item_us = max(item_us, item.transport_bytes / (share * 1e3))
        return max(total_us, item_us)


@dataclass
class PlanMetrics:
    """Padding and utilization numbers for one model plan."""

    useful_weight_bytes: int = 0
    padded_weight_bytes: int = 0
    useful_weight_elems: int = 0
    padded_weight_elems: int = 0
    grid_units: int = 0
    compute_tiles_used: int = 0
    active_groups: int = 0
    idle_groups: int = 0
    idle_compute_tiles: int = 0
    row_padding: int = 0
    col_padding: int = 0
    concurrent_chains: int = 0
    serial_waves: int = 0
    trains: int = 0
    bandwidth_gbps: float = 0.0
    weight_bytes: int = 0
    bcast_bytes: int = 0
    split_bytes: int = 0
    output_bytes: int = 0
    transport_bytes: int = 0
    buffer_padding_bytes: int = 0
    transfer_us: float = 0.0
    compute_us: float = 0.0
    fixed_us: float = 0.0
    dispatch_us: float = 0.0
    estimated_us: float = 0.0
    # TODO: add tile-seconds and the transfer/compute overlap estimate.


@dataclass
class Plan:
    """A model assignment plus its metrics."""

    model: Model
    algorithm: str
    scope: str = "active"
    selected: tuple[GridCost, ...] = ()
    assignments: list[Assignment] = field(default_factory=list)
    waves: list[Wave] = field(default_factory=list)
    # Train index of each wave, so a runner can split the plan at select edges.
    train_of: tuple[int, ...] = ()
    metrics: PlanMetrics = field(default_factory=PlanMetrics)

    @property
    def train_count(self) -> int:
        """Number of trains the plan needs."""
        return 0 if not self.train_of else self.train_of[-1] + 1

    # TODO: add rejected alternatives and an explanation/score for tuning.


# TODO: verify counts and add the missing matmuls from tests/bench/tile/sizes.md.
MODELS: tuple[Model, ...] = (
    Model(
        "gemma4_e2b_q4_0",
        (
            Matmul(
                "ffn_gate_6144",
                1536,
                6144,
                "q4_0",
                resident_count=15,
                deps=("attn_k", "attn_v", "inp_proj"),
            ),
            Matmul(
                "ffn_up_6144",
                1536,
                6144,
                "q4_0",
                resident_count=15,
                deps=("attn_k", "attn_v", "inp_proj"),
            ),
            Matmul(
                "ffn_down_6144",
                6144,
                1536,
                "q4_0",
                resident_count=15,
                deps=("ffn_gate_6144", "ffn_up_6144"),
            ),
            Matmul(
                "ffn_gate_12288",
                1536,
                12288,
                "q4_0",
                resident_count=20,
                deps=("attn_k", "attn_v", "inp_proj"),
            ),
            Matmul(
                "ffn_up_12288",
                1536,
                12288,
                "q4_0",
                resident_count=20,
                deps=("attn_k", "attn_v", "inp_proj"),
            ),
            Matmul(
                "ffn_down_12288",
                12288,
                1536,
                "q4_0",
                resident_count=20,
                deps=("ffn_gate_12288", "ffn_up_12288"),
            ),
            Matmul("attn_k", 1536, 512, "q4_0", resident_count=15),
            Matmul("attn_v", 1536, 512, "q4_0", resident_count=15),
            Matmul(
                "inp_gate",
                1536,
                256,
                "q4_0",
                resident_count=35,
                deps=("per_layer_model_proj",),
            ),
            Matmul(
                "inp_proj", 1536, 256, "q4_0", resident_count=35, deps=("inp_gate",)
            ),
            Matmul("per_layer_model_proj", 1536, 8960, "f16", resident_count=1),
            Matmul(
                "token_embd_head",
                1536,
                262144,
                "q6_k",
                resident_count=1,
                deps=("ffn_down_6144", "ffn_down_12288"),
            ),
        ),
        "Dense target; one 64-row tile is sufficient for Q4_0. One-layer deps: "
        "PLE->inp_gate->inp_proj, attention and inp_proj->FFN gate/up->down, "
        "head last; the attention output itself is not in the inventory.",
    ),
    Model(
        "gemma4_26b_a4b_q4_0",
        (
            Matmul("ffn_gate_up_exps", 2816, 1408, "q4_0", 128, 8),
            Matmul(
                "ffn_down_exps",
                704,
                2816,
                "q4_0",
                128,
                8,
                deps=("ffn_gate_up_exps",),
            ),
            Matmul("ffn_gate", 2816, 2112, "q4_0", resident_count=30),
            Matmul("ffn_up", 2816, 2112, "q4_0", resident_count=30),
            Matmul(
                "ffn_down",
                2112,
                2816,
                "q4_0",
                resident_count=30,
                deps=("ffn_gate", "ffn_up"),
            ),
            Matmul(
                "token_embd_head",
                2816,
                262144,
                "q6_k",
                resident_count=1,
                deps=("ffn_down_exps", "ffn_down"),
            ),
        ),
        "MoE target: 128 experts, 8 active; 704/2112 need 64-row tiles. Deps: "
        "expert gate/up->expert down, dense gate/up->dense down, head last. "
        "Attention and per-expert pipelining are not modeled.",
    ),
    Model(
        "qwen3.6_35b_a3b",
        (
            Matmul("ffn_gate_exps", 2048, 512, "q4_k", 256, 8),
            Matmul("ffn_up_exps", 2048, 512, "q4_k", 256, 8),
            Matmul("ffn_down_exps", 512, 2048, "q5_k", 256, 8),
            Matmul("token_embd_head", 2048, 262144, "q6_k", resident_count=1),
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

QUANT_BITS_PER_WEIGHT = {
    "q4_0": 4.5,
    "q8_0": 8.5,
    "q2_0": 2.25,
    "f16": 16.0,
    "q4_k": 4.5,
    "q5_k": 5.5,
    "q6_k": 6.5625,
}

# Transport sizes and one-token activation/output sizes. Keep these in sync
# with the fixed Design buffers in src/next/npu/design.py.
TOKEN_BYTES = 2
ACTIVATION_ELEMS = 512
INPUT_BCAST_WORDS = 256
INPUT_SPLIT_WORDS = 512
COMPUTE_SPLIT_WORDS = 2048
OUTPUT_WORDS = 256
RING_SLOTS = 2

# Active-group bandwidth on the next-design mmul harness. The 1/2/4/6 points
# are the design's measured curve; the top point is refit from single-wave
# probes on 2026-12-12 (0.66 to 20.7 MB, 5 rounds): t = 8.7 + 16.6*MB for the
# minimum and 20.2 + 16.8*MB for the average, so ~60 GB/s at eight groups.
# 3/5/7 are linear interpolations.
GROUP_GBPS = (0.0, 14.0, 27.0, 34.0, 41.0, 45.0, 49.0, 54.5, 60.0)
# Host-runner fixed costs calibrated from the 2026-12-14 steady tickets in
# tests/next/host/MEASUREMENTS.md: Q4_0 8x4 grows ~31.6 us per wave from 3 to
# 24 waves, and a whole ticket has a ~80 us host dispatch floor. The former
# wave floor / per-stream split is refit to match the 8x4 template
# (12 + 8 * 2.45 ~= 31.6 us).
# A narrow item cannot use the whole wave's aggregate bandwidth. Its share is
# blended between the bandwidth it would get alone and its group-proportional
# share. 0.3 fits the mixed-wave probes: f16 1x5 + q4 1x3 is 0.65 ms and a 1x1
# 10.6 MB band in a mixed wave is about 1.0 ms.
ITEM_FAIR_BLEND = 0.3
CALL_US = 80.0
COMPUTE_NS_PER_ROW = 0.08

# Interleaved one-boot probe (2026-12-12) over 64x16384-equivalent q4_0 waves,
# 5 rounds x 100 iterations, medians: one 1x8 wave 26.5 us, one 2x4 wave
# 38.2 us, eight 1x1 waves 39.3 us. The fit is a ~13 us wave floor, ~1.7 us
# per broadcast stream, and ~0.2 us per item.
# The wave floor is the single-wave intercept; back-to-back waves hide most of
# it, so the full-plan fits use the low end of the measured range.
WAVE_US = 12.0
STREAM_US = 2.45
ITEM_US = 0.2


def group_gbps(groups: int) -> float:
    """Aggregate transfer bandwidth for ``groups`` active groups."""
    if not 1 <= groups <= GROUPS:
        raise ValueError(f"groups={groups} is outside 1..{GROUPS}")
    return GROUP_GBPS[groups]


def ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def ring_pad(objects: int) -> int:
    """Objects needed to return a ring to slot 0 after ``objects`` turns."""
    return (-objects) % RING_SLOTS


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
        raise ValueError(f"grid {row_groups}x{col_groups} exceeds {GROUPS} groups")
    return GridShape(row_groups, col_groups, tile)


def grid_cost(
    matmul: Matmul,
    tile: TileShape,
    row_groups: int,
    col_groups: int,
) -> GridCost:
    """Cost one L x C grid for one copy of a matrix."""
    if tile.quant != matmul.quant:
        raise ValueError(f"{matmul.name}: tile quant {tile.quant} != {matmul.quant}")
    grid = grid_shape(row_groups, col_groups, tile)
    row_blocks = row_tiles(matmul.rows, grid.rows)
    col_blocks = col_tiles(matmul.cols, grid.cols)
    if col_blocks == 1:
        slice_cols = ceil_div(matmul.cols, col_groups * COMPUTES_PER_GROUP)
        slice_tiles = col_tiles(slice_cols, COLUMN_TILE)
        slice_tiles = min(slice_tiles, COMPUTE_COLUMNS // COLUMN_TILE)
        padded_cols = col_groups * COMPUTES_PER_GROUP * slice_tiles * COLUMN_TILE
    else:
        padded_cols = col_blocks * grid.cols
    return GridCost(
        matmul=matmul,
        grid=grid,
        row_blocks=row_blocks,
        col_blocks=col_blocks,
        padded_rows=row_blocks * grid.rows,
        padded_cols=padded_cols,
    )


def grid_candidates(matmul: Matmul, tile: TileShape) -> tuple[GridCost, ...]:
    """Enumerate all legal L x C grids for one matrix and tile."""
    candidates = []
    for row_groups in range(1, GROUPS + 1):
        for col_groups in range(1, GROUPS // row_groups + 1):
            candidates.append(grid_cost(matmul, tile, row_groups, col_groups))
    return tuple(candidates)


@dataclass(frozen=True)
class ScoreWeights:
    """Weights for the first simple grid score.

    TODO: replace these with measured costs. The current terms are normalized
    to roughly 0..1 so they can be compared without a cost model.
    """

    padding: float = 1.0
    work: float = 0.2
    idle: float = 0.2
    waves: float = 0.2


SCORE_WEIGHTS = ScoreWeights()


def grid_score(
    cost: GridCost, weights: ScoreWeights = SCORE_WEIGHTS, max_us: float = 1.0
) -> float:
    """Score a candidate; lower is better.

    The score combines padded weight fraction, the calibrated transfer and
    compute estimate normalized by the matrix's largest candidate, idle
    groups, and serial waves.
    """
    idle_fraction = (GROUPS - cost.active_groups) / GROUPS
    work_fraction = cost.estimated_us / max_us if max_us else 0.0
    wave_fraction = cost.serial_waves / cost.matmul.resident_count
    return (
        weights.padding * cost.padding_fraction
        + weights.work * work_fraction
        + weights.idle * idle_fraction
        + weights.waves * wave_fraction
    )


def top_grids(
    matmul: Matmul,
    weights: ScoreWeights = SCORE_WEIGHTS,
    limit: int = 3,
) -> tuple[GridCost, ...]:
    """Return the highest-scoring legal grids for one matrix."""
    if limit < 1:
        raise ValueError("limit must be positive")
    tiles = TILE_SHAPES.get(matmul.quant)
    if not tiles:
        raise ValueError(f"{matmul.name}: no tile shape for {matmul.quant}")
    candidates = [cost for tile in tiles for cost in grid_candidates(matmul, tile)]
    max_us = max(cost.estimated_us for cost in candidates)
    return tuple(
        sorted(
            candidates,
            key=lambda cost: (
                grid_score(cost, weights, max_us),
                cost.padding_fraction,
                cost.grids_per_copy,
                cost.serial_waves,
                -cost.active_groups,
            ),
        )[:limit]
    )


def select_grid(matmul: Matmul, weights: ScoreWeights = SCORE_WEIGHTS) -> GridCost:
    """Choose the best legal grid for one matrix with the simple score."""
    return top_grids(matmul, weights, 1)[0]


def select_model(model: Model, weights: ScoreWeights = SCORE_WEIGHTS):
    """Choose one grid per matrix; packing is a later step."""
    return tuple(select_grid(matmul, weights) for matmul in model.matmuls)


def train_of_waves(
    model: Model,
    waves: list[Wave],
    waves_per_train: int,
    select_edges: bool = True,
) -> tuple[int, ...]:
    """Return the train index of each wave.

    A train is a run of consecutive waves whose split values are all known at
    dispatch, so their weights can be packed into one buffer (one fill per group
    instead of one per wave).
    ``waves_per_train`` caps its length; zero means as long as the graph
    allows. A ``select`` dependency to a matrix already in the train ends it
    even when room remains: the next wave's split is not known until that
    producer's output reaches the host. A ``data`` dependency does not end the
    train because split-ahead orders the next broadcast behind the drain.
    ``select_edges`` is false where the graph is not modeled (resident scope).
    """
    by_name = {matmul.name: matmul for matmul in model.matmuls}
    train_of: list[int] = []
    train = 0
    train_start = 0
    members: set[str] = set()
    for index, wave in enumerate(waves):
        starts_train = bool(
            waves_per_train and index - train_start >= waves_per_train
        )
        if not starts_train and select_edges:
            selects = {
                dep.name
                for item in wave.items
                for dep in by_name[item.matmul.name].deps
                if dep.kind == "select"
            }
            starts_train = bool(selects & members)
        if starts_train:
            train += 1
            train_start = index
            members = set()
        train_of.append(train)
        members.update(item.matmul.name for item in wave.items)
    return tuple(train_of)


def pack_selected(
    model: Model,
    selected: tuple[GridCost, ...],
    scope: str = "active",
    waves_per_train: int = 0,
    fixed_cost: bool = True,
) -> Plan:
    """Greedily pack selected column-band units into 8-group waves.

    Each unit is one column band over all reduction rows with an L*C group cost.
    Packing uses only the group count; the plan runner owns the (L, C)
    placement onto the eight groups. A unit is only ready when every matrix in
    its ``deps`` has finished, and a wave never mixes a producer with its
    consumer. Dependencies apply to active scope; resident scope schedules every
    weight copy and does not model layer instances yet.

    ``waves_per_train`` caps a train: consecutive waves whose weight values are
    known at dispatch. Zero means as much of the plan as the graph allows; a
    ``select`` dependency always starts a new train.
    """
    if scope not in ("active", "resident"):
        raise ValueError(f"unknown scope: {scope}")
    if waves_per_train < 0:
        raise ValueError("waves_per_train must be non-negative")
    remaining = [
        [cost.grids_per_copy]
        * (
            cost.matmul.active_count
            if scope == "active"
            else cost.matmul.resident_count
        )
        for cost in selected
    ]
    deps = {cost.matmul.name: cost.matmul.deps for cost in selected}
    has_deps = any(deps.values())
    if has_deps and scope != "active":
        # Resident scope schedules every weight copy; layer instances and their
        # ordering are not modeled yet, so the graph does not apply.
        has_deps = False
    if has_deps:
        unknown = {
            dep.name
            for names in deps.values()
            for dep in names
            if dep.name not in deps
        }
        if unknown:
            raise ValueError(f"unknown dependencies: {sorted(unknown)}")
    done: set[str] = set()
    waves: list[Wave] = []

    while True:
        candidates = []
        blocked = []
        for matrix_index, cost in enumerate(selected):
            if all(units == 0 for units in remaining[matrix_index]):
                continue
            if has_deps and not all(
                dep.name in done for dep in cost.matmul.deps
            ):
                blocked.append(cost.matmul.name)
                continue
            active = [
                copy for copy, units in enumerate(remaining[matrix_index]) if units > 0
            ][: cost.matmul.active_count]
            for copy in active:
                unit_index = cost.grids_per_copy - remaining[matrix_index][copy]
                candidates.append((cost, matrix_index, copy, unit_index))
        if not candidates:
            if blocked:
                raise RuntimeError(
                    "dependency cycle or unscheduled prerequisites: "
                    + ", ".join(sorted(blocked))
                )
            break

        candidates.sort(
            key=lambda item: (-item[0].grid.groups, item[0].matmul.name, item[2])
        )
        free_groups = GROUPS
        chosen = []
        for cost, matrix_index, copy, unit_index in candidates:
            if cost.grid.groups > free_groups:
                continue
            chosen.append([cost, matrix_index, copy, unit_index])
            free_groups -= cost.grid.groups
            remaining[matrix_index][copy] -= 1

        if not chosen:
            raise RuntimeError("could not schedule any column band")

        # A copy may have several column bands. Fill leftover group
        # slots from any candidate that still fits, not just the copies already
        # chosen for this wave.
        progressed = True
        while progressed and free_groups > 0:
            progressed = False
            for cost, matrix_index, copy, _ in candidates:
                if remaining[matrix_index][copy] <= 0:
                    continue
                if cost.grid.groups > free_groups:
                    continue
                unit_index = cost.grids_per_copy - remaining[matrix_index][copy]
                chosen.append([cost, matrix_index, copy, unit_index])
                remaining[matrix_index][copy] -= 1
                free_groups -= cost.grid.groups
                progressed = True

        items = []
        for cost, matrix_index, copy, unit_index in chosen:
            bcast_bytes, split_bytes, output_bytes = transport_share(cost)
            items.append(
                PackedItem(
                    matmul=cost.matmul,
                    copy_index=copy,
                    unit_index=unit_index,
                    grid=cost.grid,
                    weight_bytes=cost.unit_weight_bytes,
                    bcast_bytes=bcast_bytes,
                    split_bytes=split_bytes,
                    output_bytes=output_bytes,
                    compute_us=cost.compute_us / cost.grids_per_copy,
                )
            )
        waves.append(Wave(tuple(items)))
        for matrix_index, cost in enumerate(selected):
            if all(units == 0 for units in remaining[matrix_index]):
                done.add(cost.matmul.name)

    used_slots = sum(wave.groups_used for wave in waves)
    idle_slots = sum(wave.idle_groups for wave in waves)
    useful_bytes = sum(
        round(cost.useful_weight_elems * QUANT_BITS_PER_WEIGHT[cost.matmul.quant] / 8)
        * cost.matmul.resident_count
        for cost in selected
    )
    padded_bytes = sum(
        round(cost.padded_weight_elems * QUANT_BITS_PER_WEIGHT[cost.matmul.quant] / 8)
        * cost.matmul.resident_count
        for cost in selected
    )
    weight_bytes = sum(wave.weight_bytes for wave in waves)
    bcast_bytes = sum(wave.bcast_bytes for wave in waves)
    split_bytes = sum(wave.split_bytes for wave in waves)
    output_bytes = sum(wave.output_bytes for wave in waves)
    transport_bytes = bcast_bytes + split_bytes + output_bytes
    transport_us = [wave.transfer_us for wave in waves]
    transfer_us = sum(transport_us)
    compute_us = sum(wave.compute_us for wave in waves)
    fixed_us = sum(wave.fixed_us for wave in waves) if fixed_cost else 0.0
    wave_us = sum(
        max(bus, wave.compute_us) + (wave.fixed_us if fixed_cost else 0.0)
        for bus, wave in zip(transport_us, waves)
    )
    train_of = train_of_waves(model, waves, waves_per_train, has_deps)
    trains = len(set(train_of))
    dispatch_us = CALL_US * trains
    metrics = PlanMetrics(
        useful_weight_bytes=useful_bytes,
        padded_weight_bytes=padded_bytes,
        useful_weight_elems=sum(
            cost.useful_weight_elems * cost.matmul.resident_count for cost in selected
        ),
        padded_weight_elems=sum(
            cost.padded_weight_elems * cost.matmul.resident_count for cost in selected
        ),
        grid_units=sum(
            cost.grids_per_copy
            * (
                cost.matmul.active_count
                if scope == "active"
                else cost.matmul.resident_count
            )
            for cost in selected
        ),
        compute_tiles_used=used_slots * COMPUTES_PER_GROUP,
        active_groups=max((wave.groups_used for wave in waves), default=0),
        idle_groups=idle_slots,
        idle_compute_tiles=idle_slots * COMPUTES_PER_GROUP,
        row_padding=sum(
            cost.row_padding * cost.matmul.resident_count for cost in selected
        ),
        col_padding=sum(
            cost.col_padding * cost.matmul.resident_count for cost in selected
        ),
        concurrent_chains=max((wave.chains for wave in waves), default=0),
        serial_waves=len(waves),
        trains=trains,
        bandwidth_gbps=(transport_bytes / (transfer_us * 1e3) if transfer_us else 0.0),
        weight_bytes=weight_bytes,
        bcast_bytes=bcast_bytes,
        split_bytes=split_bytes,
        output_bytes=output_bytes,
        transport_bytes=transport_bytes,
        buffer_padding_bytes=max(0, split_bytes - weight_bytes),
        transfer_us=transfer_us,
        compute_us=compute_us,
        fixed_us=fixed_us,
        dispatch_us=dispatch_us,
        estimated_us=wave_us + dispatch_us,
    )
    plan = Plan(
        model=model,
        algorithm="pack",
        scope=scope,
        selected=selected,
        assignments=[Assignment(cost.matmul, cost.grid, 0) for cost in selected],
        waves=waves,
        train_of=train_of,
        metrics=metrics,
    )
    if has_deps:
        errors = check_dependencies(plan)
        if errors:
            raise ValueError("dependency check failed: " + "; ".join(errors))
    return plan


def check_dependencies(plan: Plan) -> list[str]:
    """Return violations of the model's producer/consumer edges in a plan."""
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    for index, wave in enumerate(plan.waves):
        for item in wave.items:
            name = item.matmul.name
            first.setdefault(name, index)
            last[name] = index
    by_name = {matmul.name: matmul for matmul in plan.model.matmuls}
    errors = []
    for name, start in first.items():
        for dep in by_name[name].deps:
            if dep.name not in first:
                errors.append(f"{name}: dependency {dep.name} is not scheduled")
            elif last[dep.name] >= start:
                errors.append(
                    f"{name}: starts at wave {start} but "
                    f"{dep.name} ends at wave {last[dep.name]}"
                )
    return errors


def pack_model(
    model: Model,
    weights: ScoreWeights = SCORE_WEIGHTS,
    scope: str = "active",
    waves_per_train: int = 0,
    fixed_cost: bool = True,
) -> Plan:
    """Select one grid per matrix, then pack it."""
    return pack_selected(
        model,
        select_model(model, weights),
        scope,
        waves_per_train,
        fixed_cost,
    )


def plan_joint(
    model: Model,
    weights: ScoreWeights = SCORE_WEIGHTS,
    scope: str = "active",
    top_k: int = 10,
    passes: int = 2,
    waves_per_train: int = 0,
    fixed_cost: bool = True,
) -> Plan:
    """Coordinate-descend over the top grid candidates per matrix.

    This keeps the packing cost model in the loop: each matrix tries its top
    candidates while the others stay fixed, and the best estimated-time plan
    wins.
    """
    candidates = [top_grids(matmul, weights, top_k) for matmul in model.matmuls]
    chosen = [options[0] for options in candidates]
    best = pack_selected(
        model, tuple(chosen), scope, waves_per_train, fixed_cost
    )
    for _ in range(passes):
        improved = False
        for index, options in enumerate(candidates):
            base = chosen[index]
            for candidate in options:
                if candidate == base:
                    continue
                trial = list(chosen)
                trial[index] = candidate
                plan = pack_selected(
                    model, tuple(trial), scope, waves_per_train, fixed_cost
                )
                if plan.metrics.estimated_us < best.metrics.estimated_us:
                    best = plan
                    chosen = trial
                    improved = True
        if not improved:
            break
    best.algorithm = "joint"
    return best


def print_packing(
    model: Model,
    weights: ScoreWeights = SCORE_WEIGHTS,
    scope: str = "active",
    joint: bool = False,
    top_k: int = 10,
    waves_per_train: int = 0,
    algorithm: str = "online",
    fixed_cost: bool = True,
) -> None:
    """Print the selected grids and the resulting wave summary."""
    if algorithm == "optimal":
        plan = plan_optimal(model, weights, scope, waves_per_train, fixed_cost)
    elif joint:
        plan = plan_joint(
            model,
            weights,
            scope,
            top_k,
            waves_per_train=waves_per_train,
            fixed_cost=fixed_cost,
        )
    else:
        plan = plan_online(model, weights, scope, waves_per_train, fixed_cost)
    print_selected(model, plan.selected)
    m = plan.metrics
    print(f"\npacking: {model.name} scope={plan.scope} algorithm={plan.algorithm}")
    edges = [
        (matmul.name, dep) for matmul in model.matmuls for dep in matmul.deps
    ]
    if edges:
        selects = sum(1 for _, dep in edges if dep.kind == "select")
        state = "check=ok" if plan.scope == "active" else "ignored for resident scope"
        print(
            f"  dependencies: {len(edges)} edges ({selects} select), {state}"
        )
    print(
        f"  waves={m.serial_waves} trains={m.trains} units={m.grid_units} "
        f"streams={sum(wave.streams for wave in plan.waves)} "
        f"used_group_slots={m.compute_tiles_used // COMPUTES_PER_GROUP} "
        f"idle_group_slots={m.idle_groups} "
        f"idle_tiles={m.idle_compute_tiles}"
    )
    print(
        f"  max_active_groups={m.active_groups} "
        f"max_concurrent_chains={m.concurrent_chains} "
        f"row_padding={m.row_padding} col_padding={m.col_padding}"
    )
    padding_pct = 100 * (1 - m.useful_weight_bytes / m.padded_weight_bytes)
    print(
        f"  resident={m.padded_weight_bytes / 1e6:.1f} MB "
        f"padding={padding_pct:.2f}% "
        f"scheduled_weights={m.weight_bytes / 1e6:.1f} MB"
    )
    print(
        f"  transport={m.transport_bytes / 1e6:.1f} MB "
        f"(bcast={m.bcast_bytes / 1e6:.1f}, "
        f"split={m.split_bytes / 1e6:.1f}, "
        f"output={m.output_bytes / 1e6:.1f}) "
        f"buffer_pad={m.buffer_padding_bytes / 1e6:.1f} MB"
    )
    print(
        f"  transfer={m.transfer_us / 1e3:.2f} ms "
        f"compute={m.compute_us / 1e3:.2f} ms "
        f"fixed={m.fixed_us / 1e3:.2f} ms "
        f"dispatch={m.dispatch_us / 1e3:.2f} ms "
        f"estimate={m.estimated_us / 1e3:.2f} ms"
    )
    for index, wave in enumerate(plan.waves[:4]):
        names = ", ".join(
            f"{item.matmul.name}[{item.copy_index}]" for item in wave.items
        )
        print(
            f"  wave {index}: groups={wave.groups_used} "
            f"idle={wave.idle_groups} "
            f"chains={wave.chains} {names}"
        )
    if len(plan.waves) > 4:
        print(f"  ... {len(plan.waves) - 4} more waves")


def print_selected(
    model: Model,
    selected: tuple[GridCost, ...] | None = None,
    weights: ScoreWeights = SCORE_WEIGHTS,
) -> None:
    """Print the per-matrix selection."""
    if selected is None:
        selected = select_model(model, weights)
    print(f"\nselected grids: {model.name}")
    print(
        "  matrix                   prows   pcols   L  C  groups  bc  chains "
        " est_w   bands  pad"
    )
    for cost in selected:
        print(
            f"  {cost.matmul.name:24s} {cost.padded_rows:7d} "
            f"{cost.padded_cols:7d} {cost.grid.row_groups:3d} "
            f"{cost.grid.col_groups:2d} {cost.active_groups:6d} "
            f"{'all' if cost.bcast_all else 'grp':>3s} "
            f"{cost.chains:6d} {cost.serial_waves:7d} "
            f"{cost.grids_per_copy:6d} {cost.padding_fraction:5.2f}"
        )


def print_grid_candidates(model: Model) -> None:
    """Print the candidate grid table for a model."""
    for matmul in model.matmuls:
        tiles = TILE_SHAPES.get(matmul.quant)
        if tiles is None:
            print(f"{matmul.name}: no tile shape for {matmul.quant}")
            continue
        print(f"\n{matmul.name} ({matmul.rows}x{matmul.cols} {matmul.quant})")
        print("  L  C  groups    rows    cols   rpad   cpad  chains  bands")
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


def _plan_key(plan: Plan) -> tuple:
    m = plan.metrics
    return (
        m.estimated_us,
        m.padded_weight_bytes,
        m.serial_waves,
        m.idle_groups,
    )


def _descend(
    model: Model,
    candidates: tuple[tuple[GridCost, ...], ...],
    chosen: tuple[GridCost, ...],
    scope: str,
    waves_per_train: int,
    fixed_cost: bool = True,
) -> Plan:
    """Exhaustive coordinate descent over every grid candidate."""
    best = pack_selected(model, chosen, scope, waves_per_train, fixed_cost)
    while True:
        improved = False
        for index, options in enumerate(candidates):
            current = chosen[index]
            for candidate in options:
                if candidate == current:
                    continue
                trial = list(chosen)
                trial[index] = candidate
                plan = pack_selected(
                    model, tuple(trial), scope, waves_per_train, fixed_cost
                )
                if _plan_key(plan) < _plan_key(best):
                    best = plan
                    chosen = tuple(trial)
                    improved = True
        if not improved:
            break
    return best


def plan_online(
    model: Model,
    weights: ScoreWeights = SCORE_WEIGHTS,
    scope: str = "active",
    waves_per_train: int = 0,
    fixed_cost: bool = True,
) -> Plan:
    """Fast planner: score one grid per matrix, then pack it."""
    plan = pack_model(model, weights, scope, waves_per_train, fixed_cost)
    plan.algorithm = "online"
    return plan


def plan_optimal(
    model: Model,
    weights: ScoreWeights = SCORE_WEIGHTS,
    scope: str = "active",
    waves_per_train: int = 0,
    fixed_cost: bool = True,
) -> Plan:
    """Exhaustive planner over every legal grid candidate.

    It starts from several seeds (the score choice, minimum transfer,
    minimum padding and minimum estimate) and coordinate-descends over the
    full candidate set with the packed estimate as the objective. Build time
    is deliberately not constrained.
    """
    candidates = []
    for matmul in model.matmuls:
        options = tuple(
            cost
            for tile in TILE_SHAPES.get(matmul.quant, ())
            for cost in grid_candidates(matmul, tile)
        )
        if not options:
            raise ValueError(f"{matmul.name}: no tile shape for {matmul.quant}")
        candidates.append(options)
    candidates = tuple(candidates)

    seeds = [tuple(select_model(model, weights))]
    seeds.append(
        tuple(min(options, key=lambda c: c.estimated_us) for options in candidates)
    )
    seeds.append(
        tuple(
            min(options, key=lambda c: c.transport_bytes_per_copy)
            for options in candidates
        )
    )
    seeds.append(
        tuple(min(options, key=lambda c: c.padding_fraction) for options in candidates)
    )

    best = None
    for seed in seeds:
        plan = _descend(
            model, candidates, seed, scope, waves_per_train, fixed_cost
        )
        if best is None or _plan_key(plan) < _plan_key(best):
            best = plan
    assert best is not None
    best.algorithm = "optimal"
    return best


def evaluate(plan: Plan) -> PlanMetrics:
    """Return the padding, occupancy and estimate metrics of a plan."""
    return plan.metrics


def print_model(model: Model) -> None:
    """Print the raw inventory before planning."""
    print(f"{model.name}: {model.notes}")
    for matmul in model.matmuls:
        print(
            f"  {matmul.name:24s} rows={matmul.rows:6d} "
            f"cols={matmul.cols:7d} {matmul.quant:6s} "
            f"resident={matmul.resident_count:4d} "
            f"active={matmul.active_count}"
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
        help="print one model's inventory",
    )
    parser.add_argument(
        "--grids",
        action="store_true",
        help="print candidate grid costs for the selected model",
    )
    parser.add_argument(
        "--select",
        action="store_true",
        help="select one grid per matrix with the simple score",
    )
    parser.add_argument(
        "--pack",
        action="store_true",
        help="build and print the packed plan",
    )
    parser.add_argument(
        "--scope",
        choices=("active", "resident"),
        default="active",
        help="schedule active copies or every resident copy",
    )
    parser.add_argument(
        "--joint",
        action="store_true",
        help="coordinate-descend over the top grid candidates",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="candidate grids per matrix for --joint (default: 10)",
    )
    parser.add_argument(
        "--waves-per-train",
        type=int,
        default=0,
        help=(
            "waves grouped into one train (control program); 0 means as many "
            "as the graph allows, and a select dependency always starts a new "
            "train (default: 0)"
        ),
    )
    parser.add_argument(
        "--algorithm",
        choices=("online", "optimal"),
        default="online",
        help=(
            "online scores one grid per matrix and packs it; optimal runs "
            "an exhaustive coordinate search over all grid candidates"
        ),
    )
    parser.add_argument(
        "--fixed-cost",
        choices=("on", "off"),
        default="on",
        help=(
            "include the measured wave floor, broadcast-stream and per-item "
            "costs (default: on)"
        ),
    )
    args = parser.parse_args(argv)

    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.waves_per_train < 0:
        parser.error("--waves-per-train must be non-negative")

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
    if args.select and not args.pack:
        print_selected(model)
    if args.pack:
        print_packing(
            model,
            scope=args.scope,
            joint=args.joint,
            top_k=args.top_k,
            waves_per_train=args.waves_per_train,
            algorithm=args.algorithm,
            fixed_cost=args.fixed_cost == "on",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
