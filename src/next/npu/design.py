"""A fixed NPU design for streaming compute workloads."""

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import numpy as np
from ml_dtypes import bfloat16
from aie.dialects._aie_enum_gen import AIETileType, DMAChannelDir
from aie.ir import Module
from aie.iron import (
    Acquire,
    Bd,
    Buffer,
    CascadeFlow,
    DmaChannel,
    Flow,
    Lock,
    Program,
    Release,
    Runtime,
    TileDma,
    Worker,
)
from aie.iron.device import NPU2, Device, Tile
from dynamic_dma import DynamicReceive
from pinned import PinnedShimStream, make_pinned_routing

WORD_BYTES = 4

# Fixed two-slot rings so DMA transfers overlap with processing.
RING_SLOTS = 2

# Packet IDs for the pinned broadcast routes.
BCAST_PACKET_ID = 0
BCAST_ALL_PACKET_ID = 1
BCAST_CTRL_PACKET_ID = 2
BCAST_ALL_CTRL_PACKET_ID = 3


class _DeviceGroupTiles(NamedTuple):
    st: Tile
    mt: Tile
    cts: tuple[Tile, ...]


type _Tiles = tuple[_DeviceGroupTiles, ...]


class _GroupFlows(NamedTuple):
    input_split_st_mt: Flow
    input_split_mt_cts: tuple[Flow, ...]
    output_cts_mt: tuple[Flow, ...]
    output_mt_st: Flow


class _Flows(NamedTuple):
    groups: tuple[_GroupFlows, ...]


class Slot(NamedTuple):
    buf: Buffer
    prod: Lock
    cons: Lock


type Ring = tuple[Slot, ...]


class _MemTileRings(NamedTuple):
    input_bcast: Ring
    input_split: Ring
    output: Ring


class _ComputeTileRings(NamedTuple):
    input_bcast: Ring
    output: Ring


@dataclass(frozen=True)
class DesignConfig:
    groups: int = 8
    computes_per_group: int = 4

    input_bcast_bytes: int = 1 * 1024
    input_split_bytes: int = 4 * 1024
    compute_split_bytes: int = 0
    output_bytes: int = 1 * 1024
    accum_bytes: int = 0
    config_bytes: int = 0
    attn_scratch_bytes: int = 0
    overlay_ready: bool = False

    def __post_init__(self):
        if self.groups < 1:
            raise ValueError(f"groups={self.groups} must be positive")
        if self.computes_per_group < 1:
            raise ValueError(
                f"computes_per_group={self.computes_per_group} must be positive"
            )
        for name in (
            "input_bcast_bytes",
            "input_split_bytes",
            "output_bytes",
        ):
            self._assert_positive_multiple(name, 64)
        for name in (
            "accum_bytes",
            "config_bytes",
            "compute_split_bytes",
            "attn_scratch_bytes",
        ):
            value = getattr(self, name)
            if value < 0 or value % 64:
                raise ValueError(f"{name}={value} must be zero or a multiple of 64")

    def _assert_positive_multiple(self, name: str, align: int):
        value = getattr(self, name)
        if value < 1:
            raise ValueError(f"{name}={value} must be positive")
        if value % align:
            raise ValueError(f"{name}={value} must be a multiple of {align}")

    @property
    def input_bcast_words(self) -> int:
        return self.input_bcast_bytes // WORD_BYTES

    @property
    def input_split_words(self) -> int:
        return self.input_split_bytes // WORD_BYTES

    @property
    def compute_split_words(self) -> int:
        return (self.compute_split_bytes or self.input_split_bytes) // WORD_BYTES

    @property
    def output_words(self) -> int:
        return self.output_bytes // WORD_BYTES


class PinnedGroupStreams(NamedTuple):
    input_bcast: PinnedShimStream
    control_bcast: PinnedShimStream


class PinnedGlobalStreams(NamedTuple):
    input_bcast: PinnedShimStream
    control_broadcast_all: PinnedShimStream


class ControlContextGroup(NamedTuple):
    input_bcast: PinnedShimStream
    control_bcast: PinnedShimStream
    input_split: Flow
    output: Flow


class ControlContext(NamedTuple):
    groups: tuple[ControlContextGroup, ...]
    broadcast_all: PinnedShimStream
    control_broadcast_all: PinnedShimStream


class ComputeContext(NamedTuple):
    input_bcast: Ring
    output: Ring
    accum: Buffer | None
    config: Buffer | None
    attn_scratch: Buffer | None = None
    overlay_gate: Lock | None = None


def _make_pinned_streams(config: DesignConfig):
    def alloc(g: int) -> str:
        return f"g{g}_bcast_src"

    groups = tuple(
        PinnedGroupStreams(
            input_bcast=PinnedShimStream(alloc(g), BCAST_PACKET_ID),
            control_bcast=PinnedShimStream(alloc(g), BCAST_CTRL_PACKET_ID),
        )
        for g in range(config.groups)
    )
    group0_alloc = groups[0].input_bcast.alloc
    global_streams = PinnedGlobalStreams(
        input_bcast=PinnedShimStream(group0_alloc, BCAST_ALL_PACKET_ID),
        control_broadcast_all=PinnedShimStream(group0_alloc, BCAST_ALL_CTRL_PACKET_ID),
    )
    return groups, global_streams


class Design:
    config: DesignConfig

    def __init__(self, config: DesignConfig):
        self.config = config
        self._device = NPU2()

        if self.config.groups > self._device.cols:
            raise ValueError(
                f"config.groups={config.groups} "
                + f"exceeds the device limit of {self._device.cols}"
            )
        if self.config.computes_per_group > len(self._device.core_rows):
            raise ValueError(
                f"config.computes_per_group={config.computes_per_group} "
                + f"exceeds the device limit of {len(self._device.core_rows)}"
            )

        self._tiles = _make_tiles(self._device, config)
        self._flows = _make_flows(self._tiles)

        self._mt_rings = [
            _make_mt_rings(f"g{g}_mt", self._tiles[g].mt, config)
            for g in range(self.config.groups)
        ]
        self._ct_rings = [
            [
                _make_ct_rings(f"g{g}_ct{c}", self._tiles[g].cts[c], config)
                for c in range(self.config.computes_per_group)
            ]
            for g in range(self.config.groups)
        ]
        self._ct_receives = [
            [
                DynamicReceive(
                    f"g{g}_ct{c}_split",
                    self._tiles[g].cts[c],
                    config.compute_split_words,
                    channel=self._flows.groups[g]
                    .input_split_mt_cts[c]
                    .endpoint(self._tiles[g].cts[c]),
                )
                for c in range(self.config.computes_per_group)
            ]
            for g in range(self.config.groups)
        ]
        self._ct_accums = [
            [
                _make_accum(f"g{g}_ct{c}_accum", self._tiles[g].cts[c], config)
                if config.accum_bytes
                else None
                for c in range(self.config.computes_per_group)
            ]
            for g in range(self.config.groups)
        ]
        self._ct_configs = [
            [
                _make_config(f"g{g}_ct{c}_config", self._tiles[g].cts[c], config)
                if config.config_bytes
                else None
                for c in range(self.config.computes_per_group)
            ]
            for g in range(self.config.groups)
        ]
        self._ct_attn = [
            [
                _make_attn_scratch(f"g{g}_ct{c}", self._tiles[g].cts[c], config)
                for c in range(self.config.computes_per_group)
            ]
            for g in range(self.config.groups)
        ]
        self._ct_overlay = [
            [
                Lock(
                    tile=self._tiles[g].cts[c],
                    lock_id=12,
                    init=0,
                    name=f"g{g}_ct{c}_overlay_gate",
                )
                if config.overlay_ready
                else None
                for c in range(self.config.computes_per_group)
            ]
            for g in range(self.config.groups)
        ]

    def build(self, control_fn, control_args, compute_fn, compute_args) -> Module:
        """Build the fixed design with ``compute_fn`` shared by every group."""
        group_streams, global_streams = _make_pinned_streams(self.config)
        routing = make_pinned_routing(self._tiles, group_streams, global_streams)
        control_ctx = ControlContext(
            groups=tuple(
                ControlContextGroup(
                    input_bcast=streams.input_bcast,
                    control_bcast=streams.control_bcast,
                    input_split=flow.input_split_st_mt,
                    output=flow.output_mt_st,
                )
                for streams, flow in zip(group_streams, self._flows.groups)
            ),
            broadcast_all=global_streams.input_bcast,
            control_broadcast_all=global_streams.control_broadcast_all,
        )

        rt = Runtime(control_fn, [control_ctx, *control_args])

        for group_flows in self._flows.groups:
            rt.add_flow(group_flows.input_split_st_mt)
            for flow in group_flows.input_split_mt_cts:
                rt.add_flow(flow)
            for flow in group_flows.output_cts_mt:
                rt.add_flow(flow)
            rt.add_flow(group_flows.output_mt_st)

        for g in range(self.config.groups):
            rt.add_tile_dma(
                _make_mt_dma(
                    self.config,
                    self._tiles[g].mt,
                    self._flows.groups[g],
                    self._mt_rings[g],
                )
            )
            for c in range(self.config.computes_per_group):
                rt.add_tile_dma(
                    _make_ct_dma(
                        self._tiles[g].cts[c],
                        self._flows.groups[g],
                        self._ct_rings[g][c],
                        self._ct_receives[g][c],
                        c,
                    )
                )

        def compute_body(*args, _compute, _receive, _nargs):
            # The routing object and the receive's device args ride after the
            # compute args so IRON resolves them at device scope; the body
            # itself ignores them and uses the receive object.
            return _compute(args[0], _receive, *args[1 : 1 + _nargs])

        workers = []
        for g in range(self.config.groups):
            for c, (ct, rings) in enumerate(zip(self._tiles[g].cts, self._ct_rings[g])):
                attn = self._ct_attn[g][c]
                workers.append(
                    Worker(
                        partial(
                            compute_body,
                            _compute=compute_fn,
                            _receive=self._ct_receives[g][c],
                            _nargs=len(compute_args),
                        ),
                        [
                            ComputeContext(
                                input_bcast=rings.input_bcast,
                                output=rings.output,
                                accum=self._ct_accums[g][c],
                                config=self._ct_configs[g][c],
                                attn_scratch=attn,
                                overlay_gate=self._ct_overlay[g][c],
                            ),
                            *compute_args,
                            routing,
                            *self._ct_receives[g][c].device_args(),
                        ],
                        tile=ct,
                        stack_size=8192,
                    )
                )

        # Cascade chains run east across groups, one chain per compute index.
        for g in range(self.config.groups - 1):
            for c in range(self.config.computes_per_group):
                CascadeFlow(
                    workers[g * self.config.computes_per_group + c],
                    workers[(g + 1) * self.config.computes_per_group + c],
                )

        return Program(self._device, rt, workers).resolve_program()


def _make_tiles(device: Device, config: DesignConfig) -> _Tiles:
    shim_tile_row = 0
    mem_tile_row = 1
    return tuple(
        _DeviceGroupTiles(
            st=Tile(col=col, row=shim_tile_row, tile_type=AIETileType.ShimNOCTile),
            mt=Tile(col=col, row=mem_tile_row, tile_type=AIETileType.MemTile),
            cts=tuple(
                Tile(col=col, row=row, tile_type=AIETileType.CoreTile)
                for row in device.core_rows[: config.computes_per_group]
            ),
        )
        for col in range(config.groups)
    )


def _make_group_flows(g: int, tiles: _DeviceGroupTiles) -> _GroupFlows:
    prefix = f"g{g}"
    return _GroupFlows(
        input_split_st_mt=Flow(tiles.st, tiles.mt, name=f"{prefix}_input_split_st_mt"),
        input_split_mt_cts=tuple(
            Flow(
                tiles.mt,
                ct,
                dst_channel=1,
                name=f"{prefix}_input_split_mt_ct{c}",
            )
            for c, ct in enumerate(tiles.cts)
        ),
        output_cts_mt=tuple(
            Flow(ct, tiles.mt, name=f"{prefix}_output_ct{c}_mt")
            for c, ct in enumerate(tiles.cts)
        ),
        output_mt_st=Flow(tiles.mt, tiles.st, name=f"{prefix}_output_mt_st"),
    )


def _make_flows(tiles: _Tiles) -> _Flows:
    return _Flows(
        groups=tuple(
            _make_group_flows(g, group_tiles) for g, group_tiles in enumerate(tiles)
        )
    )


def _make_ring(name: str, tile: Tile, slots: int, words: int) -> Ring:
    return tuple(
        Slot(
            buf=Buffer(
                type=np.ndarray[(words,), np.dtype[np.int32]],
                tile=tile,
                name=f"{name}_buf{i}",
            ),
            prod=Lock(tile=tile, init=1, name=f"{name}_prod{i}"),
            cons=Lock(tile=tile, init=0, name=f"{name}_cons{i}"),
        )
        for i in range(slots)
    )


def _make_mt_rings(name: str, tile: Tile, config: DesignConfig) -> _MemTileRings:
    return _MemTileRings(
        # Broadcast is one object per turn, fanned out by the switchbox. The
        # split and output rings stage one object per compute per turn.
        input_bcast=_make_ring(
            f"{name}_input_bcast",
            tile,
            RING_SLOTS,
            config.input_bcast_words,
        ),
        input_split=_make_ring(
            f"{name}_input_split",
            tile,
            RING_SLOTS * config.computes_per_group,
            config.input_split_words,
        ),
        output=_make_ring(
            f"{name}_output",
            tile,
            RING_SLOTS * config.computes_per_group,
            config.output_words,
        ),
    )


def _make_ct_rings(name: str, tile: Tile, config: DesignConfig) -> _ComputeTileRings:
    return _ComputeTileRings(
        input_bcast=_make_ring(
            f"{name}_input_bcast", tile, RING_SLOTS, config.input_bcast_words
        ),
        output=_make_ring(
            f"{name}_output", tile, RING_SLOTS, config.output_words
        ),
    )


def _make_accum(name: str, tile: Tile, config: DesignConfig) -> Buffer:
    return Buffer(
        type=np.ndarray[(config.accum_bytes // 4,), np.dtype[np.float32]],
        tile=tile,
        name=name,
    )


def _make_config(name: str, tile: Tile, config: DesignConfig) -> Buffer:
    return Buffer(
        type=np.ndarray[(config.config_bytes // 4,), np.dtype[np.int32]],
        tile=tile,
        name=name,
    )


def _make_attn_scratch(name: str, tile: Tile, config: DesignConfig):
    if not config.attn_scratch_bytes:
        return None
    return Buffer(
        type=np.ndarray[
            (config.attn_scratch_bytes // 2,), np.dtype[bfloat16]
        ],
        tile=tile,
        name=f"{name}_attn_scratch",
    )


def _make_bd_fill(slot: Slot) -> Bd:
    return Bd(
        buffer=slot.buf,
        acquires=[Acquire(slot.prod)],
        releases=[Release(slot.cons)],
    )


def _make_bd_drain(slot: Slot) -> Bd:
    return Bd(
        buffer=slot.buf,
        acquires=[Acquire(slot.cons)],
        releases=[Release(slot.prod)],
    )


def _make_mt_dma(
    config: DesignConfig, tile: Tile, flows: _GroupFlows, rings: _MemTileRings
) -> TileDma:
    return TileDma(
        tile,
        channels=[
            # Per-group and global data broadcasts arrive as packet streams
            # from the shim, are staged in the MemTile bcast ring, then go to
            # the compute tiles on the circuit-switched data lane.
            DmaChannel(
                direction=DMAChannelDir.S2MM,
                channel=0,
                bds=[_make_bd_fill(slot) for slot in rings.input_bcast],
            ),
            DmaChannel(
                direction=DMAChannelDir.MM2S,
                channel=0,
                bds=[_make_bd_drain(slot) for slot in rings.input_bcast],
            ),
            DmaChannel(
                direction=DMAChannelDir.S2MM,
                channel=flows.input_split_st_mt.endpoint(tile),
                bds=[_make_bd_fill(slot) for slot in rings.input_split],
            ),
            *[
                DmaChannel(
                    direction=DMAChannelDir.MM2S,
                    channel=flow.endpoint(tile),
                    bds=[
                        _make_bd_drain(slot)
                        for slot in rings.input_split[i :: config.computes_per_group]
                    ],
                )
                for i, flow in enumerate(flows.input_split_mt_cts)
            ],
            *[
                DmaChannel(
                    direction=DMAChannelDir.S2MM,
                    channel=flow.endpoint(tile),
                    bds=[
                        _make_bd_fill(slot)
                        for slot in rings.output[i :: config.computes_per_group]
                    ],
                )
                for i, flow in enumerate(flows.output_cts_mt)
            ],
            DmaChannel(
                direction=DMAChannelDir.MM2S,
                channel=flows.output_mt_st.endpoint(tile),
                bds=[_make_bd_drain(slot) for slot in rings.output],
            ),
        ],
    )


def _make_ct_dma(
    tile: Tile,
    flows: _GroupFlows,
    rings: _ComputeTileRings,
    receive: DynamicReceive,
    compute_index: int,
) -> TileDma:
    return TileDma(
        tile,
        channels=[
            DmaChannel(
                direction=DMAChannelDir.S2MM,
                channel=0,
                bds=[_make_bd_fill(slot) for slot in rings.input_bcast],
            ),
            receive.channel,
            DmaChannel(
                direction=DMAChannelDir.MM2S,
                channel=flows.output_cts_mt[compute_index].endpoint(tile),
                bds=[_make_bd_drain(slot) for slot in rings.output],
            ),
        ],
    )
