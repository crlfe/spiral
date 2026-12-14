"""Pinned switchbox and low-level shim routing for the fixed design."""

from __future__ import annotations

from collections.abc import Sequence

from aie import ir
from aie.dialects._aie_enum_gen import DMAChannelDir, WireBundle
from aie.dialects.aie import (
    EndOp,
    amsel,
    connect,
    masterset,
    packet_rules,
    rule,
    shim_dma_allocation,
    shim_mux,
    switchbox,
)
from aie.iron.device import Tile
from aie.iron.runtime.dmatask import emit_shim_transfer


def _parity_bit(word: int) -> int:
    return 1 if (word & 0x7FFFFFFF).bit_count() % 2 == 0 else 0


def _stream_header(packet_id: int, packet_type: int = 0) -> int:
    word = ((packet_type & 0x7) << 12) | (packet_id & 0xFF)
    return word | (_parity_bit(word) << 31)


def _control_header(address: int, opcode: int, stream_id: int, beats: int) -> int:
    word = (
        ((stream_id & 0xFF) << 24)
        | ((opcode & 0x3) << 22)
        | ((beats & 0x3) << 20)
        | (address & 0xFFFFF)
    )
    return word | (_parity_bit(word) << 31)


def encode_control_packet(
    packet_id: int,
    address: int,
    data: Sequence[int],
    *,
    opcode: int = 0,
    stream_id: int = 0,
) -> list[int]:
    """Encode one TileControl packet with its routing stream header.

    Returns ``[stream_header, control_header, *data]``. Concatenate several
    packets and send them with ``PinnedShimStream.fill_raw``; the switchbox
    routes the BD from its first stream header.

    Args:
        packet_id: 5-bit routing id of the pinned control stream.
        address: 20-bit tile-relative destination address.
        data: 1 to 4 payload words. The encoded beat count is
            ``len(data) - 1``.
        opcode: 2-bit TileControl opcode; 0 is the write path.
        stream_id: 8-bit control stream id carried in the control header.

    Returns:
        The packet words, ready to append to a raw stream.

    Raises:
        ValueError: If ``packet_id`` or ``address`` is out of range, or if
            ``data`` is empty or longer than four words.
    """
    if not 0 <= packet_id <= 0x1F:
        raise ValueError(f"packet_id out of range: {packet_id}")
    if not 0 <= address <= 0xFFFFF:
        raise ValueError(f"control packet address out of range: {address:#x}")
    if not 1 <= len(data) <= 4:
        raise ValueError(f"control packet data must have 1-4 words, got {len(data)}")
    return [
        _stream_header(packet_id),
        _control_header(address, opcode, stream_id, len(data) - 1),
        *(int(word) for word in data),
    ]


class PinnedShimStream:
    """A low-level shim fill on a manually routed packet stream."""

    def __init__(self, alloc: str, packet_id: int):
        self._alloc = alloc
        self._packet_id = packet_id

    @property
    def alloc(self) -> str:
        return self._alloc

    @property
    def packet_id(self) -> int:
        return self._packet_id

    def control_packet(
        self,
        address: int,
        data: Sequence[int],
        *,
        opcode: int = 0,
        stream_id: int = 0,
    ) -> list[int]:
        """Encode one control packet for this stream's packet id.

        Convenience wrapper around ``encode_control_packet(self.packet_id,
        ...)``.
        """
        return encode_control_packet(
            self._packet_id,
            address,
            data,
            opcode=opcode,
            stream_id=stream_id,
        )

    def fill(self, source, *, tap=None, group=None, wait=False, pkt_type=0):
        """Emit one packet-mode shim BD.

        The shim prepends this stream's stream header, so ``source`` holds only
        the payload (or a single control header plus data). Use ``fill_raw``
        when the source already carries inline stream headers.
        """
        return emit_shim_transfer(
            self._alloc,
            source,
            tap=tap,
            packet=(pkt_type, self._packet_id),
            group=group,
            wait=wait,
        )

    def fill_raw(self, source, *, tap=None, group=None, wait=False):
        """Emit one shim BD without packet-mode framing.

        ``source`` must already contain its stream header(s), normally produced
        by ``control_packet``. One BD may carry many inline control packets;
        the shim must not prepend another header. The switchbox routes the BD
        by its first word.

        Args:
            source: RuntimeData holding the encoded stream.
            tap: optional TensorAccessPattern over ``source``.
            group: optional TaskGroup to enroll the transfer in.
            wait: wait for the transfer when the group closes.

        Returns:
            Task: the transfer handle.
        """
        return emit_shim_transfer(
            self._alloc,
            source,
            tap=tap,
            packet=None,
            group=group,
            wait=wait,
        )


class PinnedRouting:
    """Device-scope shim allocations and pinned switchbox configuration."""

    def __init__(self, allocs, switchboxes, muxes, tiles):
        self._allocs = allocs
        self._switchboxes = switchboxes
        self._muxes = muxes
        self._tiles = tiles
        self._done = False

    def tiles(self):
        return list(self._tiles)

    def resolve(self, loc=None, ip=None):
        if self._done:
            return
        for symbol, tile in self._allocs:
            shim_dma_allocation(symbol, tile.op, DMAChannelDir.MM2S, 0)
        for tile, builder in self._switchboxes:
            _emit_switchbox(tile, builder)
        for tile, conns in self._muxes:
            _emit_shim_mux(tile, conns)
        self._done = True


def _emit_switchbox(tile: Tile, builder) -> None:
    @switchbox(tile.op)
    def _body():
        builder()
        EndOp()


def _emit_shim_mux(tile: Tile, conns) -> None:
    @shim_mux(tile.op)
    def _body():
        for bundle_in, channel_in, bundle_out, channel_out in conns:
            connect(bundle_in, channel_in, bundle_out, channel_out)
        EndOp()


def _emit_rules(bundle, channel, entries) -> None:
    rules = packet_rules(bundle, channel)
    block = rules.rules.blocks.append()
    with ir.InsertionPoint(block):
        for mask, value, selection in entries:
            rule(mask, value, selection)
        EndOp()


def make_pinned_routing(tiles, group_streams, global_streams):
    """Pin the broadcast tree from the design's stream definitions."""
    assert len(group_streams) == len(tiles)
    group0_alloc = group_streams[0].input_bcast.alloc
    assert global_streams.input_bcast.alloc == group0_alloc
    assert global_streams.control_broadcast_all.alloc == group0_alloc
    rows = sorted({ct.row for group in tiles for ct in group.cts})
    last_row = rows[-1]
    last_col = len(tiles) - 1
    global_data = global_streams.input_bcast.packet_id
    global_ctrl = global_streams.control_broadcast_all.packet_id

    allocs = []
    switchboxes = []
    muxes = []
    routing_tiles = []
    for g, group in enumerate(tiles):
        streams = group_streams[g]
        alloc = streams.input_bcast.alloc
        local_data = streams.input_bcast.packet_id
        local_ctrl = streams.control_bcast.packet_id
        allocs.append((alloc, group.st))
        routing_tiles.append(group.st)
        switchboxes.append(
            (
                group.st,
                _shim_switchbox(
                    g,
                    last_col,
                    local_data,
                    local_ctrl,
                    global_data,
                    global_ctrl,
                ),
            )
        )
        switchboxes.append(
            (
                group.mt,
                _mem_switchbox(
                    local_data,
                    local_ctrl,
                    global_data,
                    global_ctrl,
                ),
            )
        )
        routing_tiles.append(group.mt)
        muxes.append((group.st, [(WireBundle.DMA, 0, WireBundle.North, 3)]))
        for ct in group.cts:
            switchboxes.append(
                (
                    ct,
                    _compute_switchbox(
                        ct.row,
                        last_row,
                        local_ctrl,
                        global_ctrl,
                    ),
                )
            )
            routing_tiles.append(ct)

    return PinnedRouting(allocs, switchboxes, muxes, routing_tiles)


def _shim_switchbox(g, last_col, local_data, local_ctrl, global_data, global_ctrl):
    def build():
        data_v = amsel(0, 0)
        data_g = amsel(0, 1)
        ctrl_v = amsel(0, 2)
        ctrl_g = amsel(0, 3)
        masterset(WireBundle.North, 1, [data_v, data_g])
        masterset(WireBundle.North, 0, [ctrl_v, ctrl_g])
        if g != last_col:
            masterset(WireBundle.East, 3, [data_g, ctrl_g])
        if g == 0:
            _emit_rules(
                WireBundle.South,
                3,
                [
                    (0x1F, local_data, data_v),
                    (0x1F, global_data, data_g),
                    (0x1F, local_ctrl, ctrl_v),
                    (0x1F, global_ctrl, ctrl_g),
                ],
            )
        else:
            _emit_rules(
                WireBundle.South,
                3,
                [
                    (0x1F, local_data, data_v),
                    (0x1F, local_ctrl, ctrl_v),
                ],
            )
            _emit_rules(
                WireBundle.West,
                3,
                [
                    (0x1F, global_data, data_g),
                    (0x1F, global_ctrl, ctrl_g),
                ],
            )

    return build


def _mem_switchbox(local_data, local_ctrl, global_data, global_ctrl):
    def build():
        data = amsel(0, 0)
        ctrl = amsel(0, 1)
        # Data lands in the MemTile bcast ring. Control bypasses the ring and
        # continues north on its own lane.
        masterset(WireBundle.DMA, 0, [data])
        masterset(WireBundle.North, 0, [ctrl])
        connect(WireBundle.DMA, 0, WireBundle.North, 1)
        _emit_rules(
            WireBundle.South,
            1,
            [
                (0x1F, local_data, data),
                (0x1F, global_data, data),
            ],
        )
        _emit_rules(
            WireBundle.South,
            0,
            [
                (0x1F, local_ctrl, ctrl),
                (0x1F, global_ctrl, ctrl),
            ],
        )

    return build


def _compute_switchbox(row, last_row, local_ctrl, global_ctrl):
    def build():
        ctrl_v = amsel(0, 0)
        ctrl_g = amsel(0, 1)
        # Broadcast data is a circuit-switched stream from the MemTile bcast
        # ring; it is tapped into this tile's bcast ring and forwarded south.
        connect(WireBundle.South, 1, WireBundle.DMA, 0)
        if row != last_row:
            connect(WireBundle.South, 1, WireBundle.North, 1)
        masterset(WireBundle.TileControl, 0, [ctrl_v, ctrl_g])
        if row != last_row:
            masterset(WireBundle.North, 0, [ctrl_v, ctrl_g])
        _emit_rules(
            WireBundle.South,
            0,
            [
                (0x1F, local_ctrl, ctrl_v),
                (0x1F, global_ctrl, ctrl_g),
            ],
        )

    return build
