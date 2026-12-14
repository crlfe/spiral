"""Compute-pushed DMA channels with runtime-sized transfers.

A [`ComputePushedChannel`][dynamic_dma.ComputePushedChannel] is a ``DmaChannel``
whose buffer descriptors device configuration arms but does not submit; the
the compute tile starts each transfer with ``aie.dma_push_queue``.

A [`DynamicReceive`][dynamic_dma.DynamicReceive] wraps two such buffers into a
ping-pong: ``start(words)`` patches the selected BD's length and queues it,
``take()`` waits for the oldest queued transfer, and ``release()`` returns its
buffer. The next ``start`` can be issued before ``take`` so the DMA fills one
buffer while the compute tile processes the other.

The length patching targets AIE2 compute-tile BD registers. A different target
passes its own ``patch`` external function to ``DynamicReceive``.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from aie import iron
from aie.dialects._aie_enum_gen import DMAChannelDir
from aie.dialects._aie_ops_gen import dma_push_queue
from aie.ir import InsertionPoint, UnitAttr
from aie.iron import Acquire, Bd, Buffer, DmaChannel, DmaEndpoint, Lock, Release

# AIE2 compute-tile BD register block and stride, in local tile bytes.
BD_BASE = 0x1D000
BD_STRIDE = 0x20
BD_LENGTH_BITS = 14
BD_LENGTH_MASK = (1 << BD_LENGTH_BITS) - 1


class LengthKernel(Protocol):
    """An external function ``(bd_id, words) -> ()`` that sets a BD length."""

    def __call__(self, bd_id, words) -> None: ...


def make_patch_kernel(
    name: str,
    *,
    bd_base: int = BD_BASE,
    bd_stride: int = BD_STRIDE,
) -> iron.ExternalFunction:
    """Return an AIE2 compute-tile BD length patcher named ``name``.

    ``words`` is in 32-bit address-generation words, not bytes. The low
    ``BD_LENGTH_BITS`` of BD word 0 hold the length; the buffer offset lives in
    the bits above it and is preserved.
    """
    return iron.ExternalFunction(
        name,
        arg_types=[np.int32, np.int32],
        source_string=f"""
#include <aie2pintrin.h>
#include <stdint.h>

extern "C" void {name}(int32_t bd_id, int32_t words) {{
    uint32_t addr =
        {bd_base:#x}u + static_cast<uint32_t>(bd_id) * {bd_stride:#x}u;
    uint32_t value = read_tm(addr);
    value = (value & ~{BD_LENGTH_MASK:#x}u)
          | (static_cast<uint32_t>(words) & {BD_LENGTH_MASK:#x}u);
    write_tm(value, addr);
}}
""",
    )


class ComputePushedChannel(DmaChannel):
    """A `DmaChannel` configured by the device but submitted by the compute tile.

    Device configuration arms the BDs and enables the channel; the compute tile starts
    every transfer with ``aie.dma_push_queue``. IRON's `DmaChannel` has no
    ``core_pushes`` option, so this subclass stamps that attribute on the
    ``dma_start`` the base class emits.
    """

    def _emit_start(self, dest, chain) -> None:
        super()._emit_start(dest, chain)
        op = InsertionPoint.current.block.operations[-1]
        op.attributes["core_pushes"] = UnitAttr.get()


class DynamicReceive:
    """Two buffers ping-ponged by compute-pushed transfers of patched length.

    Args:
        name: Prefix for the buffers, locks and default patch kernel.
        tile: The tile whose DMA runs the receives.
        max_words: Capacity of each buffer in 32-bit words.
        patch: BD length patcher. Defaults to an AIE2 compute-tile kernel named
            ``f"{name}_patch"``.
        channel: S2MM channel index (or a `DmaEndpoint` whose channel is
            pinned) that the compute tile pushes onto.
        dtype: Buffer element type. Defaults to ``np.int32``.

    The two buffers are available as ``buffers``, their producer/consumer locks
    as ``prods``/``cons``, and the channel as ``channel``. Add ``channel`` to
    the tile's `TileDma`, and pass ``device_args()`` to the `Worker` so the
    buffers, locks and patch kernel are resolved and linked.

    The slot is an explicit Python integer, 0 or 1, chosen when the worker
    body is traced. The caller pairs the receives: start the other slot before
    taking the current one. In a runtime loop, assign fixed slots by structural
    role (for example, even and odd chunks) or unroll the body.
    """

    def __init__(
        self,
        name: str,
        tile,
        max_words: int,
        *,
        patch: LengthKernel | None = None,
        channel: int | DmaEndpoint = 0,
        dtype: type = np.int32,
    ):
        self.name = name
        self.tile = tile
        self.max_words = max_words
        self.patch = patch or make_patch_kernel(f"{name}_patch")

        if isinstance(channel, DmaEndpoint):
            if channel.channel is None:
                raise ValueError(
                    "DynamicReceive needs a pinned channel index; "
                    f"{channel} is compiler-assigned"
                )
            channel_index = channel.channel
        else:
            channel_index = channel
        self._channel_index = channel_index

        buf_type = np.ndarray[(max_words,), np.dtype[dtype]]
        self.buffers = (
            Buffer(type=buf_type, tile=tile, name=f"{name}_buf0"),
            Buffer(type=buf_type, tile=tile, name=f"{name}_buf1"),
        )
        self.prods = (
            Lock(tile=tile, init=1, name=f"{name}_prod0"),
            Lock(tile=tile, init=1, name=f"{name}_prod1"),
        )
        self.cons = (
            Lock(tile=tile, init=0, name=f"{name}_cons0"),
            Lock(tile=tile, init=0, name=f"{name}_cons1"),
        )
        self.channel = ComputePushedChannel(
            direction=DMAChannelDir.S2MM,
            channel=channel,
            bds=[
                Bd(
                    buffer=buf,
                    bd_id=slot,
                    acquires=[Acquire(prod)],
                    releases=[Release(cons)],
                )
                for slot, (buf, prod, cons) in enumerate(
                    zip(self.buffers, self.prods, self.cons)
                )
            ],
            loop=False,
        )

        self._in_flight = [False, False]
        self._taken = [False, False]

    def device_args(self) -> list:
        """Buffers, locks and patch kernel to append to a `Worker`'s fn_args."""
        return [*self.buffers, *self.prods, *self.cons, self.patch]

    def _check_slot(self, slot: int) -> None:
        if slot not in (0, 1):
            raise ValueError(f"{self.name}: slot must be 0 or 1, not {slot}")

    def start(self, slot: int, words: int) -> None:
        """Patch ``slot``'s BD to ``words`` and queue it."""
        self._check_slot(slot)
        limit = min(self.max_words, BD_LENGTH_MASK)
        if not 0 < words <= limit:
            raise ValueError(f"{self.name}: words={words} is outside 1..{limit}")
        if self._in_flight[slot]:
            raise RuntimeError(f"{self.name}: slot {slot} is already in flight")
        self.patch(slot, words)
        dma_push_queue(
            DMAChannelDir.S2MM,
            self._channel_index,
            bd_id=slot,
        )
        self._in_flight[slot] = True

    def take(self, slot: int) -> Buffer:
        """Wait for ``slot``'s transfer and return its buffer.

        Call `release` for the same slot after processing it.
        """
        self._check_slot(slot)
        if not self._in_flight[slot]:
            raise RuntimeError(f"{self.name}: slot {slot} is not in flight")
        if self._taken[slot]:
            raise RuntimeError(
                f"{self.name}: slot {slot} was taken; release() it first"
            )
        self.cons[slot].acquire(1)
        self._taken[slot] = True
        return self.buffers[slot]

    def release(self, slot: int) -> None:
        """Return ``slot``'s buffer after `take`."""
        self._check_slot(slot)
        if not self._taken[slot]:
            raise RuntimeError(f"{self.name}: take({slot}) before release()")
        self.prods[slot].release(1)
        self._taken[slot] = False
        self._in_flight[slot] = False
