> Role: reference. The one-column packetized dataflow, the shared shim
> channel map, and the scratch broadcast control write. This does not prove a
> concurrent real-slot write; the safe slot write is at a lock wait. History:
> `git log -- tests/bench/packets`.

# Packetized dataflow

The next production topology gives each shim tile one DMA channel for the
weight stream. The second channel must carry inputs, config and the slot/control
packets. This bench builds the smallest useful column and verifies both the
data path and the control write.

## What it builds

One column, one MemTile and four compute tiles:

- weights: one circuit-switched shim MM2S channel, 8 KiB per compute tile,
  split through the MemTile;
- inputs/config: one packet-switched shim MM2S channel, 4 KiB per compute tile,
  forwarded through the MemTile;
- outputs: the existing MemTile join and one S2MM channel;
- slot control: one broadcast packet flow on the input shim channel, one packet
  ID to the four TileControl ports.

`packets.py` is the channel-map and control design. `packets_run.py` runs the
same topology with a copy kernel; `packets_copy.cc` is that kernel.
`slot_run.cc` runs the control design and checks the scratch control write
with maskpolls.

## Channel map

The probe places the Iron design, adds the control flow and allocation to the
main device, then runs object-FIFO split, sharing annotation, packet-ID
assignment and allocation:

```text
ctrlpkt_col0_mm2s_chan1    MM2S 1   shareable_with = [@x0__shim_alloc]
w0__shim_alloc             MM2S 0
x0__shim_alloc             MM2S 1   pkt_id 0
```

- weights stay a circuit stream on MM2S 0;
- inputs/config become a packet stream on MM2S 1 with a packet ID;
- the slot broadcast shares the input channel instead of taking a third one.

## The broadcast rule and the main-device fix

The generic column-control-overlay pass creates one control packet flow per
compute row. Four rows plus the input flow need five packet rules on the shim
DMA slave port, but a slave port holds four. Routing that form fails:

```text
Unable to find a legal routing: at tile (0, 0), the packet flows entering on
DMA:1 need 5 packet rules, and a slave port holds 4.
```

The slot control here is one `aie.packet_flow` with one packet ID and four
destinations. It needs one rule, not four.

The flow and its shim allocation live in the **main device**, not an appended
overlay device. An overlay allocation cannot be named by the runtime
sequence's `dma_wait`; moving it into the main device lets the control DMA be
awaited and makes the write deterministic. The explicit
`aie.shareable_with = [@x0__prod__dma]` is what lets it share MM2S 1.

The control packet is one six-word stream:

```text
stream header | control header (0x23000, four words) | data
```

It writes `0x5A5A0000..3` to `0x23000` in all four tiles. The host dispatch
completes and all 16 maskpolls pass; the cost is in
[`../MEASUREMENTS.md`](../MEASUREMENTS.md).

## Running

```sh
source tools/env.sh
python tests/bench/packets/packets.py
python tests/bench/packets/packets_scale.py
python tests/bench/packets/packets_run.py --compare --columns 8 --reps 16
python tests/bench/packets/packets.py --no-compile
```

The control design is the default. It emits `dataflow.mlir`, checks the channel
map, compiles the xclbin, and writes `insts_verify.bin` with 16 maskpolls. Run
the host harness with:

```sh
clang++ -O2 -g -o tests/bench/packets/build/slot_run \
  tests/bench/packets/slot_run.cc -lxrt++ -lxrt_coreutil
tests/bench/packets/build/slot_run tests/bench/packets/build/compile
```

Artifacts are in `tests/bench/packets/build/`:

| file                       | use                                               |
| :------------------------- | :------------------------------------------------ |
| `input.mlir`               | the Iron-generated one-column design              |
| `placed.mlir`              | after tile placement                              |
| `dataflow.mlir`            | with the main-device control flow and control DMA |
| `channel_map.mlir`         | after channel allocation                          |
| `control.bin`              | the six-word broadcast control packet             |
| `compile/aie.xclbin`       | compiled dataflow plus control flow               |
| `compile/insts_verify.bin` | runtime sequence with 16 scratch maskpolls        |

## Functional run

`packets_run.py` runs the one-column packetized dataflow with a copy kernel.
Weights take the circuit channel, inputs are packet-switched through the
MemTile, and each compute tile copies its input object to its output object. It
verifies that the packetized input and fan-out reach every compute tile.

Compare packetized and circuit inputs with:

```sh
python tests/bench/packets/packets_run.py --compare --reps 128
```

The comparison, including the eight-column case, is in
[`../MEASUREMENTS.md`](../MEASUREMENTS.md) § Packetized dataflow.

## Real compute consumer

`packets_mmul.py` replaces the copy kernel with the standalone Q4_0
dequant+mmul from `tests/bench/mmul_q4_0.aie.cc`. Four compute tiles share one
packetized input object and each consumes its own packed Q4_0 weight tile. The
host checks every output against the mmul reference; the timing is in
[`../MEASUREMENTS.md`](../MEASUREMENTS.md).

## Eight-column control

`packets_scale.py` builds eight columns, each with weights on MM2S 0 and inputs
plus one broadcast control stream on MM2S 1. The channel map has 8 weights,
8 inputs and 8 controls, each control shareable with its column's input FIFO.

The host sends the same six-word control packet on all eight shim channels.
`slot_run_scale.cc` verifies the write with 128 maskpolls, four words in each of
the 32 compute tiles. The cost is in [`../MEASUREMENTS.md`](../MEASUREMENTS.md);
the dispatches share the CP and the host launch, so that figure is the
whole-array switch cost.

## Limits

- The dataflow uses a copy kernel, not a matmul.
- The control write targets a scratch PM word, not a slot image or a real
  format tail.
- The 8 KiB fixed + 2 x 4 KiB slot worker is not part of this stage; the
  real-tail demo is [`../slots/README.md`](../slots/README.md).

## Next

- Move the real Q4_0 consumer to the packetized topology. The slot split is
  already built in [`../slots/README.md`](../slots/README.md); the raw
  `overlay_blocks.py` tails need the resident split or a relink.
- Then revisit subdivision: one column at a time, per-expert quantization.
