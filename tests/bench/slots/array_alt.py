#!/usr/bin/env python3
"""Load the next quantization into the inactive slot while the other runs.

The kept demo.  Each tile streams one 4096 B packed weight object per stage;
the format is selected by the image in the slot, not by the entry point.

    A:Q4_0  B:Q6_K  A:Q6_K  B:Q4_0  repeat

Both images for the next pair are loaded before the pair runs.  The four slot
images are linked at the base they run from.  Loading the inactive slot while
the real mmul executes is not yet safe here; see the README.

Usage::

    ARRAY_COLS=8 python tests/bench/slots/array_alt.py
    ARRAY_COLS=8 REPS=4 python tests/bench/slots/array_alt.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import demo_common as dc  # noqa: E402
import slots  # noqa: E402

WORK = HERE / "build" / "array_alt"
REPS = int(os.environ.get("REPS", "1"))
OVERLAP = int(os.environ.get("OVERLAP", "0"))
DEDICATED = os.environ.get("DEDICATED") == "1"
Q4_BYTES = 2304
Q6_BYTES = 3392
STAGES = 4


def make_data():
    fmt4 = dc.common.load_format("q4_0")
    fmt6 = dc.common.load_format("q6_k")
    rows, cols, const = dc.common.resolve_shape(fmt4, "q4_0", 256, 16)
    packed_inputs, input_rows = dc.quants_mmul.make_inputs(
        rows, 7, const["kMmulInputsVecs"], const["kMmulInputsLen"])
    vecs = const["kMmulInputsVecs"]
    len_tile = const["kMmulOutputsLen"]
    tile_cols = const["kTileCols"]
    cols_tiles = cols // tile_cols
    out_elems = cols_tiles * vecs * len_tile
    q4_weights: list[bytes] = []
    q6_weights: list[bytes] = []
    exp_a = []
    exp_b = []
    for c in range(dc.COLS):
        for i in range(dc.ROWS):
            seed = 100 + c * dc.ROWS + i
            case4 = dc.common.prepare_case(fmt4, "q4_0", seed, rows, cols)
            case6 = dc.common.prepare_case(fmt6, "q6_k", seed, rows, cols)
            if len(case4.packed) > dc.PACKED_BYTES:
                raise RuntimeError("Q4_0 packed tile exceeds the object")
            if len(case6.packed) > dc.PACKED_BYTES:
                raise RuntimeError("Q6_K packed tile exceeds the object")
            q4_weights.append(case4.packed.tobytes().ljust(
                dc.PACKED_BYTES, b"\0"))
            q6_weights.append(case6.packed.tobytes().ljust(
                dc.PACKED_BYTES, b"\0"))
            for case, sink in ((case4, exp_a), (case6, exp_b)):
                mat = (
                    case.expected_weights
                    .reshape(cols_tiles, rows, tile_cols)
                    .transpose(1, 0, 2)
                    .reshape(rows, cols)
                    .astype(np.float32)
                )
                sink.append((input_rows @ mat).reshape(vecs, cols))
    return (packed_inputs, q4_weights, q6_weights, exp_a, exp_b, out_elems,
            const)


def make_mlir(input_elems: int, out_elems: int):
    packed_ty = np.ndarray[(dc.PACKED_BYTES,), np.dtype[np.uint8]]
    group_ty = np.ndarray[(dc.ROWS * dc.PACKED_BYTES,),
                          np.dtype[np.uint8]]
    input_ty = np.ndarray[(input_elems,), dc.BF16]
    out_ty = np.ndarray[(out_elems,), np.dtype[np.float32]]
    group_out_ty = np.ndarray[(dc.ROWS * out_elems,), np.dtype[np.float32]]

    stage_a_q4 = dc.ExternalFunction(
        "stage_a_q4", object_file_name="resident.o", source_string="",
        arg_types=[packed_ty, input_ty, out_ty])
    stage_a_q6 = dc.ExternalFunction(
        "stage_a_q6", object_file_name="resident.o", source_string="",
        arg_types=[packed_ty, input_ty, out_ty])
    stage_b_q4 = dc.ExternalFunction(
        "stage_b_q4", object_file_name="resident.o", source_string="",
        arg_types=[packed_ty, input_ty, out_ty])
    stage_b_q6 = dc.ExternalFunction(
        "stage_b_q6", object_file_name="resident.o", source_string="",
        arg_types=[packed_ty, input_ty, out_ty])

    weight_l2 = []
    weight_l1 = []
    input_l2 = []
    output_l2 = []
    output_l1 = []
    workers = []
    for c in range(dc.COLS):
        mem = dc.Tile(col=c, row=1)
        weight_l2.append(dc.ObjectFifo(
            group_ty, name=f"w{c}", depth=1,
            transport=(dc.iron.Transport.dma(packet=dc.iron.Packet())
                       if DEDICATED else dc.iron.Transport.dma()),
        ))
        weight_l1.append(weight_l2[c].cons().split(
            offsets=[i * dc.PACKED_BYTES for i in range(dc.ROWS)],
            tile=mem,
            obj_types=[packed_ty] * dc.ROWS,
            depths=[1] * dc.ROWS,
            names=[f"w{c}_{i}" for i in range(dc.ROWS)],
        ))
        input_l2.append(dc.ObjectFifo(
            input_ty, name=f"x{c}", depth=1,
            transport=dc.iron.Transport.dma(packet=dc.iron.Packet()),
        ))
        output_l2.append(dc.ObjectFifo(group_out_ty, name=f"y{c}", depth=1))
        output_l1.append(output_l2[c].prod().join(
            offsets=[i * out_elems for i in range(dc.ROWS)],
            tile=mem,
            obj_types=[out_ty] * dc.ROWS,
            depths=[1] * dc.ROWS,
            names=[f"y{c}_{i}" for i in range(dc.ROWS)],
        ))

        for i in range(dc.ROWS):
            go = dc.Lock(dc.Tile(col=c, row=2 + i), lock_id=2, init=0,
                         name=f"go_{c}_{i}")

            def body(w, x, y, a_q4, b_q6, a_q6, b_q4, go):
                xb = x.acquire(1)
                wb = w.acquire(1)
                go.acquire(1)
                ya = y.acquire(1)
                a_q4(wb, xb, ya)
                y.release(1)
                w.release(1)
                wb = w.acquire(1)
                go.acquire(1)
                yb = y.acquire(1)
                b_q6(wb, xb, yb)
                y.release(1)
                w.release(1)
                wb = w.acquire(1)
                go.acquire(1)
                ya = y.acquire(1)
                a_q6(wb, xb, ya)
                y.release(1)
                w.release(1)
                wb = w.acquire(1)
                go.acquire(1)
                yb = y.acquire(1)
                b_q4(wb, xb, yb)
                y.release(1)
                w.release(1)
                x.release(1)

            workers.append(dc.Worker(
                body,
                [weight_l1[c][i].cons(), input_l2[c].cons(),
                 output_l1[c][i].prod(), stage_a_q4, stage_b_q6,
                 stage_a_q6, stage_b_q4, go],
                tile=dc.Tile(col=c, row=2 + i), stack_size=4096,
            ))

    region = dc.COLS * dc.ROWS * dc.PACKED_BYTES
    total_weight = 2 * region
    weight_ty = np.ndarray[(total_weight,), np.dtype[np.uint8]]
    weight_taps = [
        [
            dc.TensorAccessPattern(
                [total_weight],
                (0 if stage in (0, 3) else region)
                + c * dc.ROWS * dc.PACKED_BYTES,
                [dc.ROWS, dc.PACKED_BYTES], [dc.PACKED_BYTES, 1])
            for c in range(dc.COLS)
        ]
        for stage in range(STAGES)
    ]

    output_ty = np.ndarray[(dc.COLS * STAGES * dc.ROWS * out_elems,),
                           np.dtype[np.float32]]
    output_taps = [
        [
            dc.TensorAccessPattern(
                [dc.COLS * STAGES * dc.ROWS * out_elems],
                (c * STAGES + stage) * dc.ROWS * out_elems,
                [dc.ROWS, out_elems],
                [out_elems, 1],
            )
            for stage in range(STAGES)
        ]
        for c in range(dc.COLS)
    ]

    def sequence(w_src, x_src, y_src, w_prods, x_prods, y_cons):
        group = dc.iron.TaskGroup()
        for c in range(dc.COLS):
            x_prods[c].fill(x_src, wait=True, group=group)
        group.finish()
        for stage in range(STAGES):
            group = dc.iron.TaskGroup()
            for c in range(dc.COLS):
                w_prods[c].fill(w_src, tap=weight_taps[stage][c],
                                wait=True, group=group)
            for c in range(dc.COLS):
                y_cons[c].drain(y_src, tap=output_taps[c][stage],
                                wait=True, group=group)
            group.finish()

    rt_args = [
        weight_ty, input_ty, output_ty,
        [weight_l2[c].prod(tile=dc.Tile(col=c, row=0),
                           port=dc.Port.dma(1 if DEDICATED else 0))
         for c in range(dc.COLS)],
        [input_l2[c].prod(tile=dc.Tile(col=c, row=0),
                          port=dc.Port.dma(1)) for c in range(dc.COLS)],
        [output_l2[c].cons(tile=dc.Tile(col=c, row=0))
         for c in range(dc.COLS)],
    ]
    return dc.Program(dc.NPU2(), dc.Runtime(sequence, rt_args),
                      workers).resolve_program()


def xfer(tag: str, c: int, offset: int, n: int, total: int) -> str:
    return (
        f"      %cz_{tag}_{c} = arith.constant 0 : i64\n"
        f"      %co_{tag}_{c} = arith.constant 1 : i64\n"
        f"      %cf_{tag}_{c} = arith.constant {offset} : i64\n"
        f"      %cn_{tag}_{c} = arith.constant {n} : i64\n"
        f"      aiex.npu.dma_memcpy_nd(%ctrl{c}[%cz_{tag}_{c}, "
        f"%cz_{tag}_{c}, %cz_{tag}_{c}, %cf_{tag}_{c}] "
        f"[%co_{tag}_{c}, %co_{tag}_{c}, %co_{tag}_{c}, %cn_{tag}_{c}] "
        f"[%cz_{tag}_{c}, %cz_{tag}_{c}, %cz_{tag}_{c}, %co_{tag}_{c}]) "
        f"{{id = 3 : i64, issue_token = true, metadata = @ctrl{c}}} "
        f": memref<{total}xi32>\n"
    )


def xfer_wait(tag: str) -> str:
    return "".join(
        f"      aiex.npu.dma_wait {{symbol = @ctrl{c}}}\n"
        for c in range(dc.COLS)
    )


def ctrl_block(tag: str, offset: int, n: int, total: int) -> str:
    return "".join(xfer(f"{tag}_{c}", c, offset, n, total)
                   for c in range(dc.COLS))


def release(tag: str) -> str:
    consts = "".join(
        f"      %go_{tag}_{c}_{r} = arith.constant "
        f"{dc.tile_base(c, r) | dc.GO_LOCK} : i32\n"
        f"      %gv_{tag}_{c}_{r} = arith.constant 1 : i32\n"
        for c, r in dc.tiles()
    )
    writes = "".join(
        f"      aiex.npu.write32(%go_{tag}_{c}_{r}, %gv_{tag}_{c}_{r}) "
        ": i32, i32\n"
        for c, r in dc.tiles()
    )
    return consts + writes


def build_host() -> Path:
    exe = WORK / "array_alt_host"
    dc._run([shutil.which("clang++") or "g++", "-O2", "-g", "-o", exe,
             HERE / "array_alt_host.cc", "-lxrt++", "-lxrt_coreutil"],
            cwd=WORK)
    return exe


def main() -> int:
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    resident = slots.build_resident()
    q4_a = slots.build_slot("q4_a", "q4_0", dc.SLOT_A)
    q4_b = slots.build_slot("q4_b", "q4_0", dc.SLOT_B)
    q6_a = slots.build_slot("q6_a", "q6_k", dc.SLOT_A)
    q6_b = slots.build_slot("q6_b", "q6_k", dc.SLOT_B)
    host = build_host()
    (WORK / "resident.o").write_bytes(resident.read_bytes())

    inputs, q4_weights, q6_weights, exp_a, exp_b, out_elems, const = (
        make_data())
    mlir = make_mlir(inputs.size, out_elems)
    (WORK / "raw.mlir").write_text(str(mlir))

    images = [
        dc.image_packets(dc.SLOT_A, Path(q4_a["image"]).read_bytes()),
        dc.image_packets(dc.SLOT_B, Path(q6_b["image"]).read_bytes()),
        dc.image_packets(dc.SLOT_A, Path(q6_a["image"]).read_bytes()),
        dc.image_packets(dc.SLOT_B, Path(q4_b["image"]).read_bytes()),
    ]
    n_image = len(images[0])
    ctrl_words = [w for image in images for w in image]
    for c in range(dc.COLS):
        (WORK / f"ctrl{c}.bin").write_bytes(b"".join(
            w.to_bytes(4, "little") for w in ctrl_words))

    dc._run(["aie-opt", "--aie-place-tiles", "raw.mlir", "-o",
             "placed.mlir"], cwd=WORK, quiet=True)
    placed = (WORK / "placed.mlir").read_text()

    flows = []
    for c in range(dc.COLS):
        dests = "".join(
            f"      aie.packet_dest<%tile_{c}_{2 + i}, TileControl : 0>\n"
            for i in range(dc.ROWS)
        )
        flows.append(
            f"    aie.packet_flow({dc.CTRL_PKT_ID}) {{\n"
            f"      aie.packet_source<%shim_noc_tile_{c}_0, "
            f"DMA : {0 if DEDICATED else 1}>\n"
            f"{dests}"
            f"    }}\n"
            f"    aie.shim_dma_allocation @ctrl{c}"
            f"(%shim_noc_tile_{c}_0, MM2S, {0 if DEDICATED else 1}) {{\n"
            f"      aie.is_ctrl_pkt_overlay"
            + ("" if DEDICATED else ",\n"
               f"      aie.shareable_with = [@x{c}__prod__dma]")
            + f"\n    }}\n"
        )
    idx = placed.find("    aie.runtime_sequence(")
    placed = placed[:idx] + "".join(flows) + placed[idx:]
    sig_start = placed.find("aie.runtime_sequence(")
    sig_end = placed.find(") {", sig_start)
    total_ctrl = len(ctrl_words)
    extra = "".join(
        f", %ctrl{c}: memref<{total_ctrl}xi32>" for c in range(dc.COLS))
    placed = placed[:sig_end] + extra + placed[sig_end:]

    if OVERLAP == 1:
        block0 = (ctrl_block("c0", 0, n_image, total_ctrl)
                  + xfer_wait("c0"))
        block1 = (release("a1")
                  + ctrl_block("c1", n_image, n_image, total_ctrl))
        block2 = (xfer_wait("c1") + release("b1")
                  + ctrl_block("c2", 2 * n_image, n_image, total_ctrl))
        block3 = (xfer_wait("c2") + release("a2")
                  + ctrl_block("c3", 3 * n_image, n_image, total_ctrl))
        block4 = xfer_wait("c3") + release("b2")
    elif OVERLAP == 2:
        block0 = (ctrl_block("c0", 0, n_image, total_ctrl)
                  + ctrl_block("c1", n_image, n_image, total_ctrl)
                  + xfer_wait("c0") + xfer_wait("c1")
                  + release("a1"))
        block1 = (release("b1")
                  + ctrl_block("c2", 2 * n_image, n_image, total_ctrl))
        block2 = (xfer_wait("c2") + release("a2")
                  + ctrl_block("c3", 3 * n_image, n_image, total_ctrl))
        block3 = xfer_wait("c3") + release("b2")
        block4 = ""
    else:
        block0 = (ctrl_block("c0", 0, n_image, total_ctrl)
                  + ctrl_block("c1", n_image, n_image, total_ctrl)
                  + xfer_wait("c0") + xfer_wait("c1")
                  + release("a1"))
        block1 = release("b1")
        block2 = (ctrl_block("c2", 2 * n_image, n_image, total_ctrl)
                  + ctrl_block("c3", 3 * n_image, n_image, total_ctrl)
                  + xfer_wait("c2") + xfer_wait("c3")
                  + release("a2"))
        block3 = release("b2")
        block4 = ""

    await_tag = "aiex.dma_await_task"
    positions = []
    start = 0
    while True:
        i = placed.find(await_tag, start)
        if i < 0:
            break
        positions.append(i)
        start = i + len(await_tag)
    expected = dc.COLS + 2 * STAGES * dc.COLS
    if len(positions) != expected:
        raise RuntimeError(f"expected {expected} awaits, found {len(positions)}")

    def stage_fill_last(stage):
        return positions[dc.COLS + stage * 2 * dc.COLS + dc.COLS - 1]

    def insert_after(idx, block):
        nonlocal placed
        end = placed.find("\n", idx) + 1
        placed = placed[:end] + block + placed[end:]

    # Backwards so earlier offsets stay valid.
    if OVERLAP == 1:
        insert_after(stage_fill_last(3), block4)
        insert_after(stage_fill_last(2), block3)
        insert_after(stage_fill_last(1), block2)
        insert_after(stage_fill_last(0), block1)
        insert_after(positions[dc.COLS - 1], block0)
    elif OVERLAP == 2:
        insert_after(stage_fill_last(3), block3)
        insert_after(stage_fill_last(2), block2)
        insert_after(stage_fill_last(1), block1)
        insert_after(stage_fill_last(0), block0)
    else:
        insert_after(stage_fill_last(3), block3)
        insert_after(stage_fill_last(2), block2)
        insert_after(stage_fill_last(1), block1)
        insert_after(stage_fill_last(0), block0)
    (WORK / "phased.mlir").write_text(placed)
    dc._run(["aiecc", "--get-xclbin", "--get-npu-insts",
             "--xclbin-name=aie.xclbin", "--npu-insts-name=insts.bin",
             "phased.mlir"], cwd=WORK, quiet=True)

    (WORK / "weights.bin").write_bytes(
        b"".join(q4_weights) + b"".join(q6_weights))
    (WORK / "inputs.bin").write_bytes(inputs.tobytes())
    subprocess.run([str(host), str(WORK), str(dc.COLS),
                    str(out_elems * dc.ROWS), str(REPS)],
                   check=True, cwd=WORK)

    out = np.frombuffer((WORK / "out.bin").read_bytes(), dtype=np.float32)
    out = out.reshape(dc.COLS, STAGES, dc.ROWS, out_elems)
    ct = 16 // const["kTileCols"]
    vecs = const["kMmulInputsVecs"]
    len_tile = const["kMmulOutputsLen"]

    def unpack(raw, expected_n):
        raw = raw.reshape(expected_n, ct, vecs, len_tile).transpose(0, 2, 1, 3)
        return raw.reshape(expected_n, *exp_a[0].shape)

    def stage_err(raw, expected):
        values = unpack(raw, len(expected))
        return max(np.max(np.abs(values[i] - expected[i]))
                   for i in range(len(expected)))

    errs = [
        stage_err(out[:, 0].reshape(-1), exp_a),
        stage_err(out[:, 1].reshape(-1), exp_b),
        stage_err(out[:, 2].reshape(-1), exp_b),
        stage_err(out[:, 3].reshape(-1), exp_a),
    ]
    ok = all(e <= 1e-3 for e in errs)
    print("A:Q4 %.6f  B:Q6 %.6f  A:Q6 %.6f  B:Q4 %.6f" % tuple(errs))
    print(f"{dc.COLS * dc.ROWS} tiles, alternating slots: "
          + ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
