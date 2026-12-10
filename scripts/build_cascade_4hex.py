#!/usr/bin/env python3
"""
build_cascade_4hex.py
Generates the 4-hex-input unified RTL cascade package (Zero golden dependencies):
  1. hex_packages/prog_cascade.s & hex_packages/prog_cascade.hex
       PC=0 dispatcher reads Bank_A[2047]:
         - 0 -> Stage 1: P-Net (12x12x3) -> Head 1 (Bank_A[0]), Head 2 (Bank_A[1]), HALT
         - 1 -> Stage 2: RGB->Gray (28x28x3 -> 28x28x1) + Stage 3: Face-CNN M4 -> publish, HALT
  2. hex_packages/weights_cascade_core0..3.hex  (rows 0..768)
       - Rows   0..531: Quantized INT8 P-Net weights (pnet.pt, conv1..conv4_2)
       - Rows 532..535: RGB->Gray 1x1 conv weights [38, 75, 14] (shift=7, M0=1)
       - Rows 536..768: Relocated Face-CNN weights (copied verbatim from weights_core0..3.hex)
  3. hex_packages/bias_cascade_core0..3.hex     (rows 0..11)
       - Rows  0..5: Quantized INT32 P-Net biases
       - Row      6: RGB->Gray zero bias
       - Rows 7..11: Relocated Face-CNN biases (copied verbatim from bias_core0..3.hex)
"""
import argparse
import collections
import itertools
import json
import struct
import sys
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
HEX_DIR = BASE_DIR / "hex_packages"
COMP_DIR = BASE_DIR / "compiler"
sys.path.insert(0, str(COMP_DIR))
import protensv_asm

# Universal ReLU scales calibrated for pnet.pt across general face images
SCALE_IN = 1.0 / 128.0
S_OUT_C1 = 0.08
S_OUT_C2 = 0.09
S_OUT_C3 = 0.09
S_OUT_H1 = 0.08
S_OUT_H2 = 0.015625  # 1/64 -> range [-2.0, +1.984] in bbox offsets


def load_legacy_pt(path: Path):
    f = open(path, "rb")

    class U(collections.UserDict if False else object):
        pass

    import pickle

    class PTUnpickler(pickle.Unpickler):
        st = {}

        def find_class(self, m, n):
            if n in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                return lambda st, off, size, stride, *a: (st, off, tuple(size), tuple(stride))
            if n == "_rebuild_parameter":
                return lambda d, *a: d
            if n == "OrderedDict":
                return collections.OrderedDict
            if n.endswith("Storage"):
                return n
            raise pickle.UnpicklingError(f"refusing to load {m}.{n}")

        def persistent_load(self, pid):
            return PTUnpickler.st.setdefault(pid[2], [pid[1], None])

    for _ in range(3):
        PTUnpickler(f).load()
    obj = PTUnpickler(f).load()
    for k in PTUnpickler(f).load():
        n = struct.unpack("<q", f.read(8))[0]
        c = {"F": "f", "L": "q", "D": "d"}[str(PTUnpickler.st[k][0])[0]]
        PTUnpickler.st[k][1] = struct.unpack(f"<{n}{c}", f.read(n * struct.calcsize(c)))
    out = {}
    for name, (st, off, size, stride) in obj.items():
        arr = np.array(
            [st[1][off + sum(i * s for i, s in zip(ix, stride))] for ix in itertools.product(*map(range, size))],
            dtype=np.float64,
        ).reshape(size)
        out[name] = arr
    return out


def quantize_conv(w: np.ndarray, b: np.ndarray, s_prev: float, s_out: float, shift: int = 19):
    s_w = float(np.max(np.abs(w))) / 127.0
    qw = np.clip(np.round(w / s_w), -127, 127).astype(np.int8)
    qb = np.round(b / (s_prev * s_w)).astype(np.int32)
    m0 = int(round((s_prev * s_w / s_out) * (1 << shift)))
    return qw, qb, m0


def pack_weight_rows_for_pass(qw: np.ndarray, out_offset: int, rows_per_tap: int = 4, min_quarters: int = 1):
    """
    Pack a Conv weight tensor [co, ci, kH, kW] for up to 16 output channels starting at out_offset.
    Hardware order (matches systolic_core_execute.v + simt_agu.v):
      for ky in 0..kH-1:
        for kx in 0..kW-1:
          for q in 0..max(ceil(ci/4), min_quarters)-1:
            4 rows (row r = q*4 + r, padded with 0 for r >= ci)
              each 16-byte row for core cid: bytes[0..3] = ch[out_offset + cid + 4*col] for col=0..3
    """
    co, ci, kh, kw = qw.shape
    quarters = max((ci + 3) // 4, min_quarters)
    per_core = {cid: [] for cid in range(4)}
    for ky in range(kh):
        for kx in range(kw):
            for q in range(quarters):
                for r in range(rows_per_tap):
                    ic = q * 4 + r
                    for cid in range(4):
                        row_bytes = bytearray(16)
                        if ic < ci:
                            for col in range(4):
                                oc = out_offset + cid + 4 * col
                                if oc < co:
                                    row_bytes[col] = int(qw[oc, ic, ky, kx]) & 0xFF
                        # Hex string has byte 15 on left, byte 0 on right
                        per_core[cid].append("".join(f"{b:02x}" for b in reversed(row_bytes)))
    return per_core


def pack_bias_row(qb: np.ndarray, out_offset: int):
    """
    Pack up to 16 INT32 biases (starting at out_offset) across 4 cores, 512-bit line = 128 hex chars.
    Per core: {col3, col2, col1, col0} (128 bits = 32 hex chars) replicated 4 times for the 4 PE rows.
    """
    per_core = {}
    co = len(qb)
    for cid in range(4):
        cols_hex = []
        for col in range(3, -1, -1):  # MSB first: col3 .. col0
            oc = out_offset + cid + 4 * col
            val = int(qb[oc]) & 0xFFFFFFFF if oc < co else 0
            cols_hex.append(f"{val:08x}")
        chunk128 = "".join(cols_hex)
        per_core[cid] = chunk128 * 4
    return per_core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    sd = load_legacy_pt(BASE_DIR / "pnet.pt")
    w1, b1, m0_1 = quantize_conv(sd["conv1.weight"], sd["conv1.bias"], SCALE_IN, S_OUT_C1)
    w2, b2, m0_2 = quantize_conv(sd["conv2.weight"], sd["conv2.bias"], S_OUT_C1, S_OUT_C2)
    w3, b3, m0_3 = quantize_conv(sd["conv3.weight"], sd["conv3.bias"], S_OUT_C2, S_OUT_C3)
    w4_1, b4_1, m0_h1 = quantize_conv(sd["conv4_1.weight"], sd["conv4_1.bias"], S_OUT_C3, S_OUT_H1)
    w4_2, b4_2, m0_h2 = quantize_conv(sd["conv4_2.weight"], sd["conv4_2.bias"], S_OUT_C3, S_OUT_H2)

    cores_w = {cid: [] for cid in range(4)}
    cores_b = {cid: [] for cid in range(4)}

    def append_w(pw):
        for cid in range(4):
            cores_w[cid].extend(pw[cid])

    def append_b(pb):
        for cid in range(4):
            cores_b[cid].append(pb[cid])

    # Rows 0..35: P-Net Conv1 (36 rows), bias row 0
    wgt_base_c1 = len(cores_w[0])
    append_w(pack_weight_rows_for_pass(w1, 0))
    bias_c1 = len(cores_b[0])
    append_b(pack_bias_row(b1, 0))

    # Rows 36..179: P-Net Conv2 (144 rows, ci=10 padded to 4 quarters), bias row 1
    wgt_base_c2 = len(cores_w[0])
    append_w(pack_weight_rows_for_pass(w2, 0, min_quarters=4))
    bias_c2 = len(cores_b[0])
    append_b(pack_bias_row(b2, 0))

    # Rows 180..323 & 324..467: P-Net Conv3 (288 rows, 2 passes of 16 ch), bias rows 2..3
    wgt_base_c3_p0 = len(cores_w[0])
    append_w(pack_weight_rows_for_pass(w3, 0))
    bias_c3_p0 = len(cores_b[0])
    append_b(pack_bias_row(b3, 0))

    wgt_base_c3_p1 = len(cores_w[0])
    append_w(pack_weight_rows_for_pass(w3, 16))
    bias_c3_p1 = len(cores_b[0])
    append_b(pack_bias_row(b3, 16))

    # Rows 468..499: P-Net Head 1 conv4_1 (32 rows), bias row 4
    wgt_base_h1 = len(cores_w[0])
    append_w(pack_weight_rows_for_pass(w4_1, 0))
    bias_h1 = len(cores_b[0])
    append_b(pack_bias_row(b4_1, 0))

    # Rows 500..531: P-Net Head 2 conv4_2 (32 rows), bias row 5
    wgt_base_h2 = len(cores_w[0])
    append_w(pack_weight_rows_for_pass(w4_2, 0))
    bias_h2 = len(cores_b[0])
    append_b(pack_bias_row(b4_2, 0))

    # Rows 532..535: RGB->Gray 1x1 conv [38, 75, 14] (4 rows), bias row 6
    wgt_base_gray = len(cores_w[0])
    w_gray = np.zeros((1, 3, 1, 1), dtype=np.int8)
    w_gray[0, :, 0, 0] = [38, 75, 14]
    append_w(pack_weight_rows_for_pass(w_gray, 0))
    bias_gray = len(cores_b[0])
    append_b(pack_bias_row(np.zeros(1, dtype=np.int32), 0))

    # Rows 536..768: Relocated Face-CNN weights & bias rows 7..11 (verbatim from verified Face-CNN hex)
    wgt_base_f0 = len(cores_w[0])
    bias_f0 = len(cores_b[0])
    for cid in range(4):
        w_lines = [l.strip() for l in open(HEX_DIR / f"weights_core{cid}.hex") if l.strip()]
        b_lines = [l.strip() for l in open(HEX_DIR / f"bias_core{cid}.hex") if l.strip()]
        assert len(w_lines) == 233, f"expected 233 rows in weights_core{cid}.hex"
        assert len(b_lines) == 5, f"expected 5 rows in bias_core{cid}.hex"
        cores_w[cid].extend(w_lines)
        cores_b[cid].extend(b_lines)

    assert len(cores_w[0]) == 769
    assert len(cores_b[0]) == 12

    for cid in range(4):
        (HEX_DIR / f"weights_cascade_core{cid}.hex").write_text("\n".join(cores_w[cid]) + "\n")
        (HEX_DIR / f"bias_cascade_core{cid}.hex").write_text("\n".join(cores_b[cid]) + "\n")

    # Assemble prog_cascade.s with Bank_A[2047] dispatcher:
    #   Bank_A[2047] == 0 -> stage1_pnet  (12x12x3 patch -> Bank_A[0]=H1, Bank_A[1]=H2 -> HALT)
    #   Bank_A[2047] == 1 -> stage2_rgb2gray -> Face-CNN M4 -> publish -> HALT
    asm_lines = [
        "# ==============================================================================",
        "# ProTENS-V V3.0/V3.4M Unified 4-Hex Cascade Microcode",
        "# Dispatch via Bank_A[2047]:",
        "#   0 -> Stage 1 P-Net (12x12x3) -> Bank_A[0]=conv4_1, Bank_A[1]=conv4_2, HALT",
        "#   1 -> Stage 2 RGB2Gray (28x28) + Stage 3 Face-CNN M4 -> publish, HALT",
        "# ==============================================================================",
        ".v3_mode wide",
        ".num_classes 6",
        "",
        "MASK_SET 0xFFFF",
        "SET_PRECISION 0",
        "LOAD r0, 2047",
        "MOVI r1, 1",
        "CMP r2, r0, r1",
        "BRANCH stage2_rgb2gray",
        "",
        "stage1_pnet:",
        "# LAYER 0: P-Net Conv1 12x12x3 -> 10x10x10 + MaxPool 2x2 -> 5x5x10 (A -> B)",
        f"QUANT_CONFIG {m0_1}, 19, relu",
        "MOVI r0, 0",
        "MOVI r1, 1",
        "AGU_CONFIG 0, r0, r1, 100",
        "CONV_CONFIG stride=1 pad=0 in=12 out=10 quarters=1 mode=3x3 m4=1",
        "POOL_CONFIG w=10 enable=1 base=0 mode=2x2",
        "MOVI r3, 4",
        "MOVI r4, 4",
        f"MOVI r2, {wgt_base_c1}",
        "AGU_CONFIG 1, r2, r3, 9",
        "AGU_CONFIG 2, r0, r4, 25",
        "MOVI r7, 25",
        "p0_tile_loop:",
        "    AGU_CONFIG 1, r2, r3, 9",
        f"    SYS_CLEAR {bias_c1}",
        "    MOVI r6, 9",
        "p0_k_loop:",
        "    SYS_LOAD 0, agu",
        "    SYS_START",
        "    AGU_ADV 0",
        "    AGU_ADV 1",
        "    LOOP r6, p0_k_loop",
        "    SYS_DRAIN 0, agu",
        "    AGU_ADV 2",
        "    LOOP r7, p0_tile_loop",
        "SYS_DRAIN 2046, toggle",
        "",
        "# LAYER 1: P-Net Conv2 5x5x10 -> 3x3x16 (B -> A)",
        "POOL_CONFIG w=10 enable=0 base=0",
        f"QUANT_CONFIG {m0_2}, 19, relu",
        "MOVI r0, 0",
        "MOVI r1, 1",
        "AGU_CONFIG 0, r0, r1, 9",
        "CONV_CONFIG stride=1 pad=0 in=5 out=3 quarters=4 mode=3x3 m4=1",
        "MOVI r3, 4",
        "MOVI r4, 4",
        f"MOVI r2, {wgt_base_c2}",
        "AGU_CONFIG 1, r2, r3, 36",
        "AGU_CONFIG 2, r0, r4, 3",
        "MOVI r7, 3",
        "p1_tile_loop:",
        "    AGU_CONFIG 1, r2, r3, 36",
        f"    SYS_CLEAR {bias_c2}",
        "    MOVI r6, 36",
        "p1_k_loop:",
        "    SYS_LOAD 0, agu",
        "    SYS_START",
        "    AGU_ADV 0",
        "    AGU_ADV 1",
        "    LOOP r6, p1_k_loop",
        "    SYS_DRAIN 0, agu",
        "    AGU_ADV 2",
        "    LOOP r7, p1_tile_loop",
        "SYS_DRAIN 2046, toggle",
        "",
        "# LAYER 2: P-Net Conv3 3x3x16 -> 1x1x32 (A -> B, 2 passes)",
        f"QUANT_CONFIG {m0_3}, 19, relu",
        "MOVI r0, 0",
        "MOVI r1, 1",
        "AGU_CONFIG 0, r0, r1, 1",
        "CONV_CONFIG stride=1 pad=0 in=3 out=1 quarters=4 mode=3x3",
        "MOVI r3, 4",
        "MOVI r4, 2",
        f"MOVI r2, {wgt_base_c3_p0}",
        "AGU_CONFIG 1, r2, r3, 36",
        "AGU_CONFIG 2, r0, r4, 1",
        f"SYS_CLEAR {bias_c3_p0}",
        "MOVI r6, 36",
        "p2_p0_k:",
        "    SYS_LOAD 0, agu",
        "    SYS_START",
        "    AGU_ADV 0",
        "    AGU_ADV 1",
        "    LOOP r6, p2_p0_k",
        "SYS_DRAIN 0, agu",
        "",
        "AGU_CONFIG 0, r0, r1, 1",
        "CONV_CONFIG stride=1 pad=0 in=3 out=1 quarters=4 mode=3x3",
        f"MOVI r2, {wgt_base_c3_p1}",
        "AGU_CONFIG 1, r2, r3, 36",
        "MOVI r5, 1",
        "AGU_CONFIG 2, r5, r4, 1",
        f"SYS_CLEAR {bias_c3_p1}",
        "MOVI r6, 36",
        "p2_p1_k:",
        "    SYS_LOAD 0, agu",
        "    SYS_START",
        "    AGU_ADV 0",
        "    AGU_ADV 1",
        "    LOOP r6, p2_p1_k",
        "SYS_DRAIN 0, agu",
        "SYS_DRAIN 2046, toggle",
        "",
        "# LAYER 3: P-Net Head 1 conv4_1 1x1x32 -> 1x1x2 (B -> Bank A[0], no toggle)",
        f"QUANT_CONFIG {m0_h1}, 19",
        "MOVI r0, 0",
        "MOVI r1, 1",
        "AGU_CONFIG 0, r0, r1, 1",
        "CONV_CONFIG stride=1 pad=0 in=1 out=1 quarters=4 mode=1x1",
        "MOVI r3, 4",
        "MOVI r4, 1",
        f"MOVI r2, {wgt_base_h1}",
        "AGU_CONFIG 1, r2, r3, 8",
        "AGU_CONFIG 2, r0, r4, 1",
        f"SYS_CLEAR {bias_h1}",
        "MOVI r6, 8",
        "p3_k:",
        "    SYS_LOAD 0, agu",
        "    SYS_START",
        "    AGU_ADV 0",
        "    AGU_ADV 1",
        "    LOOP r6, p3_k",
        "SYS_DRAIN 0, agu",
        "",
        "# LAYER 4: P-Net Head 2 conv4_2 1x1x32 -> 1x1x4 (B -> Bank A[1], publish, no toggle)",
        f"QUANT_CONFIG {m0_h2}, 19",
        "MOVI r0, 0",
        "MOVI r1, 1",
        "AGU_CONFIG 0, r0, r1, 1",
        "CONV_CONFIG stride=1 pad=0 in=1 out=1 quarters=4 mode=1x1",
        "MOVI r3, 4",
        "MOVI r4, 1",
        f"MOVI r2, {wgt_base_h2}",
        "AGU_CONFIG 1, r2, r3, 8",
        "AGU_CONFIG 2, r1, r4, 1",
        f"SYS_CLEAR {bias_h2}",
        "MOVI r6, 8",
        "p4_k:",
        "    SYS_LOAD 0, agu",
        "    SYS_START",
        "    AGU_ADV 0",
        "    AGU_ADV 1",
        "    LOOP r6, p4_k",
        "SYS_DRAIN 0, agu, publish",
        "HALT",
        "",
        "stage2_rgb2gray:",
        "# LAYER 5: RGB->Gray 28x28x3 -> 28x28x1 (A -> B, weights=[38,75,14], shift=7, M0=1)",
        "QUANT_CONFIG 1, 7",
        "MOVI r0, 0",
        "MOVI r1, 1",
        "AGU_CONFIG 0, r0, r1, 784",
        "CONV_CONFIG stride=1 pad=0 in=28 out=28 quarters=1 mode=1x1",
        "MOVI r3, 4",
        "MOVI r4, 1",
        f"MOVI r2, {wgt_base_gray}",
        "AGU_CONFIG 1, r2, r3, 1",
        "AGU_CONFIG 2, r0, r4, 784",
        "MOVI r7, 784",
        "g0_tile_loop:",
        "    AGU_CONFIG 1, r2, r3, 1",
        f"    SYS_CLEAR {bias_gray}",
        "    SYS_LOAD 0, agu",
        "    SYS_START",
        "    AGU_ADV 0",
        "    AGU_ADV 1",
        "    SYS_DRAIN 0, agu",
        "    AGU_ADV 2",
        "    LOOP r7, g0_tile_loop",
        "SYS_DRAIN 2046, toggle",
        "",
        f"# LAYER 6: Face-CNN Conv1 28x28x1 -> 26x26x8 (wgt={wgt_base_f0}, bias={bias_f0})",
        "QUANT_CONFIG 1049, 19, relu",
        "MOVI r0, 0",
        "MOVI r1, 1",
        "AGU_CONFIG 0, r0, r1, 676",
        "CONV_CONFIG stride=1 pad=0 in=28 out=26 quarters=1 mode=3x3 m4=1",
        "MOVI r3, 1",
        "MOVI r4, 4",
        f"MOVI r2, {wgt_base_f0}",
        "AGU_CONFIG 1, r2, r3, 9",
        "AGU_CONFIG 2, r0, r4, 169",
        "MOVI r7, 169",
        "f0_tile_loop:",
        "    AGU_CONFIG 1, r2, r3, 9",
        f"    SYS_CLEAR {bias_f0}",
        "    MOVI r6, 9",
        "f0_k_loop:",
        "    SYS_LOAD 0, agu",
        "    SYS_START",
        "    AGU_ADV 0",
        "    AGU_ADV 1",
        "    LOOP r6, f0_k_loop",
        "    SYS_DRAIN 0, agu",
        "    AGU_ADV 2",
        "    LOOP r7, f0_tile_loop",
        "SYS_DRAIN 2046, toggle",
        "",
        f"# LAYER 7: Face-CNN Conv2 26x26x8 -> 24x24x8 + MaxPool 2x2 (wgt={wgt_base_f0+9}, bias={bias_f0+1})",
        "QUANT_CONFIG 627, 19, relu",
        "MOVI r0, 0",
        "MOVI r1, 1",
        "AGU_CONFIG 0, r0, r1, 576",
        "CONV_CONFIG stride=1 pad=0 in=26 out=24 quarters=2 mode=3x3 m4=1",
        "POOL_CONFIG w=24 enable=1 base=0 mode=2x2",
        "MOVI r3, 4",
        "MOVI r4, 4",
        f"MOVI r2, {wgt_base_f0 + 9}",
        "AGU_CONFIG 1, r2, r3, 18",
        "AGU_CONFIG 2, r0, r4, 144",
        "MOVI r7, 144",
        "f1_tile_loop:",
        "    AGU_CONFIG 1, r2, r3, 18",
        f"    SYS_CLEAR {bias_f0 + 1}",
        "    MOVI r6, 18",
        "f1_k_loop:",
        "    SYS_LOAD 0, agu",
        "    SYS_START",
        "    AGU_ADV 0",
        "    AGU_ADV 1",
        "    LOOP r6, f1_k_loop",
        "    SYS_DRAIN 0, agu",
        "    AGU_ADV 2",
        "    LOOP r7, f1_tile_loop",
        "SYS_DRAIN 2046, toggle",
        "",
        f"# LAYER 8: Face-CNN Conv3 12x12x8 -> 10x10x8 (wgt={wgt_base_f0+81}, bias={bias_f0+2})",
        "POOL_CONFIG w=24 enable=0 base=0",
        "QUANT_CONFIG 1884, 19, relu",
        "MOVI r0, 0",
        "MOVI r1, 1",
        "AGU_CONFIG 0, r0, r1, 100",
        "CONV_CONFIG stride=1 pad=0 in=12 out=10 quarters=2 mode=3x3 m4=1",
        "MOVI r3, 4",
        "MOVI r4, 4",
        f"MOVI r2, {wgt_base_f0 + 81}",
        "AGU_CONFIG 1, r2, r3, 18",
        "AGU_CONFIG 2, r0, r4, 25",
        "MOVI r7, 25",
        "f2_tile_loop:",
        "    AGU_CONFIG 1, r2, r3, 18",
        f"    SYS_CLEAR {bias_f0 + 2}",
        "    MOVI r6, 18",
        "f2_k_loop:",
        "    SYS_LOAD 0, agu",
        "    SYS_START",
        "    AGU_ADV 0",
        "    AGU_ADV 1",
        "    LOOP r6, f2_k_loop",
        "    SYS_DRAIN 0, agu",
        "    AGU_ADV 2",
        "    LOOP r7, f2_tile_loop",
        "SYS_DRAIN 2046, toggle",
        "",
        f"# LAYER 9: Face-CNN Conv4 + MaxPool 2x2 + GAP (wgt={wgt_base_f0+153}, bias={bias_f0+3})",
        "QUANT_CONFIG 2983, 19, relu",
        "MOVI r0, 0",
        "MOVI r1, 1",
        "AGU_CONFIG 0, r0, r1, 64",
        "CONV_CONFIG stride=1 pad=0 in=10 out=8 quarters=2 mode=3x3 m4=1",
        "POOL_CONFIG w=8 enable=1 base=0 mode=2x2",
        "GAP_SCALE m0=4096",
        "GAP_CONFIG n=16 base=0 enable=1",
        "MOVI r3, 4",
        "MOVI r4, 4",
        f"MOVI r2, {wgt_base_f0 + 153}",
        "AGU_CONFIG 1, r2, r3, 18",
        "AGU_CONFIG 2, r0, r4, 16",
        "MOVI r7, 16",
        "f3_tile_loop:",
        "    AGU_CONFIG 1, r2, r3, 18",
        f"    SYS_CLEAR {bias_f0 + 3}",
        "    MOVI r6, 18",
        "f3_k_loop:",
        "    SYS_LOAD 0, agu",
        "    SYS_START",
        "    AGU_ADV 0",
        "    AGU_ADV 1",
        "    LOOP r6, f3_k_loop",
        "    SYS_DRAIN 0, agu",
        "    AGU_ADV 2",
        "    LOOP r7, f3_tile_loop",
        "SYS_DRAIN 2046, toggle",
        "",
        f"# LAYER 10: Face-CNN Dense 8 -> 6 (wgt={wgt_base_f0+225}, bias={bias_f0+4})",
        "POOL_CONFIG w=8 enable=0 base=0",
        "GAP_CONFIG n=16 base=0 enable=0",
        "QUANT_CONFIG 5364, 19",
        "MOVI r0, 0",
        "MOVI r1, 1",
        "MOVI r3, 4",
        "AGU_CONFIG 0, r0, r1, 8",
        "CONV_CONFIG stride=1 pad=0 in=1 out=1 quarters=2 mode=1x1",
        f"MOVI r2, {wgt_base_f0 + 225}",
        "AGU_CONFIG 1, r2, r3, 2",
        "MOVI r5, 0",
        "AGU_CONFIG 2, r5, r1, 1",
        f"SYS_CLEAR {bias_f0 + 4}",
        "SYS_LOAD 0, agu",
        "SYS_START",
        "AGU_ADV 0",
        "AGU_ADV 1",
        "SYS_LOAD 0, agu",
        "SYS_START",
        "AGU_ADV 0",
        "AGU_ADV 1",
        "SYS_DRAIN 0, publish",
        "HALT",
    ]

    asm_text = "\n".join(asm_lines) + "\n"
    words, meta, _ = protensv_asm.assemble(asm_text)

    (HEX_DIR / "prog_cascade.s").write_text(asm_text)
    hex_text = "\n".join(f"{w:08X}" for w in words) + "\n"
    (HEX_DIR / "prog_cascade.hex").write_text(hex_text)
    (HEX_DIR / "program.hex").write_text(hex_text)

    info = {
        "n_instr": len(words),
        "wgt_rows": len(cores_w[0]),
        "bias_rows": len(cores_b[0]),
        "pnet_m0": [m0_1, m0_2, m0_3, m0_h1, m0_h2],
        "pnet_scales": [S_OUT_C1, S_OUT_C2, S_OUT_C3, S_OUT_H1, S_OUT_H2],
    }
    (HEX_DIR / "prog_cascade_meta.json").write_text(json.dumps(info, indent=2) + "\n")
    if not args.quiet:
        print(f"Built 4-hex cascade package:")
        print(f"  Program : {HEX_DIR / 'prog_cascade.hex'} ({len(words)} instrs)")
        print(f"  Weights : {HEX_DIR / 'weights_cascade_core0..3.hex'} ({len(cores_w[0])}/1024 rows)")
        print(f"  Biases  : {HEX_DIR / 'bias_cascade_core0..3.hex'} ({len(cores_b[0])}/32 rows)")
        print(f"  P-Net M0: {info['pnet_m0']}")


if __name__ == "__main__":
    main()
