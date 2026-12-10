#!/usr/bin/env python3
"""
ProTENS-V Standardized Automated Model Compiler (V2 & V3 Targets).

Replaces ad-hoc manual assembly prompting with a repeatable PyTorch-to-silicon
compilation pipeline:
  1. Traces any sequential PyTorch nn.Module (Conv2d, BatchNorm2d/1d, ReLU,
     MaxPool2d/AvgPool2d, Flatten, Linear) using a sample tensor.
  2. Folds BatchNorm parameters directly into Conv/Linear weights & biases.
  3. Calibrates symmetric INT8 quantization scales and hardware M0/shift pairs.
  4. Selects (or validates) compilation profile:
       - "pl_autonomous": Compiles an end-to-end single-launch program.asm +
         program.hex (zero CPU intervention between layers) for supported
         spatial CNN topologies and arbitrary-depth Dense MLPs.
       - "host_tiled": Compiles ANY arbitrary CNN/MLP into per-layer/tiled
         4-core BRAM hex packages + hardware GEMM kernels (QUANT_CONFIG baked
         in) for PS+PL execution via run_compiled_model.py.
  5. Packs 4-core weights_core0..3.hex, bias_core0..3.hex, sample input hex
     vectors, model_manifest.json, and bit-exact INT8 golden traces.
"""

import argparse
import importlib.util
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

COMPILER_DIR = os.path.dirname(os.path.abspath(__file__))
if COMPILER_DIR not in sys.path:
    sys.path.insert(0, COMPILER_DIR)

import asm  # noqa: E402

HW_PROFILES: Dict[str, Dict[str, Any]] = {
    "v2": {
        "name": "ProTENS-V V2.0 (XC7Z020 Balanced)",
        "act_bank_rows": 512,
        "wgt_depth": 1024,
        "bias_depth": 32,
        "max_prog_words": 1024,
        "has_fc_row_offset": False,
        "reg_version_min": 0x00020000,
    },
    "v3": {
        "name": "ProTENS-V V3.0 (XC7Z020 Expanded BRAM: 2x Act, 4x Wgt)",
        "act_bank_rows": 1024,
        "wgt_depth": 4096,
        "bias_depth": 32,
        "max_prog_words": 1024,
        "has_fc_row_offset": True,
        "reg_version_min": 0x00030000,
    },
}


# ---------------------------------------------------------------------------
# Quantization & Folding Math (matches silicon requantizer & train pipeline)
# ---------------------------------------------------------------------------

def fold_conv_or_linear_bn(layer: nn.Module, bn: Optional[nn.Module]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuses BatchNorm2d/1d into Conv2d or Linear weights and biases."""
    w = layer.weight.detach().clone().float()
    b = (
        layer.bias.detach().clone().float()
        if layer.bias is not None
        else torch.zeros(w.shape[0], dtype=torch.float32)
    )
    if bn is None:
        return w, b

    with torch.no_grad():
        gamma = bn.weight.detach().float() if bn.weight is not None else torch.ones_like(b)
        beta = bn.bias.detach().float() if bn.bias is not None else torch.zeros_like(b)
        mean = bn.running_mean.detach().float()
        var = bn.running_var.detach().float()
        alpha = gamma / torch.sqrt(var + bn.eps)
        shape = [-1] + [1] * (w.ndim - 1)
        w_folded = w * alpha.view(*shape)
        b_folded = (b - mean) * alpha + beta
    return w_folded, b_folded


def compute_m0_and_shift(scale_ratio: float) -> Tuple[int, int]:
    """Computes unsigned 16-bit M0 and 5-bit right-shift for hardware drain."""
    if scale_ratio <= 0.0:
        return 0, 0
    mantissa, exp = math.frexp(scale_ratio)
    m0 = int(round(mantissa * 32768.0))
    if m0 == 32768:
        m0 = 32767
    shift = 15 - exp
    while shift < 0:
        shift += 1
        m0 *= 2
    while shift > 31:
        shift -= 1
        m0 = (m0 + 1) // 2
    return max(0, min(65535, m0)), max(0, min(31, shift))


def hw_requantize(acc_int32: int, m0: int, shift_n: int, relu: bool) -> int:
    """Bit-exact replica of systolic_core_execute ST_DRAIN_MUL -> SHIFT -> SAT."""
    prod = int(acc_int32) * int(m0)
    if shift_n > 0:
        prod = (prod + (1 << (shift_n - 1))) >> shift_n
    if relu and prod < 0:
        prod = 0
    return max(-128, min(127, prod))


# ---------------------------------------------------------------------------
# Graph Tracing & Structural Extraction
# ---------------------------------------------------------------------------

def _trace_module_sequence(model: nn.Module, sample_x: torch.Tensor) -> List[Dict[str, Any]]:
    """Records leaf layers executed in forward pass along with I/O shapes."""
    events: List[Dict[str, Any]] = []
    handles = []

    supported_leaves = (
        nn.Conv2d,
        nn.BatchNorm2d,
        nn.Linear,
        nn.BatchNorm1d,
        nn.ReLU,
        nn.ReLU6,
        nn.Flatten,
        nn.MaxPool2d,
        nn.AvgPool2d,
    )

    def make_hook(name: str, mod: nn.Module):
        def hook(_m, inp, out):
            x_in = inp[0] if isinstance(inp, tuple) else inp
            events.append({
                "name": name,
                "module": mod,
                "in_shape": tuple(int(d) for d in x_in.shape),
                "out_shape": tuple(int(d) for d in out.shape),
            })
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, supported_leaves):
            handles.append(mod.register_forward_hook(make_hook(name, mod)))

    model.eval()
    with torch.no_grad():
        _ = model(sample_x)

    for h in handles:
        h.remove()

    # Check if Flatten was performed manually via x.view(...) inside forward()
    # when transitioning from 4D NCHW to 2D Linear.
    fused: List[Dict[str, Any]] = []
    i = 0
    last_spatial_shape: Optional[Tuple[int, ...]] = None

    while i < len(events):
        ev = events[i]
        mod = ev["module"]

        if isinstance(mod, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)):
            last_spatial_shape = ev["out_shape"]

        if isinstance(mod, nn.Flatten):
            i += 1
            continue

        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            bn_mod = None
            relu_flag = False
            j = i + 1
            if j < len(events) and isinstance(events[j]["module"], (nn.BatchNorm2d, nn.BatchNorm1d)):
                bn_mod = events[j]["module"]
                j += 1
            if j < len(events) and isinstance(events[j]["module"], (nn.ReLU, nn.ReLU6)):
                relu_flag = True
                j += 1

            w_fold, b_fold = fold_conv_or_linear_bn(mod, bn_mod)
            op_kind = "conv" if isinstance(mod, nn.Conv2d) else "fc"
            entry: Dict[str, Any] = {
                "name": ev["name"].replace(".", "_") or f"layer_{len(fused)}",
                "op": op_kind,
                "in_shape": ev["in_shape"],
                "out_shape": ev["out_shape"],
                "w_float": w_fold,
                "b_float": b_fold,
                "relu": relu_flag,
                "bn_folded": bn_mod is not None,
            }
            if isinstance(mod, nn.Conv2d):
                entry.update({
                    "kernel_size": tuple(mod.kernel_size),
                    "stride": tuple(mod.stride),
                    "padding": tuple(mod.padding),
                    "dilation": tuple(mod.dilation),
                    "groups": mod.groups,
                    "pre_spatial_shape": None,
                })
                if mod.groups != 1 or mod.dilation != (1, 1):
                    raise ValueError(
                        f"Layer '{ev['name']}': groups={mod.groups}, dilation={mod.dilation} "
                        "not supported by current ProTENS-V compiler."
                    )
            else:
                entry["pre_spatial_shape"] = last_spatial_shape
                last_spatial_shape = None
            fused.append(entry)
            i = j
        elif isinstance(mod, (nn.MaxPool2d, nn.AvgPool2d)):
            pool_kind = "maxpool" if isinstance(mod, nn.MaxPool2d) else "avgpool"
            ks = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size, mod.kernel_size)
            st = mod.stride if isinstance(mod.stride, tuple) else (mod.stride, mod.stride)
            pd = mod.padding if isinstance(mod.padding, tuple) else (mod.padding, mod.padding)
            fused.append({
                "name": ev["name"].replace(".", "_") or f"pool_{len(fused)}",
                "op": pool_kind,
                "in_shape": ev["in_shape"],
                "out_shape": ev["out_shape"],
                "kernel_size": ks,
                "stride": st,
                "padding": pd,
                "relu": False,
                "bn_folded": False,
            })
            i += 1
        else:
            i += 1

    return fused


# ---------------------------------------------------------------------------
# Hardware Layout Translators (NCHW -> HWC & 4-Core Row Packing)
# ---------------------------------------------------------------------------

def align_linear_weights_for_hw(
    w_float: torch.Tensor, pre_spatial_shape: Optional[Tuple[int, ...]]
) -> Tuple[torch.Tensor, int]:
    """
    If a Linear layer consumes flattened output of a 4D spatial layer (N, C, H, W),
    hardware holds activations in row-major (H, W, C_pad16). Permutes weights
    from PyTorch (Out, C, H, W) to hardware (Out, H, W, C_pad16) and pads channels
    to 16 when needed.
    """
    out_f, in_f = w_float.shape
    if pre_spatial_shape is None:
        return w_float, in_f

    _, c, h, w = pre_spatial_shape
    if c * h * w != in_f:
        return w_float, in_f

    w4 = w_float.view(out_f, c, h, w)
    # In hardware Shared Activation RAM, spatial rows align channels modulo 16
    c_hw = 16 if c < 16 else ((c + 15) // 16) * 16
    if c_hw != c:
        w4_pad = torch.zeros((out_f, c_hw, h, w), dtype=w4.dtype)
        w4_pad[:, :c, :, :] = w4
    else:
        w4_pad = w4
    w_hw = w4_pad.permute(0, 2, 3, 1).contiguous().view(out_f, h * w * c_hw)
    return w_hw, h * w * c_hw


def pack_dense_or_im2col_weights_4core(
    w_int8: np.ndarray, k_in: int, n_out: int, cols_per_strip: int = 16
) -> Tuple[List[List[str]], int]:
    """
    Packs a (N_out, K_in) signed INT8 weight matrix into ProTENS-V 4-core
    column-major BRAM rows (16 bytes/row = 32 hex chars).
    cols_per_strip=16 packs all 4 PE cols/core (pl_autonomous bank drain);
    cols_per_strip=8  packs 2 PE cols/core matching REG_LOGIT_0..7 (host_tiled).
    """
    assert cols_per_strip in (8, 16), f"Unsupported cols_per_strip={cols_per_strip}"
    active_cols = cols_per_strip // 4
    k_pad4 = ((k_in + 3) // 4) * 4
    n_strips = (n_out + cols_per_strip - 1) // cols_per_strip
    rows_per_core: List[List[str]] = [[], [], [], []]

    w_padded = np.zeros((n_strips * cols_per_strip, k_pad4), dtype=np.int8)
    w_padded[:n_out, :k_in] = w_int8

    for strip in range(n_strips):
        out_base = strip * cols_per_strip
        for k in range(k_pad4):
            for core in range(4):
                row_bytes = bytearray(16)
                for col in range(active_cols):
                    ch = out_base + core + 4 * col
                    val = int(w_padded[ch, k])
                    row_bytes[col] = val & 0xFF
                rows_per_core[core].append(row_bytes[::-1].hex())

    return rows_per_core, n_strips


def pack_conv_weights_4core(
    w_ohwi: np.ndarray, k_total_rows: int
) -> List[List[str]]:
    """
    Packs Conv weights reshaped as (C_out, K_real) into exactly k_total_rows
    128-bit weight rows per core (only 1 output strip, C_out <= 16).
    For Conv2/Conv3, weights follow point (ky, kx) -> channel chunk order matching
    hardware AGU c2_p / c3_p indexing.
    """
    c_out, k_h, k_w, c_in = w_ohwi.shape
    assert c_out <= 16, "Single-strip hardware Conv AGU supports <= 16 output channels"
    flat = np.zeros((16, k_total_rows), dtype=np.int8)

    if k_total_rows == 9:
        # Conv1: 3x3 x 1 -> 9 consecutive taps
        flat[:c_out, :9] = w_ohwi.reshape(c_out, 9)
    else:
        # Conv2 (72 rows: 9 points * 8 ch) or Conv3 (144 rows: 9 points * 16 ch)
        c_slot = 8 if k_total_rows == 72 else 16
        idx = 0
        for ky in range(k_h):
            for kx in range(k_w):
                for ci in range(c_slot):
                    if ci < c_in:
                        flat[:c_out, idx] = w_ohwi[:, ky, kx, ci]
                    idx += 1

    rows_per_core: List[List[str]] = [[], [], [], []]
    for k in range(k_total_rows):
        for core in range(4):
            row_bytes = bytearray(16)
            for col in range(4):
                ch = core + 4 * col
                row_bytes[col] = int(flat[ch, k]) & 0xFF
            rows_per_core[core].append(row_bytes[::-1].hex())
    return rows_per_core


def pack_biases_4core(b_int32: np.ndarray, n_out: int, cols_per_strip: int = 16) -> List[List[str]]:
    """
    Packs N_out INT32 biases into ceil(N_out/cols_per_strip) 512-bit bias rows per core.
    Each core stores 4 INT32 values [col3, col2, col1, col0] replicated 4x for PE rows 0..3.
    """
    assert cols_per_strip in (8, 16)
    active_cols = cols_per_strip // 4
    n_strips = (n_out + cols_per_strip - 1) // cols_per_strip
    bias_rows: List[List[str]] = [[], [], [], []]

    for strip in range(n_strips):
        out_base = strip * cols_per_strip
        for core in range(4):
            q_hex = ""
            for col in reversed(range(4)):
                if col < active_cols:
                    ch = out_base + core + 4 * col
                    val = int(b_int32[ch]) if ch < n_out else 0
                else:
                    val = 0
                q_hex += f"{val & 0xFFFFFFFF:08x}"
            bias_rows[core].append(q_hex * 4)  # 4 PE rows x 128b = 512 bits (128 hex chars)
    return bias_rows


# ---------------------------------------------------------------------------
# Topology Classifier (pl_autonomous vs host_tiled)
# ---------------------------------------------------------------------------

def detect_pl_autonomous_capability(
    q_layers: List[Dict[str, Any]], profile: Dict[str, Any]
) -> Tuple[bool, str, str]:
    """
    Checks whether the extracted graph runs 100% autonomously inside ProTENS-V PL
    microcode without intermediate CPU handoff.
    Returns (supported, kind, reason) where kind in {"mlp", "mnist_cnn", "unsupported"}.
    """
    if not q_layers:
        return False, "unsupported", "Model contains zero Conv/Linear layers."

    if any(lyr["op"] in ("maxpool", "avgpool") for lyr in q_layers):
        return False, "unsupported", "Pooling layers require host_tiled PS execution."

    ops = [lyr["op"] for lyr in q_layers]

    # Case 1: Pure Multi-Layer Perceptron (all Dense / Linear layers)
    if all(op == "fc" for op in ops):
        max_k = max(lyr["k_in_hw"] for lyr in q_layers)
        if not profile["has_fc_row_offset"] and (max_k > 256):
            return (
                False,
                "unsupported",
                f"V2 FC AGU lacks row-base offset for K_in={max_k} > 256 (supported natively on V3 or V2 host_tiled).",
            )
        if max_k > profile["act_bank_rows"] * 16:
            return False, "unsupported", f"Input features {max_k} exceed activation bank width."
        return True, "mlp", f"Multi-layer Dense MLP ({len(q_layers)} layers) fits autonomous PL execution."

    # Case 2: Spatial CNN followed by Dense tail (hardware spatial AGUs)
    first_fc = next((idx for idx, op in enumerate(ops) if op == "fc"), len(ops))
    conv_part = q_layers[:first_fc]
    fc_part = q_layers[first_fc:]

    if any(op == "conv" for op in ops[first_fc:]):
        return False, "unsupported", "Conv layers appearing after Linear require host_tiled mode."

    if not (1 <= len(conv_part) <= 3):
        return False, "unsupported", f"{len(conv_part)} Conv layers exceeds hardcoded spatial AGU count (1..3)."

    # Validate exact spatial AGU geometries wired into systolic_core_execute.v
    expected_specs = [
        (1, 28, 28, 1, 16, 3, 2, 1),   # Conv1 (pre-packed 196 rows)
        (2, 14, 14, 8, 16, 3, 2, 1),   # Conv2 (c2_iy*14 + c2_ix, c2_q in 0..1 -> C_in <= 8)
        (3, 7, 7, 16, 16, 3, 2, 1),    # Conv3 (c3_iy*7 + c3_ix, c3_q in 0..3 -> C_in <= 16)
    ]
    for idx, conv in enumerate(conv_part):
        agu_id, eh, ew, max_cin, max_cout, ek, es, ep = expected_specs[idx]
        _, cin, h, w = conv["in_shape"]
        cout = conv["out_shape"][1]
        if (h, w) != (eh, ew) or tuple(conv["kernel_size"]) != (ek, ek) or tuple(conv["stride"]) != (es, es) or tuple(conv["padding"]) != (ep, ep):
            return (
                False,
                "unsupported",
                f"Conv layer '{conv['name']}' shape ({cin},{h},{w}) k={conv['kernel_size']} "
                f"s={conv['stride']} p={conv['padding']} does not match HW AGU #{agu_id}; using host_tiled.",
            )
        if cin > max_cin or cout > max_cout:
            return (
                False,
                "unsupported",
                f"Conv layer '{conv['name']}' channels {cin}->{cout} exceed HW AGU #{agu_id} max {max_cin}->{max_cout}; using host_tiled.",
            )

    for fc in fc_part:
        if not profile["has_fc_row_offset"] and fc["k_in_hw"] > 256:
            return (
                False,
                "unsupported",
                f"Linear layer '{fc['name']}' has K_in={fc['k_in_hw']} > 256 without V3 row offset; using host_tiled.",
            )

    return True, "mnist_cnn", f"{len(conv_part)}-Conv + {len(fc_part)}-FC network matches native HW AGUs."


# ---------------------------------------------------------------------------
# Automatic Microcode Emitter (pl_autonomous) & Kernel Emitter (host_tiled)
# ---------------------------------------------------------------------------

def _emit_conv_tile_body(
    lines: List[str],
    layer_idx: int,
    agu_mode: int,
    wgt_base: int,
    bias_row: int,
    drain_flags: int,
    label_prefix: str,
) -> None:
    """Emits instructions for one spatial output pixel in Conv1/Conv2/Conv3."""
    if agu_mode == 196:
        # Conv1: 9 taps -> chunks 4, 4, 1 (reset weight AGU per tile)
        lines.append(f"    MOVI r5, {wgt_base}")
        lines.append("    AGU_CONFIG 1, r5, r1, 9")
        lines.append(f"    SYS_CLEAR {bias_row}")
        for k_len, adv in [(4, True), (4, True), (1, False)]:
            lines.append(f"    SYS_LOAD_AGU {k_len}")
            lines.append("    SYS_START")
            if adv:
                lines.append("    AGU_ADV 0")
                lines.append("    AGU_ADV 1")
    else:
        num_chunks = 18 if agu_mode == 49 else 36
        wgt_rows = num_chunks * 4
        lines.append(f"    MOVI r5, {wgt_base}")
        lines.append(f"    AGU_CONFIG 1, r5, r1, {wgt_rows}")
        lines.append(f"    SYS_CLEAR {bias_row}")
        lines.append(f"    MOVI r6, {num_chunks}")
        lbl = f"{label_prefix}_k_loop"
        lines.append(f"{lbl}:")
        lines.append("    SYS_LOAD_AGU 4")
        lines.append("    SYS_START")
        lines.append("    AGU_ADV 0")
        lines.append("    AGU_ADV 1")
        lines.append(f"    LOOP r6, {lbl}")

    lines.append(f"    SYS_DRAIN_AGU 0x{drain_flags:X}")


def _emit_dense_layer_asm(
    lines: List[str],
    lyr: Dict[str, Any],
    wgt_base: int,
    bias_row: int,
    is_final_layer: bool,
    has_fc_row_offset: bool,
    layer_idx: int,
    unroll_fc_loops: bool = False,
) -> int:
    """
    Emits autonomous Dense/Linear execution microcode.
    Supports arbitrarily many output strips (16 ch/strip) and multi-256 K chunks on V3.
    Returns bank toggles executed (0 or 1).
    """
    k_in = lyr["k_in_hw"]
    n_out = lyr["out_features"]
    n_strips = (n_out + 15) // 16
    k_pad4 = ((k_in + 3) // 4) * 4
    wgt_rows_per_strip = k_pad4

    lines.append(f"; --- Dense Layer {layer_idx}: {lyr['name']} ({k_in} -> {n_out}, relu={int(lyr['relu'])}) ---")
    lines.append(f"    QUANT_CONFIG {lyr['shift']}, {lyr['m0']}, {int(lyr['relu'])}")
    lines.append("    MOVI r0, 0")
    lines.append("    MOVI r1, 4")
    lines.append("    MOVI r3, 1")
    lines.append("    AGU_CONFIG 2, r0, r3, 1")

    num_256_blks = (k_pad4 + 255) // 256
    toggled = 0

    for strip in range(n_strips):
        strip_wgt_base = wgt_base + strip * wgt_rows_per_strip
        strip_bias_row = bias_row + strip
        is_last_strip = (strip == n_strips - 1)

        if is_final_layer and is_last_strip and n_out <= 16:
            # Final single-strip classifier writes to Bank & publishes to global_argmax
            drain_flag = 0x10000
        elif not is_final_layer and is_last_strip:
            drain_flag = 0x8000
            toggled = 1
        elif is_final_layer and is_last_strip:
            # Wide final layer (>16 logits): drain last strip cleanly without flipping away previous rows
            drain_flag = 0x10000
        else:
            drain_flag = 0x0

        lines.append(f"    SYS_CLEAR {strip_bias_row}")
        lines.append(f"    MOVI r5, {strip_wgt_base}")
        lines.append(f"    AGU_CONFIG 1, r5, r1, {wgt_rows_per_strip}")

        for blk in range(num_256_blks):
            rem_k = min(256, k_pad4 - blk * 256)
            sub_chunks = (rem_k + 3) // 4
            lines.append("    AGU_CONFIG 0, r0, r0, 64")
            if blk > 0:
                if not has_fc_row_offset:
                    raise RuntimeError("FC layer > 256 inputs requires V3 hardware (agu_rowadv).")
                row_off = blk * 16
                lines.append(f"    MOVI r4, {row_off}")
                lines.append("    AGU_CFG2 0, r4, 0")
            if unroll_fc_loops and sub_chunks <= 16:
                for _ in range(sub_chunks):
                    lines.extend(["    SYS_LOAD_AGU 4", "    SYS_START", "    AGU_ADV 0", "    AGU_ADV 1"])
            else:
                lbl = f"L{layer_idx}_s{strip}_b{blk}"
                lines.append(f"    MOVI r6, {sub_chunks}")
                lines.append(f"{lbl}:")
                lines.append("    SYS_LOAD_AGU 4")
                lines.append("    SYS_START")
                lines.append("    AGU_ADV 0")
                lines.append("    AGU_ADV 1")
                lines.append(f"    LOOP r6, {lbl}")

        lines.append(f"    SYS_DRAIN_AGU 0x{drain_flag:X}")
        if not is_last_strip:
            lines.append("    AGU_ADV 2")

    return toggled


def generate_pl_autonomous_program(
    q_layers: List[Dict[str, Any]],
    has_fc_row_offset: bool,
    unroll_fc_loops: bool = False,
) -> Tuple[str, int, int]:
    """
    Generates complete end-to-end ProTENS-V assembly program for autonomous PL execution.
    Returns (asm_text, final_out_bank, toggle_count).
    """
    lines: List[str] = [
        "; Auto-generated by ProTENS-V auto_model_compiler.py (Zero manual ASM)",
        ".slot 0",
        "    MASK_SET 0xFFFF",
        "    SET_PRECISION 0",
        "",
    ]
    toggles = 0

    for idx, lyr in enumerate(q_layers):
        is_final = (idx == len(q_layers) - 1)
        if lyr["op"] == "conv":
            # Map Conv index 0,1,2 -> AGU spatial modes 196, 49, 16
            agu_modes = [196, 49, 16]
            agu_mode = agu_modes[idx]
            lines.append(f"; --- Conv Layer {idx}: {lyr['name']} (mode={agu_mode}, relu={int(lyr['relu'])}) ---")
            lines.append(f"    QUANT_CONFIG {lyr['shift']}, {lyr['m0']}, {int(lyr['relu'])}")
            lines.append("    MOVI r0, 0")
            lines.append("    MOVI r1, 4")
            lines.append("    MOVI r3, 1")
            lines.append(f"    AGU_CONFIG 0, r0, r0, {agu_mode}")
            lines.append(f"    AGU_CONFIG 2, r0, r3, {agu_mode}")
            if agu_mode > 1:
                lines.append(f"    MOVI r4, {agu_mode - 1}")
                tile_lbl = f"L{idx}_tile_loop"
                lines.append(f"{tile_lbl}:")
                _emit_conv_tile_body(
                    lines, idx, agu_mode, lyr["wgt_base"], lyr["bias_row"], 0, f"L{idx}_main"
                )
                lines.append("    AGU_ADV 2")
                lines.append(f"    LOOP r4, {tile_lbl}")
            # Final spatial tile performs bank toggle or publish
            final_flag = 0x10000 if is_final else 0x8000
            _emit_conv_tile_body(
                lines, idx, agu_mode, lyr["wgt_base"], lyr["bias_row"], final_flag, f"L{idx}_last"
            )
            if not is_final:
                toggles += 1
            lines.append("")
        else:
            toggled = _emit_dense_layer_asm(
                lines, lyr, lyr["wgt_base"], lyr["bias_row"], is_final, has_fc_row_offset, idx, unroll_fc_loops
            )
            toggles += toggled
            lines.append("")

    last_out = q_layers[-1]["out_features"]
    if last_out <= 16:
        lines.append("    LOAD_OUT r6, 0")
        lines.append("    ARGMAX r7, r6")
    lines.append("    HALT")

    # After T toggles (starting bank_sel=0), writes always land at ~bank_sel
    final_out_bank = (toggles + 1) % 2
    return "\n".join(lines) + "\n", final_out_bank, toggles


def generate_gemm_layer_asm(
    k_tile: int,
    wgt_base: int,
    bias_row: int,
    m0: int,
    shift: int,
    relu: bool,
    has_fc_row_offset: bool = False,
) -> Tuple[str, int, int]:
    """
    Generates a fast single-pass 16-col systolic GEMM kernel with baked quantization.
    Supports >256 features natively on V3 via AGU_CFG2 chunking.
    Returns (asm_text, patch_wgt_pc, patch_bias_pc).
    """
    k_pad4 = ((k_tile + 3) // 4) * 4
    num_256_blks = (k_pad4 + 255) // 256
    if num_256_blks > 1 and not has_fc_row_offset:
        raise RuntimeError(f"k_tile={k_tile} > 256 in single-pass kernel requires V3 agu_rowadv.")

    lines = [
        "; Auto-generated hardware GEMM layer kernel",
        ".slot 0",
        "    MASK_SET 0xFFFF",           # PC 0
        "    SET_PRECISION 0",           # PC 1
        f"    QUANT_CONFIG {shift}, {m0}, {int(relu)}",  # PC 2
        "    MOVI r0, 0",                # PC 3
        "    MOVI r1, 4",                # PC 4
        f"    MOVI r2, {wgt_base}",      # PC 5  <-- patch_wgt_pc
        f"    AGU_CONFIG 1, r2, r1, {k_pad4}",  # PC 6
        "    AGU_CONFIG 2, r0, r0, 1",   # PC 7
        f"    SYS_CLEAR {bias_row}",     # PC 8  <-- patch_bias_pc
    ]
    patch_wgt_pc = 5
    patch_bias_pc = 8

    for blk in range(num_256_blks):
        rem_k = min(256, k_pad4 - blk * 256)
        chunks = (rem_k + 3) // 4
        lines.append("    AGU_CONFIG 0, r0, r0, 64")
        if blk > 0:
            row_off = blk * 16
            lines.append(f"    MOVI r4, {row_off}")
            lines.append("    AGU_CFG2 0, r4, 0")
        lbl = f"gemm_loop_{blk}"
        lines.extend([
            f"    MOVI r3, {chunks}",
            f"{lbl}:",
            "    SYS_LOAD_AGU 4",
            "    SYS_START",
            "    AGU_ADV 0",
            "    AGU_ADV 1",
            f"    LOOP r3, {lbl}",
        ])

    lines.extend([
        "    SYS_DRAIN_AGU 0x10000",
        "    LOAD_OUT r6, 0",
        "    ARGMAX r7, r6",
        "    HALT",
    ])
    return "\n".join(lines) + "\n", patch_wgt_pc, patch_bias_pc


def assemble_and_trim(asm_text: str, max_words: int = 1024) -> List[int]:
    """Assembles source with asm.py and trims unused trailing NOP words."""
    full_words = asm.assemble(asm_text)
    last_nz = 0
    for idx, w in enumerate(full_words):
        if w != 0:
            last_nz = idx
    trimmed = full_words[: max(1, last_nz + 1)]
    if len(trimmed) > max_words:
        raise RuntimeError(
            f"Compiled program ({len(trimmed)} words) exceeds AXI program BRAM limit ({max_words} words)."
        )
    return trimmed


def write_hex_lines(path: str, lines: List[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for ln in lines:
            f.write(ln + "\n")


# ---------------------------------------------------------------------------
# Core Calibration & Packaging Pipeline
# ---------------------------------------------------------------------------

def _run_golden_int8_model(
    q_layers: List[Dict[str, Any]], x_int8_nchw: np.ndarray
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Runs bit-exact INT8 simulated inference through every extracted quantized layer
    (including Conv2d, MaxPool2d/AvgPool2d, Linear) using hardware requantization.
    Returns (trace_records, final_int8_vector).
    """
    act = x_int8_nchw.copy()  # (1, C, H, W) or (1, F)
    traces: List[Dict[str, Any]] = []

    for lyr in q_layers:
        op = lyr["op"]
        if op == "conv":
            _, c_in, h, w = act.shape
            kH, kW = lyr["kernel_size"]
            sH, sW = lyr["stride"]
            pH, pW = lyr["padding"]
            w_int8 = lyr["w_int8"]  # (C_out, C_in, kH, kW)
            b_int32 = lyr["b_int32"]
            c_out = w_int8.shape[0]
            oH = (h + 2 * pH - kH) // sH + 1
            oW = (w + 2 * pW - kW) // sW + 1

            padded = np.zeros((c_in, h + 2 * pH, w + 2 * pW), dtype=np.int32)
            padded[:, pH : pH + h, pW : pW + w] = act[0].astype(np.int32)
            w_i32 = w_int8.astype(np.int32)

            out = np.zeros((1, c_out, oH, oW), dtype=np.int8)
            for oy in range(oH):
                for ox in range(oW):
                    patch = padded[:, oy * sH : oy * sH + kH, ox * sW : ox * sW + kW]
                    accs = np.tensordot(w_i32, patch, axes=([1, 2, 3], [0, 1, 2])) + b_int32
                    for co in range(c_out):
                        out[0, co, oy, ox] = hw_requantize(accs[co], lyr["m0"], lyr["shift"], lyr["relu"])
            act = out
        elif op in ("maxpool", "avgpool"):
            t_in = torch.from_numpy(act.astype(np.float32))
            if op == "maxpool":
                t_out = F.max_pool2d(t_in, lyr["kernel_size"], lyr["stride"], lyr["padding"])
                act = t_out.numpy().astype(np.int8)
            else:
                t_out = F.avg_pool2d(t_in, lyr["kernel_size"], lyr["stride"], lyr["padding"])
                act = np.clip(np.round(t_out.numpy()), -128, 127).astype(np.int8)
        elif op == "fc":
            if act.ndim == 4:
                # Flatten matching NCHW->HWC memory layout
                _, c, h, w = act.shape
                c_hw = 16 if (lyr.get("pre_spatial_shape") is not None and c < 16) else c
                if c_hw != c:
                    pad_act = np.zeros((1, c_hw, h, w), dtype=np.int8)
                    pad_act[:, :c, :, :] = act
                    vec = np.transpose(pad_act[0], (1, 2, 0)).reshape(-1)
                else:
                    vec = np.transpose(act[0], (1, 2, 0)).reshape(-1)
            else:
                vec = act.reshape(-1)

            w_i32 = lyr["w_hw_int8"].astype(np.int32)
            b_i32 = lyr["b_int32"].astype(np.int32)
            accs = w_i32 @ vec.astype(np.int32) + b_i32
            out_vec = np.array(
                [hw_requantize(a, lyr["m0"], lyr["shift"], lyr["relu"]) for a in accs],
                dtype=np.int8,
            )
            act = out_vec.reshape(1, -1)

        traces.append({"name": lyr["name"], "op": op, "shape": list(act.shape)})

    return traces, act.reshape(-1)


def _format_sample_input_hex(x_int8: np.ndarray, first_op: str, first_layer: Dict[str, Any]) -> List[str]:
    """Formats one INT8 sample into Bank A 128-bit BRAM hex rows."""
    rows: List[str] = []
    if first_op == "conv":
        _, c_in, h, w = x_int8.shape
        if (h, w, c_in) == (28, 28, 1) and tuple(first_layer.get("stride") or (1, 1)) == (2, 2):
            # Native Conv1 receptive-field 196 rows
            img = x_int8[0, 0]
            for oy in range(14):
                for ox in range(14):
                    rb = bytearray(16)
                    idx = 0
                    for ky in range(3):
                        for kx in range(3):
                            iy = 2 * oy - 1 + ky
                            ix = 2 * ox - 1 + kx
                            rb[idx] = int(img[iy, ix]) & 0xFF if (0 <= iy < 28 and 0 <= ix < 28) else 0
                            idx += 1
                    rows.append(rb[::-1].hex())
            return rows
        # General NCHW -> HWC row packing (16 ch/row padded)
        hwc = np.transpose(x_int8[0], (1, 2, 0)).reshape(h * w, c_in)
        chunks_c = (c_in + 15) // 16
        for r in range(h * w):
            for cg in range(chunks_c):
                rb = bytearray(16)
                for lc in range(16):
                    ci = cg * 16 + lc
                    if ci < c_in:
                        rb[lc] = int(hwc[r, ci]) & 0xFF
                rows.append(rb[::-1].hex())
        return rows

    flat = x_int8.reshape(-1)
    n_rows = (len(flat) + 15) // 16
    for r in range(n_rows):
        rb = bytearray(16)
        for lc in range(16):
            idx = r * 16 + lc
            if idx < len(flat):
                rb[lc] = int(flat[idx]) & 0xFF
        rows.append(rb[::-1].hex())
    return rows


def compile_model(
    model: nn.Module,
    calib_inputs: torch.Tensor,
    out_dir: str,
    target: str = "v3",
    mode: str = "auto",
    input_scale: Optional[float] = None,
    calib_percentile: float = 100.0,
    num_golden_samples: int = 5,
    labels: Optional[List[int]] = None,
    unroll_fc_loops: bool = False,
) -> Dict[str, Any]:
    """
    End-to-end automated compilation of a trained PyTorch nn.Module into a
    verified ProTENS-V deployment package.
    """
    if target not in HW_PROFILES:
        raise ValueError(f"Unsupported target '{target}'. Choose from {list(HW_PROFILES)}.")
    profile = HW_PROFILES[target]
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "golden_vectors"), exist_ok=True)

    sample0 = calib_inputs[:1]
    layers = _trace_module_sequence(model, sample0)
    if not layers:
        raise RuntimeError("No Conv2d/Linear/Pool layers captured during model trace.")

    # Calibrate input scale (default matches MNIST [0, 1] -> [0, 127])
    with torch.no_grad():
        x_float = calib_inputs.float()
        if input_scale is None:
            max_abs_in = float(x_float.abs().max())
            if max_abs_in <= 1.0 + 1e-5:
                s_in = 1.0 / 127.0
            else:
                s_in = max_abs_in / 127.0
        else:
            s_in = float(input_scale)

        # Calibrate layer activation ranges using BN-folded float forward pass
        cur = x_float
        q_layers: List[Dict[str, Any]] = []
        for idx, lyr in enumerate(layers):
            op = lyr["op"]
            if op in ("maxpool", "avgpool"):
                cur = (
                    F.max_pool2d(cur, lyr["kernel_size"], lyr["stride"], lyr["padding"])
                    if op == "maxpool"
                    else F.avg_pool2d(cur, lyr["kernel_size"], lyr["stride"], lyr["padding"])
                )
                q_layers.append({**lyr, "s_in": s_in, "s_out": s_in})
                continue

            if op == "conv":
                cur = F.conv2d(cur, lyr["w_float"], lyr["b_float"], lyr["stride"], lyr["padding"])
            else:
                if cur.ndim == 4:
                    cur_flat = cur.view(cur.size(0), -1)
                else:
                    cur_flat = cur
                cur = F.linear(cur_flat, lyr["w_float"], lyr["b_float"])

            if lyr["relu"]:
                cur = F.relu(cur)

            vals = cur.abs().reshape(-1).numpy()
            if calib_percentile < 100.0 and vals.size > 16:
                a_max = float(np.percentile(vals, calib_percentile))
            else:
                a_max = float(vals.max()) if vals.size > 0 else 1.0
            a_max = max(a_max, 1e-6)
            s_out = a_max / 127.0

            w_f = lyr["w_float"]
            b_f = lyr["b_float"]
            s_w = max(float(w_f.abs().max()) / 127.0, 1e-8)
            scale_ratio = (s_in * s_w) / s_out
            m0, shift = compute_m0_and_shift(scale_ratio)

            if op == "conv":
                w_int8 = torch.clamp(torch.round(w_f / s_w), -127, 127).to(torch.int8).numpy()
                w_hw_int8 = None
                k_in_hw = int(w_f.shape[1] * lyr["kernel_size"][0] * lyr["kernel_size"][1])
                out_f = int(w_f.shape[0])
            else:
                w_hw_f, k_in_hw = align_linear_weights_for_hw(w_f, lyr.get("pre_spatial_shape"))
                w_int8 = torch.clamp(torch.round(w_f / s_w), -127, 127).to(torch.int8).numpy()
                w_hw_int8 = torch.clamp(torch.round(w_hw_f / s_w), -127, 127).to(torch.int8).numpy()
                out_f = int(w_f.shape[0])

            b_int32 = torch.round(b_f / (s_in * s_w)).to(torch.int32).numpy()

            q_layers.append({
                "name": lyr["name"],
                "op": op,
                "in_shape": list(lyr["in_shape"]),
                "out_shape": list(lyr["out_shape"]),
                "kernel_size": list(lyr.get("kernel_size", (1, 1))) if op == "conv" else None,
                "stride": list(lyr.get("stride", (1, 1))) if op == "conv" else None,
                "padding": list(lyr.get("padding", (0, 0))) if op == "conv" else None,
                "pre_spatial_shape": lyr.get("pre_spatial_shape"),
                "k_in_hw": k_in_hw,
                "out_features": out_f,
                "relu": lyr["relu"],
                "bn_folded": lyr["bn_folded"],
                "s_in": s_in,
                "s_w": s_w,
                "s_out": s_out,
                "m0": m0,
                "shift": shift,
                "w_int8": w_int8,
                "w_hw_int8": w_hw_int8,
                "b_int32": b_int32,
            })
            s_in = s_out

    # Determine compilation mode
    can_pl_auto, auto_kind, auto_reason = detect_pl_autonomous_capability(q_layers, profile)
    if mode == "auto":
        chosen_mode = "pl_autonomous" if can_pl_auto else "host_tiled"
    elif mode == "pl_autonomous":
        if not can_pl_auto:
            raise RuntimeError(f"--mode pl_autonomous requested, but incompatible: {auto_reason}")
        chosen_mode = "pl_autonomous"
    elif mode == "host_tiled":
        chosen_mode = "host_tiled"
    else:
        raise ValueError(f"Invalid mode '{mode}'.")

    # Pack Weights & Biases across all 4 cores
    all_wgt_cores: List[List[str]] = [[], [], [], []]
    all_bias_cores: List[List[str]] = [[], [], [], []]
    manifest_layers: List[Dict[str, Any]] = []

    if chosen_mode == "pl_autonomous":
        for idx, lyr in enumerate(q_layers):
            wgt_base = len(all_wgt_cores[0])
            bias_row = len(all_bias_cores[0])

            if lyr["op"] == "conv":
                w_ohwi = np.transpose(lyr["w_int8"], (0, 2, 3, 1))
                k_rows = [9, 72, 144][idx]
                w_cores = pack_conv_weights_4core(w_ohwi, k_rows)
            else:
                w_cores, _ = pack_dense_or_im2col_weights_4core(
                    lyr["w_hw_int8"], lyr["k_in_hw"], lyr["out_features"]
                )

            b_cores = pack_biases_4core(lyr["b_int32"], lyr["out_features"])
            for c in range(4):
                all_wgt_cores[c].extend(w_cores[c])
                all_bias_cores[c].extend(b_cores[c])

            lyr["wgt_base"] = wgt_base
            lyr["bias_row"] = bias_row
            lyr["wgt_rows_used"] = len(w_cores[0])
            lyr["bias_rows_used"] = len(b_cores[0])

        total_wgt = len(all_wgt_cores[0])
        total_bias = len(all_bias_cores[0])
        if total_wgt > profile["wgt_depth"]:
            raise RuntimeError(
                f"Model weights require {total_wgt} rows/core, exceeding {target.upper()} limit "
                f"{profile['wgt_depth']}. Try --target v3 or --mode host_tiled."
            )
        if total_bias > profile["bias_depth"]:
            raise RuntimeError(
                f"Model biases require {total_bias} rows/core, exceeding HW limit {profile['bias_depth']}. "
                "Try --mode host_tiled."
            )

        asm_src, final_out_bank, toggles = generate_pl_autonomous_program(
            q_layers, profile["has_fc_row_offset"], unroll_fc_loops=unroll_fc_loops
        )
        prog_words = assemble_and_trim(asm_src, profile["max_prog_words"])

        with open(os.path.join(out_dir, "program.asm"), "w") as f:
            f.write(asm_src)
        write_hex_lines(os.path.join(out_dir, "program.hex"), [f"{w:08x}" for w in prog_words])
        for c in range(4):
            write_hex_lines(os.path.join(out_dir, f"weights_core{c}.hex"), all_wgt_cores[c])
            write_hex_lines(os.path.join(out_dir, f"bias_core{c}.hex"), all_bias_cores[c])

        prog_summary = {"program_asm": "program.asm", "program_hex": "program.hex", "prog_words": len(prog_words)}
    else:
        # host_tiled: packs per-layer (or weight-tiled) packages & baked GEMM kernels
        final_out_bank = 1
        toggles = 0
        kernels_dir = os.path.join(out_dir, "kernels")
        os.makedirs(kernels_dir, exist_ok=True)
        for idx, lyr in enumerate(q_layers):
            if lyr["op"] in ("maxpool", "avgpool"):
                lyr["wgt_base"] = 0
                lyr["bias_row"] = 0
                lyr["wgt_rows_used"] = 0
                lyr["bias_rows_used"] = 0
                lyr["host_tiled_spec"] = {"op": lyr["op"]}
                continue

            if lyr["op"] == "conv":
                # (C_out, C_in, kH, kW) -> (C_out, kH, kW, C_in) -> (C_out, k_in_hw)
                w_mat = np.transpose(lyr["w_int8"], (0, 2, 3, 1)).reshape(lyr["out_features"], lyr["k_in_hw"])
            else:
                w_mat = lyr["w_hw_int8"]

            cols_strip = 8
            k_in = lyr["k_in_hw"]
            n_out = lyr["out_features"]
            w_cores, n_strips = pack_dense_or_im2col_weights_4core(w_mat, k_in, n_out, cols_per_strip=cols_strip)
            b_cores = pack_biases_4core(lyr["b_int32"], n_out, cols_per_strip=cols_strip)
            wgt_rows_needed = n_strips * (((k_in + 3) // 4) * 4)
            can_resident = (
                (len(all_wgt_cores[0]) + wgt_rows_needed <= profile["wgt_depth"])
                and (len(all_bias_cores[0]) + n_strips <= profile["bias_depth"])
                and (k_in <= (profile["act_bank_rows"] * 16 if profile["has_fc_row_offset"] else 256))
            )

            layer_dir = os.path.join(out_dir, "layer_packages", f"L{idx}_{lyr['name']}")
            os.makedirs(layer_dir, exist_ok=True)

            # Save layer-standalone hex assets & numpy arrays for arbitrary tiling fallback
            for c in range(4):
                write_hex_lines(os.path.join(layer_dir, f"weights_core{c}.hex"), w_cores[c])
                write_hex_lines(os.path.join(layer_dir, f"bias_core{c}.hex"), b_cores[c])
            np.save(os.path.join(layer_dir, "weights_int8.npy"), w_mat)
            np.save(os.path.join(layer_dir, "bias_int32.npy"), lyr["b_int32"])

            k_tile_max = min(k_in, profile["act_bank_rows"] * 16 if profile["has_fc_row_offset"] else 256)
            gemm_asm, patch_wgt_pc, patch_bias_pc = generate_gemm_layer_asm(
                k_tile_max, 0, 0, lyr["m0"], lyr["shift"], lyr["relu"], profile["has_fc_row_offset"]
            )
            gemm_words = assemble_and_trim(gemm_asm, profile["max_prog_words"])
            asm_path = os.path.join(kernels_dir, f"L{idx}_{lyr['name']}.asm")
            hex_path = os.path.join(kernels_dir, f"L{idx}_{lyr['name']}.hex")
            with open(asm_path, "w") as f:
                f.write(gemm_asm)
            write_hex_lines(hex_path, [f"{w:08x}" for w in gemm_words])

            if can_resident:
                lyr["wgt_base"] = len(all_wgt_cores[0])
                lyr["bias_row"] = len(all_bias_cores[0])
                for c in range(4):
                    all_wgt_cores[c].extend(w_cores[c])
                    all_bias_cores[c].extend(b_cores[c])
            else:
                lyr["wgt_base"] = 0
                lyr["bias_row"] = 0

            lyr["wgt_rows_used"] = len(w_cores[0])
            lyr["bias_rows_used"] = len(b_cores[0])
            lyr["host_tiled_spec"] = {
                "layer_dir": f"layer_packages/L{idx}_{lyr['name']}",
                "kernel_asm": f"kernels/L{idx}_{lyr['name']}.asm",
                "kernel_hex": f"kernels/L{idx}_{lyr['name']}.hex",
                "resident_on_chip": can_resident,
                "cols_per_strip": cols_strip,
                "n_strips": n_strips,
                "patch_wgt_pc": patch_wgt_pc,
                "patch_bias_pc": patch_bias_pc,
            }

        # Export combined resident hex (where fitting)
        for c in range(4):
            write_hex_lines(os.path.join(out_dir, f"weights_core{c}.hex"), all_wgt_cores[c])
            write_hex_lines(os.path.join(out_dir, f"bias_core{c}.hex"), all_bias_cores[c])
        prog_summary = {"kernels_dir": "kernels", "layer_packages_dir": "layer_packages"}

    # Generate golden sample hex vectors & bit-exact predictions
    golden_samples: List[Dict[str, Any]] = []
    input_scale_used = q_layers[0]["s_in"]
    first_compute = next(l for l in q_layers if l["op"] in ("conv", "fc"))
    model.eval()
    n_test = min(num_golden_samples, int(calib_inputs.shape[0]))
    fp32_matches = 0
    int8_matches = 0

    with torch.no_grad():
        for i in range(n_test):
            x_f = calib_inputs[i : i + 1].float()
            fp32_logits = model(x_f).reshape(-1).numpy()
            x_i8 = torch.clamp(torch.round(x_f / input_scale_used), -128, 127).to(torch.int8).numpy()

            hex_rows = _format_sample_input_hex(x_i8, first_compute["op"], first_compute)
            sample_hex_name = f"golden_vectors/sample_{i}.hex"
            sample_npy_name = f"golden_vectors/sample_{i}_float.npy"
            write_hex_lines(os.path.join(out_dir, sample_hex_name), hex_rows)
            np.save(os.path.join(out_dir, sample_npy_name), x_f.numpy())

            layer_traces, int8_logits = _run_golden_int8_model(q_layers, x_i8)
            fp32_pred = int(np.argmax(fp32_logits))
            int8_pred = int(np.argmax(int8_logits))
            if fp32_pred == int8_pred:
                int8_matches += 1
            true_lbl = int(labels[i]) if labels is not None and i < len(labels) else None
            if true_lbl is not None and fp32_pred == true_lbl:
                fp32_matches += 1

            golden_samples.append({
                "index": i,
                "input_hex": sample_hex_name,
                "input_npy": sample_npy_name,
                "true_label": true_lbl,
                "fp32_pred": fp32_pred,
                "int8_pred": int8_pred,
                "fp32_logits": [round(float(v), 5) for v in fp32_logits],
                "int8_logits": [int(v) for v in int8_logits],
                "input_rows": len(hex_rows),
                "layer_traces": layer_traces,
            })

    with open(os.path.join(out_dir, "golden_vectors", "golden_trace.json"), "w") as f:
        json.dump(
            {
                "fp32_vs_int8_agreement": f"{int8_matches}/{n_test}",
                "samples": golden_samples,
            },
            f,
            indent=2,
        )

    for lyr in q_layers:
        manifest_layers.append({
            "name": lyr["name"],
            "op": lyr["op"],
            "in_shape": lyr["in_shape"],
            "out_shape": lyr["out_shape"],
            "kernel_size": lyr.get("kernel_size"),
            "stride": lyr.get("stride"),
            "padding": lyr.get("padding"),
            "k_in_hw": lyr.get("k_in_hw"),
            "out_features": lyr.get("out_features"),
            "relu": lyr["relu"],
            "bn_folded": lyr["bn_folded"],
            "s_in": lyr["s_in"],
            "s_w": lyr.get("s_w"),
            "s_out": lyr["s_out"],
            "m0": lyr.get("m0", 1),
            "shift": lyr.get("shift", 0),
            "wgt_base": lyr.get("wgt_base", 0),
            "bias_row": lyr.get("bias_row", 0),
            "wgt_rows_used": lyr.get("wgt_rows_used", 0),
            "bias_rows_used": lyr.get("bias_rows_used", 0),
            "host_tiled_spec": lyr.get("host_tiled_spec"),
        })

    manifest = {
        "schema": "protensv.compiled_model.v1",
        "target": target,
        "target_profile": profile,
        "compilation_mode": chosen_mode,
        "pl_autonomous_analysis": {"capable": can_pl_auto, "kind": auto_kind, "reason": auto_reason},
        "input_scale": input_scale_used,
        "input_shape": list(calib_inputs.shape[1:]),
        "num_outputs": int(q_layers[-1]["out_features"]),
        "final_out_bank": final_out_bank,
        "bank_toggles": toggles,
        "bram_usage": {
            "act_bank_rows_limit": profile["act_bank_rows"],
            "wgt_rows_used_resident": len(all_wgt_cores[0]),
            "wgt_rows_limit": profile["wgt_depth"],
            "bias_rows_used_resident": len(all_bias_cores[0]),
            "bias_rows_limit": profile["bias_depth"],
        },
        "program": prog_summary,
        "layers": manifest_layers,
        "fp32_vs_int8_agreement": f"{int8_matches}/{n_test}",
    }
    with open(os.path.join(out_dir, "model_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def _load_python_model(model_file: str, class_name: str, ckpt_path: Optional[str]) -> nn.Module:
    spec = importlib.util.spec_from_file_location("user_model_mod", model_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import model module from {model_file}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = getattr(mod, class_name)
    model = cls()
    if ckpt_path:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="ProTENS-V Automated PyTorch-to-Silicon Compiler")
    parser.add_argument("--model-file", required=True, help="Python file defining the nn.Module class")
    parser.add_argument("--model-class", required=True, help="Class name of the nn.Module")
    parser.add_argument("--ckpt", default=None, help="Path to trained .pth state_dict checkpoint")
    parser.add_argument("--input-shape", required=True, help="Single input tensor shape C,H,W or F (e.g. 1,28,28 or 64)")
    parser.add_argument("--calib-npy", default=None, help="Optional .npy float calibration batch (N, ...)")
    parser.add_argument("--calib-samples", type=int, default=64, help="Synthetic calibration batch size if --calib-npy omitted")
    parser.add_argument("--out-dir", required=True, help="Output package directory")
    parser.add_argument("--target", choices=["v2", "v3"], default="v3", help="Hardware BRAM/ISA target profile")
    parser.add_argument("--mode", choices=["auto", "pl_autonomous", "host_tiled"], default="auto", help="Execution backend")
    parser.add_argument("--percentile", type=float, default=100.0, help="Activation calibration percentile (default 100)")
    parser.add_argument("--unroll-fc", action="store_true", help="Unroll short FC K-loops (faster, higher prog BRAM usage)")
    args = parser.parse_args()

    dims = [int(d.strip()) for d in args.input_shape.split(",") if d.strip()]
    model = _load_python_model(args.model_file, args.model_class, args.ckpt)

    if args.calib_npy and os.path.exists(args.calib_npy):
        arr = np.load(args.calib_npy).astype(np.float32)
        calib_tensor = torch.from_numpy(arr)
    else:
        torch.manual_seed(42)
        calib_tensor = torch.rand(args.calib_samples, *dims)

    manifest = compile_model(
        model=model,
        calib_inputs=calib_tensor,
        out_dir=args.out_dir,
        target=args.target,
        mode=args.mode,
        calib_percentile=args.percentile,
        unroll_fc_loops=args.unroll_fc,
    )

    print("=" * 72)
    print(f" ProTENS-V Auto-Compiler Completed -> {args.out_dir}")
    print(f"   Target Hardware : {manifest['target_profile']['name']}")
    print(f"   Execution Mode  : {manifest['compilation_mode']} ({manifest['pl_autonomous_analysis']['kind']})")
    print(f"   Reason          : {manifest['pl_autonomous_analysis']['reason']}")
    b = manifest["bram_usage"]
    print(f"   Weight BRAM     : {b['wgt_rows_used_resident']} / {b['wgt_rows_limit']} rows/core")
    print(f"   Bias BRAM       : {b['bias_rows_used_resident']} / {b['bias_rows_limit']} rows/core")
    print(f"   FP32=INT8 Match : {manifest['fp32_vs_int8_agreement']} samples")
    print("=" * 72)


if __name__ == "__main__":
    main()
