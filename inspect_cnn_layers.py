#!/usr/bin/env python3
# ==============================================================================
#  ProTENS-V V2.0: Comprehensive CNN Layer-by-Layer Activation Inspector
# ==============================================================================
#  Executes the exact INT8 hardware CNN model and prints elaborate intermediate
#  tensors, channel stats, and activation maps for every single layer:
#    Input (28x28) -> Conv1 (14x14x8) -> Conv2 (7x7x16) -> Conv3 (4x4x16)
#                  -> FC1 (32) -> FC2 (10 Logits) -> Prediction
# ==============================================================================

import os
import sys
import json
import argparse
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "protensv_best_model.pth")
META_PATH = os.path.join(BASE_DIR, "output_hex", "model_metadata.json")
OUTPUT_HEX_DIR = os.path.join(BASE_DIR, "output_hex")

# -----------------------------------------------------------------------------
# CNN PyTorch Architecture Definition
# -----------------------------------------------------------------------------
class ProTENSV_CNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1   = torch.nn.BatchNorm2d(8)
        self.relu1 = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2   = torch.nn.BatchNorm2d(16)
        self.relu2 = torch.nn.ReLU()
        self.conv3 = torch.nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn3   = torch.nn.BatchNorm2d(16)
        self.relu3 = torch.nn.ReLU()
        self.fc1   = torch.nn.Linear(16 * 4 * 4, 32)
        self.relu4 = torch.nn.ReLU()
        self.fc2   = torch.nn.Linear(32, 10)

def fold_conv_bn(conv, bn):
    with torch.no_grad():
        alpha = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w = conv.weight * alpha.view(-1, 1, 1, 1)
        b = bn.bias - bn.running_mean * alpha
        return w, b

def clamp8(v):
    return int(max(-128, min(127, v)))

def requantize(acc_int32, m0, shift_n, relu):
    product = int(acc_int32) * int(m0)
    if shift_n > 0:
        product = (product + (1 << (shift_n - 1))) >> shift_n
    if relu and product < 0:
        product = 0
    return clamp8(product)

def inspect_cnn(digit=0, hex_file=""):
    print("=" * 78)
    print("  ProTENS-V V2.0: ELABORATED CNN LAYER-BY-LAYER INTERMEDIATE INSPECTION")
    print("=" * 78)

    # 1. Load Model and Metadata
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model file not found: {MODEL_PATH}")
        return
    if not os.path.exists(META_PATH):
        print(f"[ERROR] Metadata file not found: {META_PATH}")
        return

    meta = json.load(open(META_PATH))
    meta_lookup = {lyr['name']: lyr for lyr in meta['layers']}

    model = ProTENSV_CNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu', weights_only=True))
    model.eval()

    # 2. Extract Folded and Permuted Weights & Biases
    w1, b1 = fold_conv_bn(model.conv1, model.bn1)
    w2, b2 = fold_conv_bn(model.conv2, model.bn2)
    w3, b3 = fold_conv_bn(model.conv3, model.bn3)
    w4, b4 = model.fc1.weight.detach(), model.fc1.bias.detach()
    w5, b5 = model.fc2.weight.detach(), model.fc2.bias.detach()

    # Permute to Hardware HWC format
    w1_hwc = w1.permute(0, 2, 3, 1).contiguous()
    w2_hwc = w2.permute(0, 2, 3, 1).contiguous()
    w3_hwc = w3.permute(0, 2, 3, 1).contiguous()
    w4_hwc = w4.view(32, 16, 4, 4).permute(0, 2, 3, 1).contiguous().view(32, 256)

    layers_info = [
        ('conv1', w1_hwc, b1, True),
        ('conv2', w2_hwc, b2, True),
        ('conv3', w3_hwc, b3, True),
        ('fc1',   w4_hwc, b4, True),
        ('fc2',   w5,     b5, False)
    ]

    q_params = {}
    for name, w, b, relu in layers_info:
        m = meta_lookup[name]
        s_in = m['s_in']
        s_w  = m['s_w']
        s_b  = s_in * s_w
        w_int8 = torch.clamp(torch.round(w / s_w), -127, 127).to(torch.int8).numpy()
        b_int32 = torch.round(b / s_b).to(torch.int32).numpy()
        q_params[name] = {
            'w': w_int8, 'b': b_int32,
            'm0': m['m0'], 'shift': m['shift'],
            'relu': relu, 's_in': s_in, 's_w': s_w, 's_out': m['s_out']
        }

    # 3. Load Input Image
    if not hex_file:
        hex_file = os.path.join(OUTPUT_HEX_DIR, f"input_digit{digit}.hex")
    
    print(f"\n[*] Target Input File : {os.path.basename(hex_file)} (Testing Digit: {digit})")

    with open(hex_file, "r") as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("//")]

    # Populate 196 rows into Bank A
    bank_a = np.zeros((196, 16), dtype=np.int8)
    for t, line in enumerate(lines[:196]):
        h = line.zfill(32)
        for b in range(16):
            v = int(h[30 - b*2 : 32 - b*2], 16)
            if v >= 128:
                v -= 256
            bank_a[t, b] = v

    in_pixels = bank_a[:, :9].flatten()
    nz_input = int(np.count_nonzero(in_pixels))
    print(f"[*] Input Bank A Status: {nz_input} / {len(in_pixels)} non-zero pixels | Range: [{in_pixels.min()}..{in_pixels.max()}]")

    # =========================================================================
    # LAYER 1: CONV1 (1 -> 8 channels, 3x3, stride 2, pad 1)
    # =========================================================================
    print("\n" + "=" * 78)
    print(" [LAYER 1] CONV1 (1 -> 8 Channels, Stride 2, ReLU)")
    print("=" * 78)
    q1 = q_params['conv1']
    print(f"  Config: M0={q1['m0']}, Shift={q1['shift']}, ReLU=Yes | Scales: s_in={q1['s_in']:.6f}, s_w={q1['s_w']:.6f}")
    
    conv1_w = q1['w'].reshape(8, 9)
    conv1_out = np.zeros((14, 14, 8), dtype=np.int8)
    bank_b = np.zeros((196, 16), dtype=np.int8)

    for t in range(196):
        oy = t // 14
        ox = t % 14
        in9 = bank_a[t, :9]
        for ch in range(8):
            acc = int(q1['b'][ch])
            for k in range(9):
                acc += int(in9[k]) * int(conv1_w[ch, k])
            val = requantize(acc, q1['m0'], q1['shift'], relu=True)
            conv1_out[oy, ox, ch] = val
            bank_b[t, ch] = val

    c1_nz = int(np.count_nonzero(conv1_out))
    print(f"  Output Feature Map : Shape (14x14x8) = 1,568 bytes")
    print(f"  Activation Stats   : Non-Zeros = {c1_nz} ({c1_nz/15.68:.1f}%) | Range = [{conv1_out.min()}..{conv1_out.max()}]")
    print(f"  Per-Channel Non-Zero Counts & Ranges:")
    for ch in range(8):
        ch_slice = conv1_out[:, :, ch]
        print(f"    - Filter/Channel {ch}: Non-Zeros = {np.count_nonzero(ch_slice):3d} / 196 | Range = [{ch_slice.min():3d}..{ch_slice.max():3d}] | Bias = {q1['b'][ch]}")

    print(f"\n  Sample Output Rows (Bank B Tiling):")
    for sample_t in [0, 34, 35, 98, 195]:
        print(f"    Tile {sample_t:3d} (y={sample_t//14:2d}, x={sample_t%14:2d}) -> Channels [0..7]: {list(bank_b[sample_t, :8])}")

    # =========================================================================
    # LAYER 2: CONV2 (8 -> 16 channels, 3x3, stride 2, pad 1)
    # =========================================================================
    print("\n" + "=" * 78)
    print(" [LAYER 2] CONV2 (8 -> 16 Channels, Stride 2, ReLU)")
    print("=" * 78)
    q2 = q_params['conv2']
    print(f"  Config: M0={q2['m0']}, Shift={q2['shift']}, ReLU=Yes | Scales: s_in={q2['s_in']:.6f}, s_w={q2['s_w']:.6f}")

    conv2_w = q2['w'].reshape(16, 9, 8)
    conv2_out = np.zeros((7, 7, 16), dtype=np.int8)
    bank_a2 = np.zeros((49, 16), dtype=np.int8)

    for t in range(49):
        oy = t // 7
        ox = t % 7
        for ch in range(16):
            acc = int(q2['b'][ch])
            for p in range(9):
                ky = p // 3
                kx = p % 3
                iy = 2 * oy - 1 + ky
                ix = 2 * ox - 1 + kx
                if 0 <= iy < 14 and 0 <= ix < 14:
                    r = iy * 14 + ix
                    ch_bytes = [bank_b[r, c] for c in range(8)]
                else:
                    ch_bytes = [0] * 8
                for c in range(8):
                    acc += int(ch_bytes[c]) * int(conv2_w[ch, p, c])
            val = requantize(acc, q2['m0'], q2['shift'], relu=True)
            conv2_out[oy, ox, ch] = val
            bank_a2[t, ch] = val

    c2_nz = int(np.count_nonzero(conv2_out))
    print(f"  Output Feature Map : Shape (7x7x16) = 784 bytes")
    print(f"  Activation Stats   : Non-Zeros = {c2_nz} ({c2_nz/7.84:.1f}%) | Range = [{conv2_out.min()}..{conv2_out.max()}]")
    print(f"  Per-Channel Non-Zero Counts:")
    for ch in range(16):
        ch_slice = conv2_out[:, :, ch]
        print(f"    - Filter/Channel {ch:2d}: Non-Zeros = {np.count_nonzero(ch_slice):2d} / 49 | Range = [{ch_slice.min():3d}..{ch_slice.max():3d}] | Bias = {q2['b'][ch]}")

    print(f"\n  Sample Output Rows (Bank A Tiling):")
    for sample_t in [0, 1, 24, 48]:
        print(f"    Tile {sample_t:2d} (y={sample_t//7:1d}, x={sample_t%7:1d}) -> Channels [0..7]: {list(bank_a2[sample_t, :8])} | [8..15]: {list(bank_a2[sample_t, 8:16])}")

    # =========================================================================
    # LAYER 3: CONV3 (16 -> 16 channels, 3x3, stride 2, pad 1)
    # =========================================================================
    print("\n" + "=" * 78)
    print(" [LAYER 3] CONV3 (16 -> 16 Channels, Stride 2, ReLU)")
    print("=" * 78)
    q3 = q_params['conv3']
    print(f"  Config: M0={q3['m0']}, Shift={q3['shift']}, ReLU=Yes | Scales: s_in={q3['s_in']:.6f}, s_w={q3['s_w']:.6f}")

    conv3_w = q3['w'].reshape(16, 9, 16)
    conv3_out = np.zeros((4, 4, 16), dtype=np.int8)
    bank_b3 = np.zeros((16, 16), dtype=np.int8)

    for t in range(16):
        oy = t // 4
        ox = t % 4
        for ch in range(16):
            acc = int(q3['b'][ch])
            for p in range(9):
                ky = p // 3
                kx = p % 3
                iy = 2 * oy - 1 + ky
                ix = 2 * ox - 1 + kx
                if 0 <= iy < 7 and 0 <= ix < 7:
                    r = iy * 7 + ix
                    ch_bytes = [bank_a2[r, c] for c in range(16)]
                else:
                    ch_bytes = [0] * 16
                for c in range(16):
                    acc += int(ch_bytes[c]) * int(conv3_w[ch, p, c])
            val = requantize(acc, q3['m0'], q3['shift'], relu=True)
            conv3_out[oy, ox, ch] = val
            bank_b3[t, ch] = val

    c3_nz = int(np.count_nonzero(conv3_out))
    print(f"  Output Feature Map : Shape (4x4x16) = 256 bytes")
    print(f"  Activation Stats   : Non-Zeros = {c3_nz} ({c3_nz/2.56:.1f}%) | Range = [{conv3_out.min()}..{conv3_out.max()}]")
    print(f"  Per-Channel Non-Zero Counts:")
    for ch in range(16):
        ch_slice = conv3_out[:, :, ch]
        print(f"    - Filter/Channel {ch:2d}: Non-Zeros = {np.count_nonzero(ch_slice):2d} / 16 | Range = [{ch_slice.min():3d}..{ch_slice.max():3d}] | Bias = {q3['b'][ch]}")

    print(f"\n  Full Conv3 16-Row Flattened Representation (Bank B Rows 0..15):")
    for r in range(16):
        print(f"    Row {r:2d} -> Ch 0..7: {list(bank_b3[r, :8])} | Ch 8..15: {list(bank_b3[r, 8:])}")

    # =========================================================================
    # LAYER 4: FC1 (256 Inputs -> 32 Features, ReLU)
    # =========================================================================
    print("\n" + "=" * 78)
    print(" [LAYER 4] FC1 (256 Flattened Inputs -> 32 Features, ReLU)")
    print("=" * 78)
    q4 = q_params['fc1']
    print(f"  Config: M0={q4['m0']}, Shift={q4['shift']}, ReLU=Yes | Scales: s_in={q4['s_in']:.6f}, s_w={q4['s_w']:.6f}")

    fc1_in = bank_b3[:16, :16].flatten()  # 256 inputs
    fc1_out = np.zeros(32, dtype=np.int8)

    for ch in range(32):
        acc = int(q4['b'][ch])
        for i in range(256):
            acc += int(fc1_in[i]) * int(q4['w'][ch, i])
        fc1_out[ch] = requantize(acc, q4['m0'], q4['shift'], relu=True)

    fc1_nz = int(np.count_nonzero(fc1_out))
    print(f"  Output Vector      : Shape (32,) INT8 values")
    print(f"  Activation Stats   : Non-Zeros = {fc1_nz} / 32 ({fc1_nz/0.32:.1f}%) | Range = [{fc1_out.min()}..{fc1_out.max()}]")
    print(f"  Complete 32 Feature Values:")
    print(f"    Features  0.. 7 : {list(fc1_out[0:8])}")
    print(f"    Features  8..15 : {list(fc1_out[8:16])}")
    print(f"    Features 16..23 : {list(fc1_out[16:24])}")
    print(f"    Features 24..31 : {list(fc1_out[24:32])}")

    # =========================================================================
    # LAYER 5: FC2 (32 Features -> 10 Class Logits, No ReLU)
    # =========================================================================
    print("\n" + "=" * 78)
    print(" [LAYER 5] FC2 (32 Features -> 10 Output Class Logits, Linear)")
    print("=" * 78)
    q5 = q_params['fc2']
    print(f"  Config: M0={q5['m0']}, Shift={q5['shift']}, ReLU=No | Scales: s_in={q5['s_in']:.6f}, s_w={q5['s_w']:.6f}")

    fc2_logits = np.zeros(10, dtype=np.int8)
    for ch in range(10):
        acc = int(q5['b'][ch])
        for i in range(32):
            acc += int(fc1_out[i]) * int(q5['w'][ch, i])
        fc2_logits[ch] = requantize(acc, q5['m0'], q5['shift'], relu=False)

    predicted_class = int(np.argmax(fc2_logits))
    winning_score = int(fc2_logits[predicted_class])

    print(f"\n  Final Hardware Class Logits (0..9):")
    for c in range(10):
        bar = "#" * max(0, int(fc2_logits[c]) + 50)
        marker = " <=== [PREDICTED WINNER]" if c == predicted_class else ""
        print(f"    Class {c}: {fc2_logits[c]:+4d}  {marker}")

    print("\n" + "=" * 78)
    match_str = "[MATCH - PASS]" if predicted_class == digit else "[MISMATCH - FAIL]"
    print(f"  FINAL PREDICTION : Digit {predicted_class} (Winning Logit: {winning_score:+d})  -->  {match_str}")
    print("=" * 78)

def main():
    parser = argparse.ArgumentParser(description="ProTENS-V Elaborated CNN Layer Inspector")
    parser.add_argument("--digit", type=int, default=0, help="Digit (0-9) to inspect (default: 0)")
    parser.add_argument("--hex", type=str, default="", help="Path to custom input hex file")
    args = parser.parse_args()

    inspect_cnn(digit=args.digit, hex_file=args.hex)

if __name__ == "__main__":
    main()
