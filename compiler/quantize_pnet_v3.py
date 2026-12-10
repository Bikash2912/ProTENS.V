#!/usr/bin/env python3
"""
quantize_pnet_v3.py
Quantizes official pretrained MTCNN P-Net weights from pnet.pt to INT8/INT32
for ProTENS-V3.4M hardware execution.
Emits:
  - hex_packages/pnet_weights.hex
  - hex_packages/pnet_bias.hex
  - hex_packages/pnet_test_vectors.json
  - hex_packages/pnet_face_patch.hex
  - hex_packages/pnet_bg_patch.hex
"""

import os, sys, json
import numpy as np
import torch
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
HEX_DIR  = BASE_DIR / "hex_packages"
HEX_DIR.mkdir(exist_ok=True)

PNET_PT = BASE_DIR / "pnet.pt"
if not PNET_PT.exists():
    print(f"Error: {PNET_PT} not found!")
    sys.exit(1)

state = torch.load(PNET_PT, map_location='cpu', weights_only=False)
print("Loaded pnet.pt successfully.")

# Layers:
# 1. conv1: (10, 3, 3, 3), bias (10,)
# 2. conv2: (16, 10, 3, 3), bias (16,)
# 3. conv3: (32, 16, 3, 3), bias (32,)
# 4. conv4_1: (2, 32, 1, 1), bias (2,)  [Classification Head]
# 5. conv4_2: (4, 32, 1, 1), bias (4,)  [BBox Head]

def quantize_weight(w, bits=8):
    max_abs = np.max(np.abs(w))
    scale = max_abs / (2**(bits - 1) - 1) if max_abs > 0 else 1.0
    q = np.clip(np.round(w / scale), -(2**(bits-1)), 2**(bits-1)-1).astype(np.int8)
    return q, scale

def quantize_bias(b, in_scale, w_scale):
    b_scale = in_scale * w_scale
    q = np.round(b / b_scale).astype(np.int32)
    return q, b_scale

def compute_dyadic_multiplier(scale_ratio, shift=19):
    # output = (acc * M0 + round) >> shift
    # scale_ratio = (in_scale * w_scale) / out_scale
    M0 = int(round(scale_ratio * (1 << shift)))
    return M0

# ------------------------------------------------------------------------------
# 1. Layer-by-Layer Calibration & Quantization
# ------------------------------------------------------------------------------
# Input scale: input is uint8 - 128 in [-128, 127], representing x in [-1, 1]
# standard MTCNN normalized x = (img - 127.5) / 128.0 => scale_in = 1.0 / 128.0 = 0.0078125
scale_in = 0.0078125

# Layer 0 (Conv1)
w1 = state['conv1.weight'].numpy()
b1 = state['conv1.bias'].numpy()
q_w1, s_w1 = quantize_weight(w1)
q_b1, s_b1 = quantize_bias(b1, scale_in, s_w1)
scale_out1 = 0.0625 # desired output scale
M0_l0 = compute_dyadic_multiplier((scale_in * s_w1) / scale_out1, shift=19)

# Layer 1 is Streaming MaxPool 2x2 (scale preserved: scale_out1)

# Layer 2 (Conv2)
w2 = state['conv2.weight'].numpy()
b2 = state['conv2.bias'].numpy()
q_w2, s_w2 = quantize_weight(w2)
q_b2, s_b2 = quantize_bias(b2, scale_out1, s_w2)
scale_out2 = 0.0625
M0_l2 = compute_dyadic_multiplier((scale_out1 * s_w2) / scale_out2, shift=19)

# Layer 3 (Conv3)
w3 = state['conv3.weight'].numpy()
b3 = state['conv3.bias'].numpy()
q_w3, s_w3 = quantize_weight(w3)
q_b3, s_b3 = quantize_bias(b3, scale_out2, s_w3)
scale_out3 = 0.0625
M0_l3 = compute_dyadic_multiplier((scale_out2 * s_w3) / scale_out3, shift=19)

# Head 1 (Conv4_1 - Classification)
w4_1 = state['conv4_1.weight'].numpy()
b4_1 = state['conv4_1.bias'].numpy()
q_w4_1, s_w4_1 = quantize_weight(w4_1)
q_b4_1, s_b4_1 = quantize_bias(b4_1, scale_out3, s_w4_1)
scale_out4_1 = 0.125
M0_head1 = compute_dyadic_multiplier((scale_out3 * s_w4_1) / scale_out4_1, shift=19)

# Head 2 (Conv4_2 - Bounding Box)
w4_2 = state['conv4_2.weight'].numpy()
b4_2 = state['conv4_2.bias'].numpy()
q_w4_2, s_w4_2 = quantize_weight(w4_2)
q_b4_2, s_b4_2 = quantize_bias(b4_2, scale_out3, s_w4_2)
scale_out4_2 = 0.0625
M0_head2 = compute_dyadic_multiplier((scale_out3 * s_w4_2) / scale_out4_2, shift=19)

print("\n--- P-Net Quantization Scales & Hardware M0 Multipliers ---")
print(f"Layer 0 (Conv1):   M0={M0_l0:5d}, shift=19, weights: {q_w1.shape}")
print(f"Layer 2 (Conv2):   M0={M0_l2:5d}, shift=19, weights: {q_w2.shape}")
print(f"Layer 3 (Conv3):   M0={M0_l3:5d}, shift=19, weights: {q_w3.shape}")
print(f"Head 1  (Cls 1x1): M0={M0_head1:5d}, shift=19, weights: {q_w4_1.shape}")
print(f"Head 2  (Box 1x1): M0={M0_head2:5d}, shift=19, weights: {q_w4_2.shape}")

# ------------------------------------------------------------------------------
# 2. Pack Weights and Biases for Hardware Systolic Array
# ------------------------------------------------------------------------------
# All weights concatenated in execution order:
# Layer 0: 10 * 3 * 3 * 3 = 270 bytes
# Layer 2: 16 * 10 * 3 * 3 = 1440 bytes
# Layer 3: 32 * 16 * 3 * 3 = 4608 bytes
# Head 1:   2 * 32 * 1 * 1 = 64 bytes
# Head 2:   4 * 32 * 1 * 1 = 128 bytes
# Total weights = 6510 bytes

all_weights = np.concatenate([
    q_w1.flatten(),
    q_w2.flatten(),
    q_w3.flatten(),
    q_w4_1.flatten(),
    q_w4_2.flatten()
])

all_biases = np.concatenate([
    q_b1.flatten(),
    q_b2.flatten(),
    q_b3.flatten(),
    q_b4_1.flatten(),
    q_b4_2.flatten()
])

weights_hex_path = HEX_DIR / "pnet_weights.hex"
bias_hex_path    = HEX_DIR / "pnet_bias.hex"

with open(weights_hex_path, "w") as f:
    for val in all_weights:
        u8 = int(val) & 0xFF
        f.write(f"{u8:02X}\n")

with open(bias_hex_path, "w") as f:
    for val in all_biases:
        u32 = int(val) & 0xFFFFFFFF
        f.write(f"{u32:08X}\n")

print(f"\nWrote {len(all_weights)} weight bytes -> {weights_hex_path}")
print(f"Wrote {len(all_biases)} bias words   -> {bias_hex_path}")

# ------------------------------------------------------------------------------
# 3. Generate Test Image Stimulus (Face vs Background)
# ------------------------------------------------------------------------------
test_face_img = BASE_DIR.parent / "ProTENS-V_V2.0" / "custom_cnn_d3" / "test_image_1.jpg"
if test_face_img.exists():
    img = Image.open(test_face_img).convert('RGB')
    img_12 = img.resize((12, 12), Image.BILINEAR)
    arr_face = np.array(img_12, dtype=np.int32) - 128 # range [-128, 127]
else:
    arr_face = np.random.randint(-20, 20, size=(12, 12, 3), dtype=np.int8)

face_hex_path = HEX_DIR / "pnet_face_patch.hex"
with open(face_hex_path, "w") as f:
    # 12x12x3 = 432 bytes
    for c in range(3):
        for h in range(12):
            for w in range(12):
                val = int(arr_face[h, w, c]) & 0xFF
                f.write(f"{val:02X}\n")

# Background stimulus: flat black / gray
bg_hex_path = HEX_DIR / "pnet_bg_patch.hex"
with open(bg_hex_path, "w") as f:
    for _ in range(432):
        f.write("80\n") # zero in signed int8 (0x80 = -128)

print(f"Wrote face patch stimulus -> {face_hex_path}")
print(f"Wrote bg patch stimulus   -> {bg_hex_path}")

# ------------------------------------------------------------------------------
# 4. Save metadata JSON
# ------------------------------------------------------------------------------
pnet_meta = {
    "model": "MTCNN_PNet_v3.4m",
    "total_weight_bytes": int(len(all_weights)),
    "total_bias_words": int(len(all_biases)),
    "layers": {
        "conv1": {"shape": list(q_w1.shape), "M0": int(M0_l0), "shift": 19},
        "conv2": {"shape": list(q_w2.shape), "M0": int(M0_l2), "shift": 19},
        "conv3": {"shape": list(q_w3.shape), "M0": int(M0_l3), "shift": 19},
        "conv4_1": {"shape": list(q_w4_1.shape), "M0": int(M0_head1), "shift": 19},
        "conv4_2": {"shape": list(q_w4_2.shape), "M0": int(M0_head2), "shift": 19}
    }
}

meta_path = HEX_DIR / "pnet_config.json"
with open(meta_path, "w") as f:
    json.dump(pnet_meta, f, indent=2)

print(f"Wrote configuration metadata -> {meta_path}")
print("P-Net INT8 packaging complete!")
