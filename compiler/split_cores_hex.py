"""
================================================================================
 ProTENS-V (V2.0) — 4-Core Hex File Splitter
================================================================================
 Splits the unified weights and biases across the 4 physical hardware cores:
   - Core 0 gets Output Filters 0, 4, 8, 12...
   - Core 1 gets Output Filters 1, 5, 9, 13...
   - Core 2 gets Output Filters 2, 6, 10, 14...
   - Core 3 gets Output Filters 3, 7, 11, 15...

 Outputs:
   - weights_core0.hex, weights_core1.hex, weights_core2.hex, weights_core3.hex
   - biases_core0.hex,  biases_core1.hex,  biases_core2.hex,  biases_core3.hex
================================================================================
"""

import os, json, math, struct
import torch
import torch.nn as nn

# Model Definition matching training
class ProTENSV_CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(8)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(16)
        self.relu2 = nn.ReLU()

        self.conv3 = nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn3   = nn.BatchNorm2d(16)
        self.relu3 = nn.ReLU()

        self.fc1   = nn.Linear(16 * 4 * 4, 32)
        self.relu4 = nn.ReLU()

        self.fc2   = nn.Linear(32, 10)

def fold_conv_bn(conv, bn):
    with torch.no_grad():
        gamma, beta, mean, var, eps = bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.eps
        alpha = gamma / torch.sqrt(var + eps)
        w_folded = conv.weight * alpha.view(-1, 1, 1, 1)
        b_folded = beta - mean * alpha
        return w_folded, b_folded

def split_for_4cores(model_path="C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/protensv_best_model.pth", out_dir="./output_hex_4cores"):
    print("=" * 70)
    print(" ProTENS-V (V2.0) — Splitting Weights & Biases for 4 Cores")
    print("=" * 70)

    if not os.path.exists(model_path):
        print(f"[ERROR] Model file '{model_path}' not found! Place it in the current directory.")
        return

    os.makedirs(out_dir, exist_ok=True)

    model = ProTENSV_CNN()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    w1, b1 = fold_conv_bn(model.conv1, model.bn1)
    w2, b2 = fold_conv_bn(model.conv2, model.bn2)
    w3, b3 = fold_conv_bn(model.conv3, model.bn3)
    w4, b4 = model.fc1.weight.detach(), model.fc1.bias.detach()
    w5, b5 = model.fc2.weight.detach(), model.fc2.bias.detach()

    layers = [
        {"name": "conv1", "weight": w1, "bias": b1},
        {"name": "conv2", "weight": w2, "bias": b2},
        {"name": "conv3", "weight": w3, "bias": b3},
        {"name": "fc1",   "weight": w4, "bias": b4},
        {"name": "fc2",   "weight": w5, "bias": b5}
    ]

    core_weights_hex = {0: [], 1: [], 2: [], 3: []}
    core_biases_hex  = {0: [], 1: [], 2: [], 3: []}

    for lyr in layers:
        w = lyr["weight"]
        b = lyr["bias"]

        # Symmetric INT8 quantization scale
        s_w = float(torch.abs(w).max()) / 127.0
        w_int8 = torch.clamp(torch.round(w / s_w), -127, 127).to(torch.int8)

        s_bias = s_w * 0.007874  # standard input scale approx
        b_int32 = torch.round(b / s_bias).to(torch.int32)

        out_channels = w_int8.size(0)

        # Split output channels across the 4 cores
        for c_idx in range(out_channels):
            target_core = c_idx % 4

            # Bias for this channel
            bias_val = int(b_int32[c_idx].item())
            core_biases_hex[target_core].append(f"{bias_val & 0xFFFFFFFF:08x}\n")

            # Weights for this filter
            filter_bytes = w_int8[c_idx].flatten().numpy().tobytes()
            # Pad to 16 bytes (128-bit row)
            pad_len = (16 - (len(filter_bytes) % 16)) % 16
            filter_bytes += b"\x00" * pad_len

            for r in range(0, len(filter_bytes), 16):
                row_str = "".join(f"{b:02x}" for b in filter_bytes[r:r+16])
                core_weights_hex[target_core].append(row_str + "\n")

    # Save 4 separate weight and bias files
    for core in range(4):
        w_path = os.path.join(out_dir, f"weights_core{core}.hex")
        b_path = os.path.join(out_dir, f"biases_core{core}.hex")

        with open(w_path, "w") as f:
            f.writelines(core_weights_hex[core])

        with open(b_path, "w") as f:
            f.writelines(core_biases_hex[core])

        print(f" Core {core}: Exported {len(core_weights_hex[core])} weight rows -> {w_path}")
        print(f"          Exported {len(core_biases_hex[core])} bias words  -> {b_path}")

    print("=" * 70)
    print(f" ALL 4 CORES EXPORTED TO: {out_dir}")
    print("=" * 70)

if __name__ == "__main__":
    split_for_4cores()
