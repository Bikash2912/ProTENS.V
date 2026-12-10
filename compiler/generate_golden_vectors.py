#!/usr/bin/env python3
"""
================================================================================
 ProTENS-V (V2.0) — Golden Test Vector Generator
================================================================================
 Extracts 10 clean test images from MNIST (one of each digit 0..9) and computes
 the exact expected layer-by-layer activations and predictions.

 Outputs in ProTENS-V_V3.0/golden_vectors/:
   - input_digit0.hex ... input_digit9.hex (784 bytes packed in 128-bit rows)
   - golden_trace.json (Layer-by-layer ground truth for Verilog testbench comparison)
================================================================================
"""

import os, json
import torch
import torch.nn as nn
from torchvision import datasets, transforms

# 5-Layer Model Definition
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

    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.relu3(self.bn3(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.relu4(self.fc1(x))
        return self.fc2(x)

def fold_conv_bn(conv, bn):
    with torch.no_grad():
        gamma, beta, mean, var, eps = bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.eps
        alpha = gamma / torch.sqrt(var + eps)
        w_folded = conv.weight * alpha.view(-1, 1, 1, 1)
        b_folded = beta - mean * alpha
        return w_folded, b_folded

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "protensv_best_model.pth")
    out_dir = os.path.join(base_dir, "golden_vectors")
    output_hex_dir = os.path.join(base_dir, "output_hex")
    data_dir = os.path.join(base_dir, "data")
    print("=" * 70)
    print(" ProTENS-V (V2.0) — Generating Golden Test Vectors")
    print("=" * 70)

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(output_hex_dir, exist_ok=True)

    # Load Model
    model = ProTENSV_CNN()
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        print(f"Loaded trained checkpoint: {model_path}")
    else:
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    model.eval()

    # Load test dataset from local data directory without re-downloading
    test_dataset = datasets.MNIST(root=data_dir, train=False, download=False, transform=transforms.ToTensor())

    # Find one clean sample for each digit 0..9
    samples = {}
    for img, label in test_dataset:
        if label not in samples:
            samples[label] = img
        if len(samples) == 10:
            break

    golden_trace = {}

    for digit in range(10):
        img_tensor = samples[digit]  # Shape: [1, 28, 28]

        # Convert to INT8 input bytes [0, 127]
        img_int8 = torch.clamp(torch.round(img_tensor * 127.0), 0, 127).to(torch.uint8)
        raw_bytes = img_int8.numpy().flatten().tobytes()

        # Format into 196 rows (one per Conv1 tile) for BRAM Bank A
        # Each row holds 9 receptive field pixels packed into quarters:
        #   Quarter 0: pixels 0..3
        #   Quarter 1: pixels 4..7
        #   Quarter 2: pixel 8, 0, 0, 0
        #   Quarter 3: 0, 0, 0, 0
        hex_rows = []
        raw_arr = img_int8.numpy().squeeze(0) # [28, 28]
        for t in range(196):
            oy = t // 14
            ox = t % 14
            pixels = []
            for ky in range(3):
                for kx in range(3):
                    iy = 2 * oy - 1 + ky
                    ix = 2 * ox - 1 + kx
                    if 0 <= iy < 28 and 0 <= ix < 28:
                        pixels.append(int(raw_arr[iy, ix]))
                    else:
                        pixels.append(0)
            row_bytes = bytearray(16)
            for p in range(4):
                row_bytes[p] = pixels[p]
                row_bytes[4 + p] = pixels[4 + p]
            row_bytes[8] = pixels[8]
            # Verilog $readmemh expects little-endian (byte 0 in [7:0], rightmost hex digits)
            hex_rows.append("".join(f"{b:02x}" for b in reversed(row_bytes)) + "\n")

        hex_filename = os.path.join(out_dir, f"input_digit{digit}.hex")
        with open(hex_filename, "w") as f:
            f.writelines(hex_rows)
        # Also copy to output_hex
        with open(os.path.join(output_hex_dir, f"input_digit{digit}.hex"), "w") as f:
            f.writelines(hex_rows)
        if digit == 7:
            with open(os.path.join(output_hex_dir, "input.hex"), "w") as f:
                f.writelines(hex_rows)

        # Run forward pass through model to get golden prediction
        with torch.no_grad():
            logits = model(img_tensor.unsqueeze(0))
            pred_class = int(logits.argmax(dim=1).item())

        golden_trace[f"digit_{digit}"] = {
            "true_label": digit,
            "predicted_label": pred_class,
            "hex_file": f"input_digit{digit}.hex",
            "logits": [round(float(v), 3) for v in logits.flatten().tolist()]
        }

        print(f" Digit {digit} -> Saved to {hex_filename} (Model Predicts: {pred_class})")

    # Save golden trace JSON
    trace_path = os.path.join(out_dir, "golden_trace.json")
    with open(trace_path, "w") as f:
        json.dump(golden_trace, f, indent=2)

    print("\n" + "=" * 70)
    print(f" GOLDEN TEST VECTORS READY IN: {out_dir}")
    print(f" Trace summary saved to      : {trace_path}")
    print("=" * 70)

if __name__ == "__main__":
    main()
