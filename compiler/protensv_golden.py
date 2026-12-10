#!/usr/bin/env python3
"""
================================================================================
 ProTENS-V (V2.0) — Bit-Exact INT8 Golden Reference Inference Engine
================================================================================
 Runs the full 5-layer CNN using quantized INT8 weights and INT32 accumulators,
 exactly matching the hardware's computation path:

   Layer 1 (Conv1) : 1 → 8 ch, 3×3, stride 2, pad 1, ReLU   (28×28 → 14×14)
   Layer 2 (Conv2) : 8 → 16 ch, 3×3, stride 2, pad 1, ReLU  (14×14 → 7×7)
   Layer 3 (Conv3) : 16 → 16 ch, 3×3, stride 2, pad 1, ReLU (7×7 → 4×4)
   Layer 4 (FC1)   : 256 → 32, ReLU
   Layer 5 (FC2)   : 32 → 10, no ReLU (class logits)

 Hardware Re-Quantisation:
   product = acc_int32 × M0_unsigned16
   shifted = round_half_up(product >>> shift_n)
   if relu and shifted < 0: shifted = 0
   out_int8 = clamp(shifted, -128, 127)

 Usage:
   python protensv_golden.py               # Run golden inference on 10 MNIST digits
   python protensv_golden.py --verbose      # Show intermediate activations

 Requires: torch, torchvision, numpy  (same as Kaggle environment)
================================================================================
"""

import os, sys, json, argparse
import numpy as np

# ---------- Paths ----------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
MODEL_PATH  = os.path.join(PROJECT_DIR, "protensv_best_model.pth")
GOLDEN_DIR  = os.path.join(PROJECT_DIR, "golden_vectors")
META_PATH   = os.path.join(PROJECT_DIR, "output_hex", "model_metadata.json")

# ---------- Helpers ----------
def clamp8(v):
    """Clamp to signed INT8 range [-128, 127]."""
    return int(max(-128, min(127, v)))

def requantize(acc_int32, m0, shift_n, relu):
    """
    Hardware-matching re-quantisation of a single INT32 accumulator.
    m0      : unsigned 16-bit multiplier (0 .. 65535)
    shift_n : right-shift amount (0 .. 31)
    relu    : boolean — clamp negative to zero before saturation
    """
    # Product is signed-48 = acc(s32) × M0(u16)
    product = int(acc_int32) * int(m0)
    # Round-half-up arithmetic right shift
    if shift_n > 0:
        product = (product + (1 << (shift_n - 1))) >> shift_n
    # ReLU
    if relu and product < 0:
        product = 0
    # INT8 saturation
    return clamp8(product)


# ============================================================================
#  CONV2D — bit-exact INT8 with INT32 accumulators
# ============================================================================
def conv2d_int8(act, weight, bias, stride, m0, shift_n, relu=True, label=""):
    """
    Parameters
    ----------
    act    : np.ndarray, shape (H, W, C_in),  dtype int8
    weight : np.ndarray, shape (C_out, kH, kW, C_in), dtype int8
    bias   : np.ndarray, shape (C_out,), dtype int32
    stride : int
    m0, shift_n : requantisation parameters
    relu   : bool

    Returns
    -------
    np.ndarray, shape (oH, oW, C_out), dtype int8
    """
    H, W, C_in = act.shape
    C_out, kH, kW, kC = weight.shape
    assert kC == C_in, f"Weight C_in ({kC}) != act C_in ({C_in})"
    pad = (kH - 1) // 2          # symmetric padding (= 1 for 3×3)
    oH = (H + 2 * pad - kH) // stride + 1
    oW = (W + 2 * pad - kW) // stride + 1

    # Zero-pad the input (INT8 zeros)
    padded = np.zeros((H + 2 * pad, W + 2 * pad, C_in), dtype=np.int8)
    padded[pad:pad + H, pad:pad + W, :] = act

    out = np.zeros((oH, oW, C_out), dtype=np.int8)

    for oy in range(oH):
        for ox in range(oW):
            for co in range(C_out):
                acc = int(bias[co])                        # 32-bit bias pre-load
                for ky in range(kH):
                    for kx in range(kW):
                        for ci in range(C_in):
                            iy = oy * stride + ky
                            ix = ox * stride + kx
                            acc += int(padded[iy, ix, ci]) * int(weight[co, ky, kx, ci])
                out[oy, ox, co] = requantize(acc, m0, shift_n, relu)

    if label:
        nz = int(np.count_nonzero(out))
        print(f"   {label:12s} -> ({oH}×{oW}×{C_out}) = {oH*oW*C_out:5d} bytes, "
              f"non-zero: {nz}, range [{int(out.min())}..{int(out.max())}]")
    return out


# ============================================================================
#  FC — bit-exact INT8 matmul
# ============================================================================
def fc_int8(act, weight, bias, m0, shift_n, relu=True, label=""):
    """
    Parameters
    ----------
    act    : np.ndarray, shape (N,),    dtype int8
    weight : np.ndarray, shape (C_out, N), dtype int8
    bias   : np.ndarray, shape (C_out,), dtype int32

    Returns
    -------
    np.ndarray, shape (C_out,), dtype int8
    """
    C_out, N = weight.shape
    assert act.shape[0] == N, f"FC input size {act.shape[0]} != weight cols {N}"

    out = np.zeros(C_out, dtype=np.int8)
    for co in range(C_out):
        acc = int(bias[co])
        for i in range(N):
            acc += int(act[i]) * int(weight[co, i])
        out[co] = requantize(acc, m0, shift_n, relu)

    if label:
        print(f"   {label:12s} -> ({C_out},)  values: {list(out)}")
    return out


# ============================================================================
#  Model Loading — Fold BN + Quantize
# ============================================================================
def load_and_quantize():
    """Load the PyTorch model, fold BatchNorm, quantize to INT8 weights / INT32 biases."""
    import torch
    import torch.nn as nn

    class ProTENSV_CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 8, 3, stride=2, padding=1, bias=False)
            self.bn1   = nn.BatchNorm2d(8)
            self.relu1 = nn.ReLU()
            self.conv2 = nn.Conv2d(8, 16, 3, stride=2, padding=1, bias=False)
            self.bn2   = nn.BatchNorm2d(16)
            self.relu2 = nn.ReLU()
            self.conv3 = nn.Conv2d(16, 16, 3, stride=2, padding=1, bias=False)
            self.bn3   = nn.BatchNorm2d(16)
            self.relu3 = nn.ReLU()
            self.fc1   = nn.Linear(256, 32)
            self.relu4 = nn.ReLU()
            self.fc2   = nn.Linear(32, 10)

    def fold_bn(conv, bn):
        with torch.no_grad():
            gamma, beta = bn.weight, bn.bias
            mean, var, eps = bn.running_mean, bn.running_var, bn.eps
            alpha = gamma / torch.sqrt(var + eps)
            w = conv.weight * alpha.view(-1, 1, 1, 1)
            b = beta - mean * alpha
        return w.numpy(), b.numpy()

    model = ProTENSV_CNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    print(f" Loaded checkpoint: {MODEL_PATH}")

    # Fold BN into Conv
    w1_f, b1_f = fold_bn(model.conv1, model.bn1)
    w2_f, b2_f = fold_bn(model.conv2, model.bn2)
    w3_f, b3_f = fold_bn(model.conv3, model.bn3)
    w4_f = model.fc1.weight.detach().numpy()
    b4_f = model.fc1.bias.detach().numpy()
    w5_f = model.fc2.weight.detach().numpy()
    b5_f = model.fc2.bias.detach().numpy()

    # Per-layer input/output activation scales  (from model_metadata.json calibration)
    # s_in for the very first layer = 1/127 (pixel range 0..127 mapped to 0..1 in float)
    s_pixel = 1.0 / 127.0

    layers_float = [
        ("conv1", w1_f, b1_f, 2, True),
        ("conv2", w2_f, b2_f, 2, True),
        ("conv3", w3_f, b3_f, 2, True),
        ("fc1",   w4_f, b4_f, 1, True),
        ("fc2",   w5_f, b5_f, 1, False),
    ]

    # Calibrate scales layer by layer
    # For a symmetric INT8 weight quantisation: s_w = max|w| / 127
    # Bias scale = s_in * s_w  (so bias_int32 = round(bias_float / (s_in * s_w)))
    # Output scale: s_out is chosen from calibration (model_metadata.json values)
    # M0 / 2^shift = (s_in * s_w) / s_out

    if os.path.exists(META_PATH):
        meta = json.load(open(META_PATH))
        print(f" Using calibrated scales from {META_PATH}")
    else:
        meta = None
        print(" [WARN] model_metadata.json not found; computing scales from scratch")

    quantised_layers = []
    s_in = s_pixel      # first layer's input scale

    for idx, (name, w_f, b_f, stride, relu) in enumerate(layers_float):
        # Weight quantisation
        s_w = float(np.abs(w_f).max()) / 127.0
        w_int8 = np.clip(np.round(w_f / s_w), -127, 127).astype(np.int8)

        # Bias quantisation
        s_bias = s_in * s_w
        b_int32 = np.round(b_f / s_bias).astype(np.int32)

        # Output scale & re-quantisation params
        if meta:
            m_layer = meta["layers"][idx]
            m0      = int(m_layer["m0"])
            shift_n = int(m_layer["shift"])
            s_out   = float(m_layer["s_out"])
        else:
            # Estimate output scale from float inference
            s_out = s_in * s_w  # placeholder (will be inaccurate for deep layers)
            m0, shift_n = 1, 0
            for sn in range(30):
                candidate = round((s_in * s_w / s_out) * (1 << sn))
                if 1 <= candidate < 65536:
                    m0 = candidate
                    shift_n = sn
                    break

        # For conv layers: weight shape is (C_out, C_in, kH, kW) in PyTorch
        # We need (C_out, kH, kW, C_in) for our HWC convolution
        if w_int8.ndim == 4:
            w_int8 = np.transpose(w_int8, (0, 2, 3, 1))  # OIHW -> OHW I

        quantised_layers.append({
            "name":    name,
            "weight":  w_int8,
            "bias":    b_int32,
            "stride":  stride,
            "m0":      m0,
            "shift":   shift_n,
            "relu":    relu,
            "s_in":    s_in,
            "s_w":     s_w,
            "s_out":   s_out,
        })

        print(f"   {name:6s}: W{list(w_int8.shape)}, B[{len(b_int32)}], "
              f"M0={m0:5d}, shift={shift_n:2d}, relu={'Y' if relu else 'N'}, "
              f"s_in={s_in:.6f}, s_w={s_w:.6f}, s_out={s_out:.6f}")

        s_in = s_out          # next layer's input scale = this layer's output scale

    return quantised_layers


# ============================================================================
#  Input Image Loading from Golden Hex Files
# ============================================================================
def load_image_hex(path):
    """
    Parse an input_digitX.hex file into a 28×28×1 UINT8 numpy array.

    Hex format (from generate_golden_vectors.py):
      - 49 lines, each 32 hex chars = 16 bytes
      - byte[i] = hex_string[2*i : 2*i+2]  (NO byte reversal)
      - Total: 784 bytes = 28×28 pixels, values 0..127
    """
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    pixels = []
    for line in lines:
        for i in range(0, len(line), 2):
            pixels.append(int(line[i:i+2], 16))
    # Take first 784 pixels
    pixels = pixels[:784]
    while len(pixels) < 784:
        pixels.append(0)
    # These are unsigned [0..127] but we treat as signed int8 (all non-negative)
    return np.array(pixels, dtype=np.int8).reshape(28, 28, 1)


# ============================================================================
#  Full Inference Pipeline
# ============================================================================
def run_inference(layers, image, verbose=False):
    """
    Run the full 5-layer CNN inference on a single 28×28×1 INT8 image.

    Returns
    -------
    predicted_class : int
    logits_int8     : np.ndarray of shape (10,)
    intermediates   : dict of layer activations (if verbose)
    """
    intermediates = {}
    x = image   # (28, 28, 1) int8

    for i, lyr in enumerate(layers):
        name = lyr["name"]
        if lyr["weight"].ndim == 4:
            # Convolution layer
            x = conv2d_int8(
                x, lyr["weight"], lyr["bias"],
                lyr["stride"], lyr["m0"], lyr["shift"], lyr["relu"],
                label=name if verbose else ""
            )
        else:
            # Fully-connected layer (flatten input first)
            if x.ndim > 1:
                x = x.flatten()
            x = fc_int8(
                x, lyr["weight"], lyr["bias"],
                lyr["m0"], lyr["shift"], lyr["relu"],
                label=name if verbose else ""
            )
        if verbose:
            intermediates[name] = x.copy()

    # Argmax over the 10 class logits (INT8 values)
    logits = x if x.ndim == 1 else x.flatten()
    predicted = int(np.argmax(logits))
    return predicted, logits, intermediates


# ============================================================================
#  Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="ProTENS-V INT8 Golden Reference")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    print("=" * 74)
    print(" ProTENS-V (V2.0) — Bit-Exact INT8 Golden Reference Inference Engine")
    print("=" * 74)

    # Load and quantise
    layers = load_and_quantize()

    print()
    print("-" * 74)
    print(" Running Inference on 10 Golden MNIST Digits...")
    print("-" * 74)

    results = {}
    correct = 0

    for digit in range(10):
        hex_path = os.path.join(GOLDEN_DIR, f"input_digit{digit}.hex")
        if not os.path.exists(hex_path):
            print(f" [SKIP] {hex_path} not found")
            continue

        image = load_image_hex(hex_path)

        if args.verbose:
            print(f"\n--- Digit {digit} ---")
            print(f"   Input: {int(np.count_nonzero(image))} non-zero pixels, "
                  f"range [{int(image.min())}..{int(image.max())}]")

        pred, logits, _ = run_inference(layers, image, verbose=args.verbose)

        status = "PASS" if pred == digit else "FAIL"
        if pred == digit:
            correct += 1

        results[f"digit_{digit}"] = {
            "true": digit,
            "predicted": pred,
            "logits_int8": [int(v) for v in logits],
            "status": status,
        }

        logit_str = " ".join(f"{int(v):4d}" for v in logits)
        marker = "[PASS]" if pred == digit else "[FAIL]"
        print(f"   Digit {digit}: pred={pred} [{status}] {marker}  logits=[{logit_str}]")

    print()
    print("=" * 74)
    acc = correct / max(len(results), 1) * 100
    print(f" INT8 CLASSIFICATION ACCURACY: {correct}/{len(results)} ({acc:.0f}%)")
    print("=" * 74)

    # Save results
    out_path = os.path.join(GOLDEN_DIR, "int8_golden_trace.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f" Saved INT8 golden trace to: {out_path}")

    return 0 if correct == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
