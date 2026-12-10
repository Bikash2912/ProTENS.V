"""
================================================================================
 ProTENS-V (V2.0) — Master Weight & Bias Repackaging Tool
================================================================================
 Converts protensv_best_model.pth and model_metadata.json into hardware-accurate
 hex files for the 4-core, 4x4 systolic accelerator:

   1. Fuses BatchNorm into Conv layers (w_folded, b_folded).
   2. Performs bit-exact INT8 weight and INT32 bias quantization using exact
      per-layer (s_in, s_w) scales from model_metadata.json.
   3. Distributes output channels across Core 0, 1, 2, 3 (filter % 4).
   4. Packs weights into Column-Major order to match systolic north-edge feed:
        - 1 BRAM row = 16 bytes (128 bits)
        - 4 consecutive rows form a 4x4 K-depth systolic tile.
   5. Formats biases into 512-bit lines (128 hex digits):
        - 4 quarters of 128-bit beats {b3, b2, b1, b0} replicated across all 4 PEs.
   6. Writes clean output files into output_hex/ ready for RTL testbenches (TB10).
================================================================================
"""

import os
import json
import torch
import torch.nn as nn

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
        gamma = bn.weight
        beta  = bn.bias
        mean  = bn.running_mean
        var   = bn.running_var
        eps   = bn.eps
        alpha = gamma / torch.sqrt(var + eps)
        w_folded = conv.weight * alpha.view(-1, 1, 1, 1)
        b_folded = beta - mean * alpha
        return w_folded, b_folded

def repack_all(
    model_path="C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/protensv_best_model.pth",
    meta_path="C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/output_hex/model_metadata.json",
    out_dir="C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/output_hex"
):
    print("=" * 75)
    print(" ProTENS-V V2.0: Repackaging Weights & Biases for 4 Cores")
    print("=" * 75)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {model_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found at: {meta_path}")

    with open(meta_path, "r") as f:
        metadata = json.load(f)

    meta_lookup = {lyr["name"]: lyr for lyr in metadata["layers"]}

    # Load PyTorch model
    model = ProTENSV_CNN()
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    # Fuse BatchNorm into Convs
    w1, b1 = fold_conv_bn(model.conv1, model.bn1)
    w2, b2 = fold_conv_bn(model.conv2, model.bn2)
    w3, b3 = fold_conv_bn(model.conv3, model.bn3)
    # Permute Conv weights from PyTorch (C_out, C_in, kH, kW) to hardware (C_out, kH, kW, C_in)
    w1 = w1.permute(0, 2, 3, 1).contiguous()
    w2 = w2.permute(0, 2, 3, 1).contiguous()
    w3 = w3.permute(0, 2, 3, 1).contiguous()
    w4, b4 = model.fc1.weight.detach(), model.fc1.bias.detach()
    # Transpose FC1 weights from PyTorch (C_in, H, W) = (16, 4, 4) to hardware HWC = (4, 4, 16)
    w4 = w4.view(32, 16, 4, 4).permute(0, 2, 3, 1).contiguous().view(32, 256)
    w5, b5 = model.fc2.weight.detach(), model.fc2.bias.detach()

    layers = [
        {"name": "conv1", "weight": w1, "bias": b1, "type": "conv"},
        {"name": "conv2", "weight": w2, "bias": b2, "type": "conv"},
        {"name": "conv3", "weight": w3, "bias": b3, "type": "conv"},
        {"name": "fc1",   "weight": w4, "bias": b4, "type": "fc"},
        {"name": "fc2",   "weight": w5, "bias": b5, "type": "fc"},
    ]

    # Data structures for 4 physical cores
    # Each core gets a list of 128-bit rows for weights (32 hex characters)
    # and 512-bit rows for biases (128 hex characters)
    core_weights_hex = {0: [], 1: [], 2: [], 3: []}
    core_biases_hex  = {0: [], 1: [], 2: [], 3: []}

    for lyr in layers:
        lname = lyr["name"]
        meta = meta_lookup[lname]
        w = lyr["weight"]
        b = lyr["bias"]

        s_in = meta["s_in"]
        s_w  = meta["s_w"]
        s_bias = s_in * s_w

        print(f"\n[Processing Layer: {lname}]")
        print(f"  Shape: {list(w.shape)}, Biases: {list(b.shape)}")
        print(f"  Scales: s_in={s_in:.8f}, s_w={s_w:.8f} -> s_bias={s_bias:.10f}")

        # INT8 symmetric quantization
        w_int8 = torch.clamp(torch.round(w / s_w), -127, 127).to(torch.int8)

        # Exact INT32 bias quantization
        b_int32 = torch.round(b / s_bias).to(torch.int32)

        out_ch = w_int8.size(0)

        # ---------------------------------------------------------------------
        # 1. Bias Packing: 4 filters per core group
        # In V2, core c handles output filters: c, c+4, c+8, c+12...
        # Each tile drain produces 4 outputs. 4 PEs in a column compute 1 filter.
        # A 512-bit bias row holds 4 quarters of 128-bit words {b3, b2, b1, b0}.
        # ---------------------------------------------------------------------
        for core in range(4):
            # Gather filters assigned to this core
            core_filter_indices = [idx for idx in range(out_ch) if idx % 4 == core]

            # Process in groups of 4 filters (corresponding to a 4-channel pass)
            for g in range(0, len(core_filter_indices), 4):
                group_ch = core_filter_indices[g:g+4]
                # Pad to 4 channels if remaining < 4 (e.g. FC2 has 10 classes -> core 0 has 3, core 1 has 3, core 2 has 2, core 3 has 2)
                b_vals = []
                for ch in group_ch:
                    b_vals.append(int(b_int32[ch].item()))
                while len(b_vals) < 4:
                    b_vals.append(0)

                # Format as 128-bit little-endian quarter: {b3, b2, b1, b0}
                # Lane 0 is lowest 32 bits (b0), Lane 3 is highest 32 bits (b3)
                q_hex = (
                    f"{b_vals[3] & 0xFFFFFFFF:08x}"
                    f"{b_vals[2] & 0xFFFFFFFF:08x}"
                    f"{b_vals[1] & 0xFFFFFFFF:08x}"
                    f"{b_vals[0] & 0xFFFFFFFF:08x}"
                )
                # Replicate across all 4 quarters to form 512-bit row (128 hex digits)
                row_512_hex = q_hex * 4
                core_biases_hex[core].append(row_512_hex + "\n")

        # ---------------------------------------------------------------------
        # 2. Weight Packing: Column-Major 4x4 Tiling
        # For each core, its assigned filters must be arranged into 16-byte rows.
        # When SYS_LOAD streams K=4, Column c receives weights for filter c.
        # ---------------------------------------------------------------------
        for core in range(4):
            core_filter_indices = [idx for idx in range(out_ch) if idx % 4 == core]

            for g in range(0, len(core_filter_indices), 4):
                group_ch = core_filter_indices[g:g+4]

                # Flatten weights for each filter in this group
                f_bytes = []
                for ch in group_ch:
                    raw_b = w_int8[ch].flatten().numpy().tobytes()
                    f_bytes.append(raw_b)

                # If fewer than 4 filters, pad with zeros
                while len(f_bytes) < 4:
                    f_bytes.append(b"\x00" * len(f_bytes[0]))

                k_depth = len(f_bytes[0])
                for k_idx in range(k_depth):
                    col0_b = f_bytes[0][k_idx]
                    col1_b = f_bytes[1][k_idx]
                    col2_b = f_bytes[2][k_idx]
                    col3_b = f_bytes[3][k_idx]

                    row_bytes = bytearray(16)
                    row_bytes[0] = col0_b
                    row_bytes[1] = col1_b
                    row_bytes[2] = col2_b
                    row_bytes[3] = col3_b

                    row_hex = "".join(f"{b:02x}" for b in reversed(row_bytes))
                    core_weights_hex[core].append(row_hex + "\n")

    # -------------------------------------------------------------------------
    # Save 4 core weight files and 4 core bias files
    # -------------------------------------------------------------------------
    os.makedirs(out_dir, exist_ok=True)
    print("\n" + "=" * 75)
    print(" WRITING REPACKED HEX FILES")
    print("=" * 75)

    for core in range(4):
        w_path = os.path.join(out_dir, f"weights_core{core}.hex")
        b_path = os.path.join(out_dir, f"bias_core{core}.hex")

        with open(w_path, "w") as f:
            f.writelines(core_weights_hex[core])

        with open(b_path, "w") as f:
            f.writelines(core_biases_hex[core])

        print(f" Core {core}:")
        print(f"   -> Weights: {len(core_weights_hex[core]):4d} rows (128-bit) written to {os.path.basename(w_path)}")
        print(f"   -> Biases:  {len(core_biases_hex[core]):4d} rows (512-bit) written to {os.path.basename(b_path)}")

    print("\n[SUCCESS] All 4-core weight and bias files repacked successfully!")

if __name__ == "__main__":
    repack_all()
