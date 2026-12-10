import os
import numpy as np

# -----------------------------------------------------------------------------
# Generate Clean Synthetic Digit 0 (28x28 normalized INT8 image)
# -----------------------------------------------------------------------------
img = np.zeros((28, 28), dtype=np.float32)
cy, cx = 14.0, 14.0
ry, rx = 8.5, 5.5
thickness = 2.2

for y in range(28):
    for x in range(28):
        dist = np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)
        pix_dist = abs(dist - 1.0) * min(rx, ry)
        if pix_dist < thickness:
            val = 1.0 - pix_dist / thickness
            img[y, x] = max(0.0, min(1.0, val))

# Quantize to INT8 [0..127]
img_int8 = np.clip(np.round(img * 127.0), 0, 127).astype(np.uint8)
raw_bytes = img_int8.flatten().tobytes()

out_dir = r"C:\Users\bikas\Downloads\temp\ProTENS-V_V3.0\golden_vectors"
os.makedirs(out_dir, exist_ok=True)

# Format into 128-bit hex lines (16 bytes per line)
# In Verilog $readmemh, temp_init_arr[i][7:0] is the rightmost byte of the line.
# To ensure act_mem_0 gets byte 0, act_mem_1 gets byte 1, etc.,
# each 16-byte chunk is formatted in reversed order (matching repack_weights.py).
hex_rows = []
for r in range(0, len(raw_bytes), 16):
    chunk = raw_bytes[r:r+16]
    if len(chunk) < 16:
        chunk += b"\x00" * (16 - len(chunk))
    hex_rows.append("".join(f"{b:02x}" for b in reversed(chunk)) + "\n")

out_path = os.path.join(out_dir, "input_custom_digit0.hex")
with open(out_path, "w") as f:
    f.writelines(hex_rows)

print(f"Generated {len(hex_rows)} hex rows -> {out_path}")

# Also display ASCII preview
print("\n--- ASCII Preview of Generated Test Image (Digit 0) ---")
print("      0         1         2     ")
print("      0123456789012345678901234567")
for r in range(28):
    row_chars = []
    for c in range(28):
        v = img_int8[r, c]
        if v > 80:
            row_chars.append("##")
        elif v > 30:
            row_chars.append("**")
        elif v > 5:
            row_chars.append("..")
        else:
            row_chars.append("  ")
    print(f"{r:2d} | " + "".join(row_chars))
