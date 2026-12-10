import os
import numpy as np

# -----------------------------------------------------------------------------
# Generate Clean Synthetic Digit 1 (28x28 normalized INT8 image)
# -----------------------------------------------------------------------------
img = np.zeros((28, 28), dtype=np.float32)

# Vertical stroke centered at column 14, rows 4..23
for y in range(4, 24):
    for x in range(12, 16):
        dist_x = abs(x - 13.5)
        val = max(0.0, 1.0 - dist_x / 1.5)
        img[y, x] = val

# Top serif angling up-left
for s in range(1, 5):
    img[4 + s, 13 - s] = max(img[4 + s, 13 - s], 0.8 - s * 0.15)

# Convert to INT8 [0..127]
img_int8 = np.clip(np.round(img * 127.0), 0, 127).astype(np.uint8)
raw_bytes = img_int8.flatten().tobytes()

out_dir = r"C:\Users\bikas\Downloads\temp\ProTENS-V_V3.0\golden_vectors"
os.makedirs(out_dir, exist_ok=True)

# Format into 128-bit hex lines (16 bytes per line) with reversed chunk packing
hex_rows = []
for r in range(0, len(raw_bytes), 16):
    chunk = raw_bytes[r:r+16]
    if len(chunk) < 16:
        chunk += b"\x00" * (16 - len(chunk))
    hex_rows.append("".join(f"{b:02x}" for b in reversed(chunk)) + "\n")

out_path = os.path.join(out_dir, "input_custom_digit1.hex")
with open(out_path, "w") as f:
    f.writelines(hex_rows)

print(f"Generated {len(hex_rows)} hex rows -> {out_path}")

# ASCII preview
print("\n--- ASCII Preview of Test Image (Digit 1) ---")
print("      0         1         2     ")
print("      0123456789012345678901234567")
for r in range(28):
    row_chars = []
    for c in range(28):
        v = img_int8[r, c]
        if v > 70:
            row_chars.append("##")
        elif v > 20:
            row_chars.append("**")
        else:
            row_chars.append("  ")
    print(f"{r:2d} | " + "".join(row_chars))
