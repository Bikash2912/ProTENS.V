#!/usr/bin/env python3
import os
import sys
import numpy as np

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CUR_DIR)
from protensv_driver import ProTENSVDriver

# 1. Inspect lines of input_digit0.hex on disk
print("=" * 65)
print("=== [1] INSPECTING input_digit0.hex ON DISK ===")
hex_path = os.path.join(CUR_DIR, "output_hex", "input_digit0.hex")
if not os.path.exists(hex_path):
    hex_path = "input_digit0.hex"
if not os.path.exists(hex_path):
    print(f"ERROR: {hex_path} not found!")
    sys.exit(1)

with open(hex_path) as f:
    lines = [l.strip() for l in f if l.strip()]
print(f"Total lines in file: {len(lines)}")
for idx in [0, 10, 34, 35, 49, 50]:
    if idx < len(lines):
        print(f"  Line {idx:3d}: {lines[idx]}")

# 2. Test direct AXI write to Activation RAM window (0x1000)
bit_path = os.path.join(CUR_DIR, "protensv.bit")
driver = ProTENSVDriver(bit_path, clock_mhz=12.5)

def read_hw_row(core_id, row_addr):
    driver.accel.write(driver.REG_DBG_CORE, int(core_id))
    driver.accel.write(driver.REG_DBG_ADDR, int(row_addr))
    w = [driver.accel.read(0x2000 + 4*i) for i in range(4)]
    return list(np.array(w, dtype=np.uint32).view(np.int8))

print("\n=== [2] TESTING DIRECT AXI ACTIVATION WRITE PATTERN ===")
# Write test pattern to Row 34 in 0x1000 window: offset = 0x1000 + 34*16 = 0x1220
base_offset = 0x1000 + (34 * 16)
driver.accel.write(base_offset + 0,  0x11223344)
driver.accel.write(base_offset + 4,  0x55667788)
driver.accel.write(base_offset + 8,  0x99AABBCC)
driver.accel.write(base_offset + 12, 0x12345678) # 4th word commits the row

# Check Bank A Row 34
row_a34 = read_hw_row(0, 34)
print(f"  Bank A Row  34 readback: {row_a34} (Non-zero: {np.count_nonzero(row_a34)})")

# Check Bank B Row 34 (physical 512 + 34 = 546)
row_b34 = read_hw_row(0, 512 + 34)
print(f"  Bank B Row  34 readback: {row_b34} (Non-zero: {np.count_nonzero(row_b34)})")

# 3. Test load_image_from_hex and check Bank A
print("\n=== [3] TESTING load_image_from_hex ===")
driver.load_image_from_hex(hex_path)
for r in [0, 34, 35, 49]:
    row = read_hw_row(0, r)
    print(f"  Bank A Row {r:3d}: non-zeros = {np.count_nonzero(row)} | {row}")
print("=" * 65)
