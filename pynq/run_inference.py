#!/usr/bin/env python3
# ==============================================================================
# ProTENS-V V2.0 Standalone Terminal Inference Runner
# For PYNQ-Z2 (Run directly via PuTTY Serial Console — No Ethernet Required!)
# ==============================================================================

import os
import sys
import time
import argparse
import numpy as np
from protensv_driver import ProTENSVDriver

def parse_hex_image(hex_path):
    """Parses a 196-row x 16-byte hex file into a 3136-byte INT8 array and 28x28 image."""
    with open(hex_path, "r") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("//")]

    byte_list = []
    for line in lines:
        # Each line has 32 hex chars = 16 bytes. Lane 0 is the lowest byte (rightmost 2 chars).
        for i in range(16):
            start = 32 - 2 * (i + 1)
            byte_hex = line[start : start + 2]
            val = int(byte_hex, 16)
            if val >= 128:
                val -= 256
            byte_list.append(val)

    int8_buf = np.array(byte_list[:3136], dtype=np.int8)
    # The first 784 bytes are the 28x28 image
    img_28x28 = int8_buf[:784].reshape((28, 28))
    return int8_buf, img_28x28

def print_ascii_digit(img_28x28, title="INPUT DIGIT"):
    """Prints a 28x28 image as clean ASCII art in the PuTTY terminal."""
    chars = " .:-=+*#%@"
    print("\n+------------------------------------------------------------+")
    print(f"|                 {title:^26}                 |")
    print("+------------------------------------------------------------+")
    for r in range(28):
        row_str = "  "
        for c in range(28):
            val = int(img_28x28[r, c])
            idx = int(np.clip((val + 128) / 256.0 * (len(chars) - 1), 0, len(chars) - 1))
            row_str += chars[idx] + " "
        print(row_str)
    print("+------------------------------------------------------------+\n")

def main():
    parser = argparse.ArgumentParser(description="ProTENS-V Hardware Inference Runner on PYNQ-Z2")
    parser.add_argument("--image", type=str, default="", help="Path to custom image file (PNG/JPG/BMP)")
    parser.add_argument("--hex", type=str, default="", help="Path to input .hex file to test")
    parser.add_argument("--digit", type=int, default=-1, help="Digit (0-9) to test from golden_vectors/")
    parser.add_argument("--clock", type=float, default=12.5, help="Fabric clock frequency in MHz (default: 12.5 MHz for clean timing)")
    parser.add_argument("--bitstream", type=str, default="protensv.bit", help="Path to bitstream")
    args = parser.parse_args()

    print("==================================================================")
    print("  ProTENS-V V2.0 4-Core Systolic Neural Engine on PYNQ-Z2")
    print(f"  Target Fabric Clock: {args.clock} MHz")
    print("  Terminal Execution Mode (PuTTY Console)")
    print("==================================================================")

    if not os.path.exists(args.bitstream):
        print(f"[ERROR] Bitstream file '{args.bitstream}' not found!")
        print("Please ensure 'protensv.bit' and 'protensv.hwh' are placed in this folder.")
        sys.exit(1)

    # 1. Initialize Accelerator Overlay
    driver = ProTENSVDriver(args.bitstream, clock_mhz=args.clock)

    # 2. Determine Input Source
    hex_target = args.hex
    expected_class = None

    if args.image and os.path.exists(args.image):
        from preprocess_image import preprocess_image_file
        print(f"[INFO] Preprocessing input image: {args.image}")
        int8_img = preprocess_image_file(args.image)
        print_ascii_digit(int8_img, title=f"INPUT: {os.path.basename(args.image)}")
        driver.load_image(int8_img)
    else:
        if args.digit >= 0 and args.digit <= 9:
            expected_class = args.digit
            cand_path = f"golden_vectors/input_digit{args.digit}.hex"
            if os.path.exists(cand_path):
                hex_target = cand_path
            else:
                cand_path = f"input_digit{args.digit}.hex"
                if os.path.exists(cand_path):
                    hex_target = cand_path

        if hex_target and os.path.exists(hex_target):
            print(f"[INFO] Loading input image from: {hex_target}")
            int8_buf, img_28x28 = parse_hex_image(hex_target)
            print_ascii_digit(img_28x28, title=f"TEST DIGIT {expected_class if expected_class is not None else ''}")
            driver.load_image(int8_buf)
        else:
            print("[INFO] Running with pre-loaded on-chip memory (Default: Digit 7)")
            expected_class = 7

    # 3. Trigger Hardware Inference
    print("\n[INFO] Triggering hardware inference over AXI4-Lite...")
    t0 = time.time()
    res = driver.predict()
    t_roundtrip = (time.time() - t0) * 1000.0

    print("==================================================================")
    print(f"  >>> HARDWARE PREDICTION:    Digit {res['class']} <<<")
    print(f"  Hardware Clock Cycles:      {res['cycles']} cycles")
    print(f"  Hardware Latency:           {res['latency_ms']} ms (@ {res.get('clock_mhz', args.clock)} MHz)")
    print(f"  Total Roundtrip Time:       {t_roundtrip:.2f} ms")
    print(f"  Winning Logit Score:        {res['winning_logit']}")
    print("==================================================================")

    if expected_class is not None:
        if res['class'] == expected_class:
            print(f"[PASS] Hardware prediction matches Expected Digit {expected_class}!")
        else:
            print(f"[FAIL] Prediction {res['class']} does not match expected {expected_class}!")

if __name__ == "__main__":
    main()
