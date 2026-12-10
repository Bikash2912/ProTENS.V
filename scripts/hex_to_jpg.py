#!/usr/bin/env python3
"""
hex_to_jpg.py — Universal Hex-to-Image (JPG/PNG) Converter & Visualizer
========================================================================
Supports ANY .hex file regardless of size, shape, or data format:
  * 32-bit RGB words: 0xRRGGBB00 or 0x00RRGGBB (e.g. cascade.hex, 64x64)
  * 24-bit RGB words: 0xRRGGBB (e.g. pnet_extracted_roi_rgb.hex, 28x28)
  * 8-bit Grayscale:  0xGG (e.g. pnet_extracted_roi_gray.hex, 28x28)
  * 128-bit BRAM lines: 32 hex chars per line (16 INT8 values/line)
  * Arbitrary dimensions: Auto-detects square (N=H*W) or optimal factor pairs
  * Auto-upscales small images (e.g., 28x28 -> 280x280) for clear viewing

Usage:
  python hex_to_jpg.py <file.hex>                   # Convert single file
  python hex_to_jpg.py <file.hex> -w 28 -h 28       # Force width & height
  python hex_to_jpg.py --all                        # Convert all hex in current dir
  python hex_to_jpg.py --dir <path>                 # Convert all hex in directory
"""

import os
import sys
import math
import argparse
from PIL import Image
import numpy as np

def find_best_factor_pair(n):
    """Find factors (h, w) of n closest to a square."""
    root = int(math.isqrt(n))
    for f in range(root, 0, -1):
        if n % f == 0:
            return f, n // f
    return 1, n

def parse_hex_line(line):
    line = line.strip()
    if not line or line.startswith("//") or line.startswith("#") or line.startswith("@"):
        return None
    # Remove any prefix like 0x or trailing commas/semicolons
    line = line.replace("0x", "").replace("0X", "").replace(",", "").replace(";", "").strip()
    return line

def convert_hex_file(hex_path, out_dir=None, forced_w=None, forced_h=None, min_view_size=280):
    if not os.path.exists(hex_path):
        print(f"[ERROR] File not found: {hex_path}")
        return None

    if out_dir is None:
        out_dir = os.path.dirname(hex_path) or "."
    os.makedirs(out_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(hex_path))[0]

    with open(hex_path, "r", encoding="utf-8", errors="ignore") as f:
        raw_lines = [parse_hex_line(l) for l in f if parse_hex_line(l) is not None]

    if not raw_lines:
        print(f"[WARN] No valid hex lines found in {hex_path}")
        return None

    n_lines = len(raw_lines)
    sample_len = len(raw_lines[0])

    mode = "GRAY"
    img_array = None

    # --------------------------------------------------------------------------
    # Case 1: 32-bit hex words (8 hex chars per line) -> Likely 24-bit RGB packed
    # --------------------------------------------------------------------------
    if sample_len == 8:
        # Check byte pattern: e.g. RRGGBB00 vs 00RRGGBB
        words = [int(l, 16) for l in raw_lines]
        low_bytes = [w & 0xFF for w in words[:100]]
        high_bytes = [(w >> 24) & 0xFF for w in words[:100]]

        if all(b == 0 for b in low_bytes) and any(b != 0 for b in high_bytes):
            # Format: RRGGBB00
            r = np.array([(w >> 24) & 0xFF for w in words], dtype=np.uint8)
            g = np.array([(w >> 16) & 0xFF for w in words], dtype=np.uint8)
            b = np.array([(w >> 8) & 0xFF for w in words], dtype=np.uint8)
            mode = "RGB"
            pixels = np.stack([r, g, b], axis=-1)
        elif all(b == 0 for b in high_bytes) and any(b != 0 for b in low_bytes):
            # Format: 00RRGGBB
            r = np.array([(w >> 16) & 0xFF for w in words], dtype=np.uint8)
            g = np.array([(w >> 8) & 0xFF for w in words], dtype=np.uint8)
            b = np.array([w & 0xFF for w in words], dtype=np.uint8)
            mode = "RGB"
            pixels = np.stack([r, g, b], axis=-1)
        else:
            # Fallback 8-bit extraction or grayscale from lower byte
            gray = np.array([w & 0xFF for w in words], dtype=np.uint8)
            mode = "GRAY"
            pixels = gray

    # --------------------------------------------------------------------------
    # Case 2: 24-bit hex words (6 hex chars) -> Pure RGB (RRGGBB)
    # --------------------------------------------------------------------------
    elif sample_len == 6:
        words = [int(l, 16) for l in raw_lines]
        r = np.array([(w >> 16) & 0xFF for w in words], dtype=np.uint8)
        g = np.array([(w >> 8) & 0xFF for w in words], dtype=np.uint8)
        b = np.array([w & 0xFF for w in words], dtype=np.uint8)
        mode = "RGB"
        pixels = np.stack([r, g, b], axis=-1)

    # --------------------------------------------------------------------------
    # Case 3: 8-bit hex words (2 hex chars) -> Grayscale (GG)
    # --------------------------------------------------------------------------
    elif sample_len == 2:
        vals = [int(l, 16) for l in raw_lines]
        # Check if values are signed INT8 (-128..127) or unsigned UINT8 (0..255)
        pixels = np.array([v if v < 256 else v & 0xFF for v in vals], dtype=np.uint8)
        mode = "GRAY"

    # --------------------------------------------------------------------------
    # Case 4: 128-bit wide BRAM rows (32 hex chars per line)
    # --------------------------------------------------------------------------
    elif sample_len == 32:
        # Check if each line is a padded single activation word: {120'd0, 8'hVal}
        is_padded_single = all(l[:28] == '0' * 28 for l in raw_lines[:50])
        if is_padded_single:
            vals = [int(l[-2:], 16) for l in raw_lines]
            pixels = np.array(vals, dtype=np.uint8)
            mode = "GRAY"
            n_lines = len(pixels)
        else:
            byte_list = []
            for l in raw_lines:
                for b_idx in range(0, 32, 2):
                    byte_list.append(int(l[b_idx:b_idx+2], 16))
            pixels = np.array(byte_list, dtype=np.uint8)
            mode = "GRAY"
            n_lines = len(pixels)

    # --------------------------------------------------------------------------
    # Case 5: Arbitrary hex words -> Flatten bytes
    # --------------------------------------------------------------------------
    else:
        byte_list = []
        for l in raw_lines:
            val = int(l, 16)
            for shift in range(0, sample_len * 4, 8):
                byte_list.append((val >> shift) & 0xFF)
        pixels = np.array(byte_list, dtype=np.uint8)
        mode = "GRAY"
        n_lines = len(pixels)

    # --------------------------------------------------------------------------
    # Determine 2D Image Geometry (Height x Width)
    # --------------------------------------------------------------------------
    total_elements = len(pixels)
    if forced_w and forced_h and (forced_w * forced_h == total_elements):
        h, w = forced_h, forced_w
    elif total_elements == 4096:
        h, w = 64, 64
    elif total_elements == 784:
        h, w = 28, 28
    elif total_elements == 144:
        h, w = 12, 12
    elif total_elements == 676:
        h, w = 26, 26
    elif total_elements == 169:
        h, w = 13, 13
    elif total_elements == 121:
        h, w = 11, 11
    elif total_elements == 81:
        h, w = 9, 9
    elif total_elements == 49:
        h, w = 7, 7
    else:
        # Check square
        root = int(round(math.isqrt(total_elements)))
        if root * root == total_elements:
            h, w = root, root
        else:
            h, w = find_best_factor_pair(total_elements)

    # Reshape
    if mode == "RGB":
        img_data = pixels.reshape((h, w, 3))
        img = Image.fromarray(img_data, mode="RGB")
    else:
        img_data = pixels.reshape((h, w))
        img = Image.fromarray(img_data, mode="L")

    # --------------------------------------------------------------------------
    # Save Image Files: Native Size & Upscaled Viewing Size
    # --------------------------------------------------------------------------
    jpg_path = os.path.join(out_dir, f"{base_name}.jpg")
    img.save(jpg_path, quality=95)

    view_jpg_path = None
    if max(w, h) < min_view_size:
        scale = max(1, int(round(min_view_size / max(w, h))))
        upscaled_w = w * scale
        upscaled_h = h * scale
        img_view = img.resize((upscaled_w, upscaled_h), Image.NEAREST)
        view_jpg_path = os.path.join(out_dir, f"{base_name}_view_{upscaled_w}x{upscaled_h}.jpg")
        img_view.save(view_jpg_path, quality=95)

    print(f"[OK] {os.path.basename(hex_path)} -> Shape: {w}x{h} ({mode})")
    print(f"     Saved: {jpg_path}")
    if view_jpg_path:
        print(f"     Saved Viewable: {view_jpg_path}")

    return jpg_path

def main():
    parser = argparse.ArgumentParser(description="Convert any .hex file into a JPG image.")
    parser.add_argument("file", nargs="?", default=None, help="Path to .hex file to convert")
    parser.add_argument("-w", "--width", type=int, default=None, help="Force image width")
    parser.add_argument("-H", "--height", type=int, default=None, help="Force image height")
    parser.add_argument("--dir", default=None, help="Process all .hex files in a directory")
    parser.add_argument("--all", action="store_true", help="Process all .hex in current dir")
    args = parser.parse_args()

    if args.file:
        convert_hex_file(args.file, forced_w=args.width, forced_h=args.height)
    elif args.dir or args.all:
        target_dir = args.dir or "."
        hex_files = [os.path.join(target_dir, f) for f in os.listdir(target_dir) if f.lower().endswith(".hex")]
        print(f"Found {len(hex_files)} .hex files in {target_dir}...")
        for hf in hex_files:
            try:
                convert_hex_file(hf)
            except Exception as e:
                print(f"[SKIP] {hf}: {e}")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
