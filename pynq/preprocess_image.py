#!/usr/bin/env python3
# ==============================================================================
# ProTENS-V V2.0 Image Preprocessor & Hex Generator
# Converts any custom image (PNG/JPG/BMP) to MNIST-format 28x28 INT8 hex array.
# Can be run on PC (Windows/Linux) or directly on PYNQ-Z2 board.
# ==============================================================================

import os
import sys
import argparse
import numpy as np

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

def preprocess_image_file(image_path, invert=None):
    """
    Loads an image file, converts to 28x28 grayscale, normalizes,
    and returns a 28x28 numpy array of INT8 values [-128..127].
    """
    if not HAS_PIL:
        raise RuntimeError("Pillow (PIL) is required. Install via: pip install Pillow")

    img = Image.open(image_path).convert("L")
    arr = np.array(img, dtype=np.float32)

    # Auto-detect background polarity: MNIST digits are white on black background.
    # If the corners/borders are mostly bright (>128), it's dark text on white paper -> invert!
    border_mean = (arr[0, :].mean() + arr[-1, :].mean() + arr[:, 0].mean() + arr[:, -1].mean()) / 4.0
    should_invert = border_mean > 127.0 if invert is None else invert

    if should_invert:
        arr = 255.0 - arr

    # Resize with aspect ratio preserved to fit inside a 20x20 box inside 28x28
    # 1. Find bounding box of the digit
    threshold = 30.0
    active_rows = np.where(arr > threshold)[0]
    active_cols = np.where(arr > threshold)[1]

    if len(active_rows) > 0 and len(active_cols) > 0:
        ymin, ymax = active_rows.min(), active_rows.max() + 1
        xmin, xmax = active_cols.min(), active_cols.max() + 1
        crop = arr[ymin:ymax, xmin:xmax]
        crop_img = Image.fromarray(crop.astype(np.uint8))

        # Scale so longest side is 20 pixels
        w, h = crop_img.size
        if w > h:
            new_w = 20
            new_h = max(1, int(round(h * 20.0 / w)))
        else:
            new_h = 20
            new_w = max(1, int(round(w * 20.0 / h)))

        resample_mode = getattr(getattr(Image, 'Resampling', Image), 'BILINEAR', getattr(Image, 'BILINEAR', 2))
        crop_resized = crop_img.resize((new_w, new_h), resample_mode)
        resized_arr = np.array(crop_resized, dtype=np.float32)

        # Center in 28x28 image by center of mass
        canvas = np.zeros((28, 28), dtype=np.float32)
        start_y = (28 - new_h) // 2
        start_x = (28 - new_w) // 2
        canvas[start_y : start_y + new_h, start_x : start_x + new_w] = resized_arr
        final_28x28 = canvas
    else:
        # Fallback: direct 28x28 resize
        resample_mode = getattr(getattr(Image, 'Resampling', Image), 'BILINEAR', getattr(Image, 'BILINEAR', 2))
        resized = img.resize((28, 28), resample_mode)
        final_28x28 = np.array(resized, dtype=np.float32)
        if should_invert:
            final_28x28 = 255.0 - final_28x28

    # Normalize to [0.0 .. 1.0] and quantize to INT8 [0..127]
    norm = np.clip(final_28x28 / 255.0, 0.0, 1.0)
    int8_img = np.clip(np.round(norm * 127.0), 0, 127).astype(np.int8)
    return int8_img

def convert_to_hex_lines(int8_28x28):
    """
    Converts 28x28 INT8 array (784 bytes) into 196 rows of 16-byte hex strings (3,136 bytes padded).
    Each 16-byte chunk is stored in little-endian order (lane 0 is rightmost byte).
    """
    flat = int8_28x28.flatten().astype(np.uint8)
    buf = np.zeros(3136, dtype=np.uint8)
    buf[:784] = flat

    hex_lines = []
    for r in range(0, 3136, 16):
        chunk = buf[r : r + 16]
        # Rightmost 2 chars in hex row correspond to chunk[0]
        line = "".join(f"{b:02x}" for b in reversed(chunk)) + "\n"
        hex_lines.append(line)
    return hex_lines

def print_ascii_preview(int8_img, title="PREPROCESSED 28x28 DIGIT"):
    chars = " .:-=+*#%@"
    print("\n+------------------------------------------------------------+")
    print(f"|                 {title:^26}                 |")
    print("+------------------------------------------------------------+")
    for r in range(28):
        row_str = "  "
        for c in range(28):
            val = int(int8_img[r, c])
            idx = int(np.clip(val / 127.0 * (len(chars) - 1), 0, len(chars) - 1))
            row_str += chars[idx] + " "
        print(row_str)
    print("+------------------------------------------------------------+\n")

def main():
    parser = argparse.ArgumentParser(description="ProTENS-V Image Preprocessor")
    parser.add_argument("--image", type=str, required=True, help="Path to input image (PNG/JPG/BMP)")
    parser.add_argument("--output", type=str, default="", help="Output .hex file path (optional)")
    parser.add_argument("--invert", action="store_true", help="Force image color inversion")
    parser.add_argument("--no-invert", action="store_true", help="Disable color inversion")
    parser.add_argument("--run", action="store_true", help="Directly execute inference if on PYNQ board")
    args = parser.parse_args()

    invert_opt = None
    if args.invert:
        invert_opt = True
    elif args.no_invert:
        invert_opt = False

    print(f"[INFO] Preprocessing image: {args.image}")
    int8_img = preprocess_image_file(args.image, invert=invert_opt)
    print_ascii_preview(int8_img)

    hex_lines = convert_to_hex_lines(int8_img)

    out_path = args.output
    if not out_path:
        base, _ = os.path.splitext(args.image)
        out_path = base + ".hex"

    with open(out_path, "w") as f:
        f.writelines(hex_lines)
    print(f"[SUCCESS] Exported 196-row hardware hex file: {out_path}")

    if args.run:
        try:
            from protensv_driver import ProTENSVDriver
            print("[INFO] Executing hardware inference on PYNQ accelerator...")
            driver = ProTENSVDriver("protensv.bit", clock_mhz=12.5)
            driver.load_image(int8_img)
            res = driver.predict()
            print("==================================================================")
            print(f"  >>> HARDWARE PREDICTION: Digit {res['class']} <<<")
            print(f"  Latency: {res['latency_ms']} ms ({res['cycles']} cycles)")
            print(f"  Winning Logit: {res['winning_logit']}")
            print("==================================================================")
        except Exception as e:
            print(f"[NOTE] Hardware run skipped: {e}")

if __name__ == "__main__":
    main()
