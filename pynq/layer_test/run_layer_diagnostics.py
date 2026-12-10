#!/usr/bin/env python3
# ==============================================================================
#  ProTENS-V V2.0: Silicon Layer-by-Layer Hardware Diagnostic Suite
# ==============================================================================
#  Sequentially verifies each deep learning layer on the physical FPGA silicon:
#    1. Conv1 (1 -> 8 channels, 3x3 kernel, INT8 systolic execution)
#    2. Conv2 (8 -> 16 channels, 2D AGU spatial tiling from Bank B)
#    3. Conv3 (16 -> 16 channels, 2D AGU spatial tiling from Bank A)
#    4. FC1   (256 -> 32 features)
#    5. FC2   (32 -> 10 class logits & ArgMax classification)
# ==============================================================================

import os
import sys
import time
import numpy as np

# Find driver
CUR_DIR = os.path.dirname(os.path.abspath(__file__))
PYNQ_DIR = os.path.abspath(os.path.join(CUR_DIR, ".."))
sys.path.insert(0, PYNQ_DIR)
from protensv_driver import ProTENSVDriver

def run_diagnostics():
    print("=" * 72)
    print("  ProTENS-V V2.0: LAYER-BY-LAYER SILICON DIAGNOSTICS")
    print("=" * 72)

    # 1. Locate Bitstream and Model Assets
    bit_candidates = [
        os.path.join(PYNQ_DIR, "protensv.bit"),
        os.path.join(CUR_DIR, "protensv.bit"),
        "protensv.bit"
    ]
    bit_path = next((p for p in bit_candidates if os.path.exists(p)), "protensv.bit")
    
    hex_candidates = [
        os.path.join(PYNQ_DIR, "output_hex"),
        os.path.join(CUR_DIR, "..", "..", "output_hex"),
        "output_hex"
    ]
    hex_dir = next((p for p in hex_candidates if os.path.exists(p)), "output_hex")

    print(f"[*] Target Overlay Bitstream : {bit_path}")
    print(f"[*] Neural Model Directory   : {hex_dir}")

    driver = ProTENSVDriver(bit_path, clock_mhz=12.5)

    # 2. Upload Weights and Biases (shared across all layers)
    print("\n[INIT] Uploading Model Weights and Biases to 4 Systolic Cores...")
    t0 = time.time()
    driver.load_all_weights(hex_dir)
    driver.load_all_biases(hex_dir)
    print(f"  --> All weights and biases loaded in {(time.time() - t0)*1000:.1f} ms.")

    # 3. Load Digit 0 Input Image
    img_path = os.path.join(hex_dir, "input_digit0.hex")
    if not os.path.exists(img_path):
        # Fallback to local
        img_path = "input_digit0.hex"
    print(f"\n[INIT] Loading Golden Test Image: {img_path} ...")
    driver.load_image_from_hex(img_path)
    print("  --> Input image written to Activation BRAM (Bank A, 196 rows).")

    # Helper function to run a specific layer program and evaluate telemetry
    def test_layer_program(title, hex_filename, expected_vals, channel_desc):
        print("\n" + "-" * 72)
        print(f"  {title}")
        print("-" * 72)
        prog_path = os.path.join(CUR_DIR, hex_filename)
        if not os.path.exists(prog_path):
            prog_path = hex_filename
        
        # Upload instructions
        driver.load_program(prog_path)
        
        # Execute hardware
        res = driver.predict()
        cycles = res["cycles"]
        exec_ms = res["exec_time_ms"]
        logits = res["logits"]
        print(f"  --> Hardware execution finished in {cycles} cycles ({exec_ms:.4f} ms)")

        # Inspect channels
        all_match = True
        print(f"  --> Checking {channel_desc}:")
        for ch_idx, (exp_val, desc) in enumerate(expected_vals):
            act_val = logits[ch_idx]
            match = (act_val == exp_val)
            if not match:
                all_match = False
            status = "[OK]  " if match else "[MISMATCH]"
            print(f"      {status} {desc} -> Hardware: {act_val:4d} | Expected: {exp_val:4d}")

        if all_match:
            print(f"  >>> PASS: {title} is 100% BIT-EXACT ON SILICON! <<<")
            return True
        else:
            print(f"  >>> FAIL: {title} reported mismatches! <<<")
            return False

    # =========================================================================
    # TEST 1: Layer 1 (Conv1)
    # =========================================================================
    # Expected on input_digit0.hex at Tile 35:
    # Channels 0..7: [56, 0, 76, 48, 106, 9, 0, 75]
    conv1_expected = [
        (56,  "Logit 0 (Filter 0)"),
        (0,   "Logit 1 (Filter 1)"),
        (76,  "Logit 2 (Filter 2)"),
        (48,  "Logit 3 (Filter 3)"),
        (106, "Logit 4 (Filter 4)"),
        (9,   "Logit 5 (Filter 5)"),
        (0,   "Logit 6 (Filter 6)"),
        (75,  "Logit 7 (Filter 7)"),
    ]
    t1_pass = test_layer_program(
        "TEST 1: CONV1 (1 -> 8 channels, Tile 35)",
        "prog_layer1_conv1.hex",
        conv1_expected,
        "Conv1 8 Output Channels"
    )

    if not t1_pass:
        print("\n[!] DIAGNOSTIC CONCLUSION: Conv1 failed. Check spatial input loading or Conv1 weights.")
        return

    # =========================================================================
    # TEST 2: Layer 2 (Conv2)
    # =========================================================================
    # Runs Conv1 (196 tiles) -> Bank Toggle -> Conv2 Tile 0
    # Expected at Conv2 Tile 0:
    # Channels 0..7: [7, 0, 19, 2, 9, 9, 0, 0]
    conv2_expected = [
        (7,   "Logit 0 (Filter 0)"),
        (0,   "Logit 1 (Filter 1)"),
        (19,  "Logit 2 (Filter 2)"),
        (2,   "Logit 3 (Filter 3)"),
        (9,   "Logit 4 (Filter 4)"),
        (9,   "Logit 5 (Filter 5)"),
        (0,   "Logit 6 (Filter 6)"),
        (0,   "Logit 7 (Filter 7)"),
    ]
    # Re-write the image since Conv1 Bank toggle / drain may need fresh input
    driver.load_image_from_hex(img_path)
    t2_pass = test_layer_program(
        "TEST 2: CONV2 (8 -> 16 channels, Tile 0 after full Conv1)",
        "prog_layer2_conv2.hex",
        conv2_expected,
        "Conv2 Channels 0..7"
    )

    if not t2_pass:
        print("\n[!] DIAGNOSTIC CONCLUSION: Conv2 failed. Check Bank B reading or Conv2 2D AGU logic.")
        return

    # =========================================================================
    # TEST 3: Layer 3 (Conv3)
    # =========================================================================
    # Runs Conv1 -> Conv2 -> Conv3 Tile 0
    # Expected at Conv3 Tile 0:
    # Channels 0..7: [2, 2, 0, 0, 0, 3, 0, 0]
    conv3_expected = [
        (2,   "Logit 0 (Filter 0)"),
        (2,   "Logit 1 (Filter 1)"),
        (0,   "Logit 2 (Filter 2)"),
        (0,   "Logit 3 (Filter 3)"),
        (0,   "Logit 4 (Filter 4)"),
        (3,   "Logit 5 (Filter 5)"),
        (0,   "Logit 6 (Filter 6)"),
        (0,   "Logit 7 (Filter 7)"),
    ]
    driver.load_image_from_hex(img_path)
    t3_pass = test_layer_program(
        "TEST 3: CONV3 (16 -> 16 channels, Tile 0 after Conv1 & Conv2)",
        "prog_layer3_conv3.hex",
        conv3_expected,
        "Conv3 Channels 0..7"
    )

    if not t3_pass:
        print("\n[!] DIAGNOSTIC CONCLUSION: Conv3 failed. Check Bank A reading or Conv3 AGU.")
        return

    # =========================================================================
    # TEST 4: Layer 4 (FC1)
    # =========================================================================
    # Runs Conv1 -> Conv2 -> Conv3 -> FC1 Tile 0 (outputs 0..3)
    # Expected FC1 outputs 0..3: [0, 41, 0, 52]
    fc1_expected = [
        (0,   "Logit 0 (FC1 Output 0)"),
        (41,  "Logit 1 (FC1 Output 1)"),
        (0,   "Logit 2 (FC1 Output 2)"),
        (52,  "Logit 3 (FC1 Output 3)"),
    ]
    driver.load_image_from_hex(img_path)
    t4_pass = test_layer_program(
        "TEST 4: FC1 (256 -> 32 features, Outputs 0..3)",
        "prog_layer4_fc1.hex",
        fc1_expected,
        "FC1 Outputs 0..3"
    )

    if not t4_pass:
        print("\n[!] DIAGNOSTIC CONCLUSION: FC1 failed. Check FC1 activation walk or weights.")
        return

    # =========================================================================
    # TEST 5: Full 5-Layer End-to-End Inference (FC2)
    # =========================================================================
    print("\n" + "-" * 72)
    print("  TEST 5: FULL 5-LAYER INFERENCE (FC2 + GLOBAL ARGMAX)")
    print("-" * 72)
    full_prog = os.path.join(hex_dir, "program.hex")
    driver.load_image_from_hex(img_path)
    driver.load_program(full_prog)
    res = driver.predict()
    logits = res["logits"]
    pred = res["class"]
    score = res["winning_logit"]

    print(f"  --> Hardware execution finished in {res['cycles']} cycles ({res['exec_time_ms']:.3f} ms)")
    print(f"  --> Hardware Output Logits 0..9:")
    for i in range(10):
        marker = " <--- WINNER" if i == pred else ""
        print(f"      Class {i}: {logits[i]:+4d} {marker}")

    print(f"\n  Final Prediction: Digit {pred} (Winning Score: {score:+d})")
    if pred == 0:
        print("  ======================================================================")
        print("  >>> SUCCESS: 5-LAYER CNN IS 100% OPERATIONAL & CLASSIFYING DIGIT 0! <<<")
        print("  ======================================================================")
    else:
        print(f"  [MISMATCH] Predicted {pred}, Expected 0.")

if __name__ == "__main__":
    run_diagnostics()
