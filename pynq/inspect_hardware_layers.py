#!/usr/bin/env python3
import os, sys, time, json, argparse, numpy as np

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CUR_DIR)
from protensv_driver import ProTENSVDriver

DEFAULT_GOLDEN_DIGIT_0 = {
    "digit": 0, "pred": 0,
    "logits": [42, -78, -22, -44, -23, -7, 5, -29, -27, -10],
    "fc1": [0, 41, 0, 52, 43, 0, 63, 0, 8, 68, 0, 72, 72, 17, 0, 0, 8, 48, 0, 58, 29, 41, 0, 44, 79, 58, 28, 65, 0, 14, 88, 0],
    "conv3": [
        [0, 14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 11, 0, 0, 0, 0, 0, 9, 6, 14, 11, 0, 11, 6, 0],
        [0, 21, 0, 1, 3, 3, 0, 0, 0, 5, 6, 0, 6, 0, 0, 0],
        [3, 0, 0, 0, 0, 12, 7, 0, 0, 15, 0, 4, 0, 7, 0, 0],
        [12, 13, 46, 88, 0, 0, 0, 45, 1, 28, 41, 2, 28, 0, 0, 0],
        [68, 0, 38, 0, 0, 0, 20, 0, 20, 0, 0, 19, 35, 50, 9, 40],
        [32, 0, 0, 18, 0, 0, 30, 27, 0, 0, 14, 0, 3, 67, 0, 13],
        [0, 0, 4, 0, 0, 7, 0, 11, 7, 10, 0, 0, 16, 11, 0, 0],
        [16, 69, 0, 33, 16, 0, 1, 2, 81, 25, 0, 50, 54, 6, 0, 99],
        [0, 0, 27, 27, 26, 0, 0, 68, 44, 0, 21, 76, 0, 0, 58, 17],
        [5, 35, 11, 7, 42, 0, 0, 0, 54, 24, 0, 14, 0, 61, 0, 0],
        [8, 0, 0, 0, 0, 0, 3, 0, 4, 0, 0, 7, 2, 9, 1, 0],
        [0, 17, 0, 0, 67, 0, 15, 0, 0, 0, 51, 0, 0, 0, 0, 27],
        [0, 0, 5, 0, 58, 12, 49, 0, 16, 59, 2, 0, 0, 0, 0, 0],
        [0, 6, 5, 8, 6, 0, 5, 6, 9, 13, 0, 0, 13, 6, 7, 5]
    ],
    "conv2_sample": [
        [2, 5, 22, 0, 8, 0, 0, 4, 0, 0, 10, 0, 0, 4, 10, 1],
        [2, 5, 22, 0, 8, 0, 0, 4, 0, 0, 10, 0, 0, 4, 10, 1],
        [2, 5, 22, 0, 8, 0, 0, 4, 0, 0, 10, 0, 0, 4, 10, 1],
        [2, 5, 22, 0, 8, 0, 0, 4, 0, 0, 10, 0, 0, 4, 10, 1]
    ],
    "conv1_sample": [
        [0, 0, 0, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    ]
}

def read_hw_row(driver, core_id, row_addr):
    driver.accel.write(driver.REG_DBG_CORE, int(core_id))
    driver.accel.write(driver.REG_DBG_ADDR, int(row_addr))
    time.sleep(0.0005)
    w0 = driver.accel.read(0x2000)
    w1 = driver.accel.read(0x2004)
    w2 = driver.accel.read(0x2008)
    w3 = driver.accel.read(0x200C)
    words = np.array([w0, w1, w2, w3], dtype=np.uint32)
    return words.view(np.int8)

def main():
    parser = argparse.ArgumentParser(description="ProTENS-V Top Hardware CNN Layer Inspector")
    parser.add_argument("--digit", type=str, default="0", help="Digit (0-9) to test, or 'all' for full 10-digit sweep (default: 0)")
    parser.add_argument("--bitstream", type=str, default="protensv.bit")
    parser.add_argument("--model-dir", type=str, default="output_hex")
    args = parser.parse_args()

    print("=" * 78)
    print("  ProTENS-V V2.0: TOP HARDWARE CNN LAYER-BY-LAYER INSPECTOR")
    print("=" * 78)

    driver = ProTENSVDriver(args.bitstream, clock_mhz=12.5)

    print("\n[1] Uploading Neural Model from '{}'...".format(args.model_dir))
    driver.load_model(args.model_dir)

    # Load golden references if available
    all_refs = {}
    ref_json_path = os.path.join(args.model_dir, "golden_reference.json")
    if os.path.exists(ref_json_path):
        try:
            with open(ref_json_path) as jf:
                all_refs = json.load(jf)
        except Exception as e:
            print("[Warning] Could not load golden_reference.json: {}".format(e))

    digits_to_test = list(range(10)) if args.digit.lower() == "all" else [int(args.digit)]

    sweep_results = []

    for d in digits_to_test:
        hex_target = os.path.join(args.model_dir, "input_digit{}.hex".format(d))
        if not os.path.exists(hex_target):
            hex_target = "input_digit{}.hex".format(d)
        print("\n" + "=" * 78)
        print(">>> TESTING DIGIT {}: Loading {}...".format(d, hex_target))
        print("=" * 78)
        driver.load_image_from_hex(hex_target)

        golden_ref = all_refs.get(str(d), None)
        if golden_ref is None and d == 0:
            golden_ref = DEFAULT_GOLDEN_DIGIT_0

        t0 = time.time()
        res = driver.predict(timeout_sec=3.0)
        t_ms = (time.time() - t0) * 1000.0
        print("  --> Hardware Execution Done in {} cycles ({:.4f} ms)".format(res['cycles'], res['latency_ms']))

        # Layer 5: FC2 Logits
        hw_logits = res["logits"]
        hw_pred = res["class"]
        gold_pred = golden_ref.get("pred", d) if golden_ref else d
        is_correct = (hw_pred == gold_pred)
        status_str = "MATCH (PASS)" if is_correct else "MISMATCH (FAIL)"
        sweep_results.append((d, hw_pred, gold_pred, res['latency_ms'], is_correct))

        print("\n  [LAYER 5: FC2] CLASS LOGITS TELEMETRY (HW vs GOLD)")
        print("  " + "-" * 50)
        gold_logits = golden_ref.get("logits", None) if golden_ref else None
        for c in range(10):
            gold_s = "{:+4d}".format(gold_logits[c]) if gold_logits else "N/A"
            mark = " <=== [WINNER: {}]".format(status_str) if c == hw_pred else ""
            print("  Class {} : HW = {:+4d} | GOLD = {} {}".format(c, hw_logits[c], gold_s, mark))

        # Layer 4: FC1 Activations
        fc1_r0 = read_hw_row(driver, 0, 0)
        fc1_r1 = read_hw_row(driver, 0, 1)
        hw_fc1 = np.concatenate([fc1_r0, fc1_r1])
        fc1_nz = int(np.count_nonzero(hw_fc1))
        print("\n  [LAYER 4: FC1] ACTIVATIONS: Non-Zeros = {} / 32 | Range = [{:+d}..{:+d}]".format(
            fc1_nz, hw_fc1.min(), hw_fc1.max()))
        print("    HW : {}".format(list(hw_fc1)))
        if golden_ref and "fc1" in golden_ref:
            print("    GD : {}".format(golden_ref["fc1"]))
            fc1_match = np.array_equal(list(hw_fc1), golden_ref["fc1"])
            print("    FC1 Bit-Exact Match: {}".format("YES (100% BIT-EXACT)" if fc1_match else "MISMATCH"))

    # If running sweep over multiple digits, print summary table
    if len(digits_to_test) > 1:
        print("\n" + "=" * 78)
        print("         ProTENS-V HARDWARE SILICON 10-DIGIT SWEEP SUMMARY")
        print("=" * 78)
        print("  Input Digit | HW Predicted | Golden Target | Latency (ms) | Status")
        print("  " + "-" * 60)
        pass_count = 0
        for (d, hw_p, gd_p, lat, ok) in sweep_results:
            st = "PASS [OK]" if ok else "FAIL [XX]"
            if ok: pass_count += 1
            print("       {}      |       {}      |       {}       |   {:.3f} ms   | {}".format(
                d, hw_p, gd_p, lat, st))
        print("  " + "-" * 60)
        acc = (pass_count / len(digits_to_test)) * 100.0
        print("  TOTAL ACCURACY: {} / {} ({:.1f}%)".format(pass_count, len(digits_to_test), acc))
        print("=" * 78)
    for r in range(min(4, 16)):
        print("    Row {:2d} HW: {}".format(r, list(hw_conv3[r])))
        if golden_ref:
            print("    Row {:2d} GD: {}".format(r, golden_ref["conv3"][r]))

    # Layer 2: Conv2 Residuals
    print("\n" + "=" * 78)
    print("  [LAYER 2: CONV2] ON-CHIP BRAM SAMPLE (Bank A, Rows 2..5)")
    print("=" * 78)
    hw_conv2 = np.array([read_hw_row(driver, 0, r) for r in range(2, 6)])
    c2_nz = int(np.count_nonzero(hw_conv2))
    print("  Hardware Conv2: Non-Zeros = {} / 64 | Range = [{:+d}..{:+d}]".format(c2_nz, hw_conv2.min(), hw_conv2.max()))
    for i, r in enumerate(range(2, 6)):
        print("    Row {:2d} HW: {}".format(r, list(hw_conv2[i])))

    # Layer 1: Conv1 Residuals
    print("\n" + "=" * 78)
    print("  [LAYER 1: CONV1] ON-CHIP BRAM SAMPLE (Bank B, Rows 528..531)")
    print("=" * 78)
    hw_conv1 = np.array([read_hw_row(driver, 0, r) for r in range(528, 532)])
    c1_nz = int(np.count_nonzero(hw_conv1))
    print("  Hardware Conv1: Non-Zeros = {} / 64 | Range = [{:+d}..{:+d}]".format(c1_nz, hw_conv1.min(), hw_conv1.max()))
    for i, r in enumerate(range(528, 532)):
        print("    Row {:3d} HW: {}".format(r, list(hw_conv1[i])))

    # Diagnostics
    print("\n" + "=" * 78)
    print("  HARDWARE SILICON DIAGNOSTIC SUMMARY")
    print("=" * 78)
    print("  Layer 1 (Conv1): Non-Zeros = {}/64 -> {}".format(c1_nz, "OK" if c1_nz > 0 else "ZERO / FAILED"))
    print("  Layer 2 (Conv2): Non-Zeros = {}/64 -> {}".format(c2_nz, "OK" if c2_nz > 0 else "ZERO / FAILED"))
    print("  Layer 3 (Conv3): Non-Zeros = {}/256 -> {}".format(c3_nz, "OK" if c3_nz > 0 else "ZERO / FAILED"))
    print("  Layer 4 (FC1)  : Non-Zeros = {}/32 -> {}".format(fc1_nz, "OK" if fc1_nz > 0 else "ZERO / FAILED"))
    print("  Layer 5 (FC2)  : Predicted Class {} (Winning Logit: {:+d})".format(hw_pred, res['winning_logit']))
    print("=" * 78)

if __name__ == "__main__":
    main()
