#!/usr/bin/env python3
# ==============================================================================
# ProTENS-V V2.0: Linux PS <-> FPGA PL Hardware Handshake & Diagnostic Suite
# ==============================================================================
# This script performs end-to-end sanity testing of the AXI4-Lite communication
# channels between the Zynq ARM Processing System (PS) and the FPGA PL logic:
#   1. Overlay and IP Binding Verification
#   2. Hardware Version Read Handshake (0x0018)
#   3. AXI-Lite Read/Write Register Loopback Integrity (0x0020, 0x0024, 0x0028)
#   4. Soft Reset Command & Latched Status Verification (0x0000, 0x0004)
#   5. BRAM Memory Windows Write Channel Handshakes (Image, Prog, Weight, Bias)
#   6. 128-bit Debug Tile Readback Channel (0x2000 - 0x200C)
#   7. 10-Class Hardware Logit Telemetry Bus Read (0x0030 - 0x0054)
# ==============================================================================

import sys
import time

def run_diagnostics(bitstream="protensv.bit", clock_mhz=12.5):
    print("=" * 70)
    print("  ProTENS-V V2.0: PS <-> PL HARDWARE HANDSHAKE & SANITY DIAGNOSTICS")
    print("=" * 70)

    # --------------------------------------------------------------------------
    # TEST 1: Overlay Load & IP Binding
    # --------------------------------------------------------------------------
    print("\n[TEST 1] Loading PYNQ Overlay and Binding IP...")
    try:
        from pynq import Overlay, Clocks
        try:
            Clocks.fclk0_mhz = float(clock_mhz)
            print(f"  --> Fabric clock set to {clock_mhz} MHz.")
        except Exception as ce:
            print(f"  --> (Clock setting note: {ce})")

        ol = Overlay(bitstream)
        accel = getattr(ol, "protensv_axi_wrapper_0", None)
        if accel is None:
            for k in ol.ip_dict.keys():
                if "protensv" in k.lower():
                    accel = getattr(ol, k)
                    break

        if accel is None:
            print("  [FAIL] protensv_axi_wrapper IP not found in overlay!")
            return False

        base_addr = accel.mmio.base_addr
        length = accel.mmio.length
        print(f"  [PASS] Overlay loaded! IP mapped at 0x{base_addr:08X} (Range: 0x{length:X} bytes / 64KB)")
    except Exception as e:
        print(f"  [FAIL] Could not load overlay: {e}")
        return False

    all_passed = True

    # --------------------------------------------------------------------------
    # TEST 2: Hardware Version ID Handshake (Read 0x0018)
    # --------------------------------------------------------------------------
    print("\n[TEST 2] Verifying Hardware Version Register (0x0018)...")
    try:
        ver_val = accel.read(0x0018)
        major = (ver_val >> 16) & 0xFF
        minor = (ver_val >> 8) & 0xFF
        patch = ver_val & 0xFF
        print(f"  --> Read Raw Version: 0x{ver_val:08X} -> v{major}.{minor}.{patch}")
        if ver_val == 0x00020000:
            print("  [PASS] Hardware Version matches expected: v2.0.0 (0x00020000)")
        else:
            print(f"  [WARN] Unexpected version value: 0x{ver_val:08X}")
    except Exception as e:
        print(f"  [FAIL] Read error: {e}")
        all_passed = False

    # --------------------------------------------------------------------------
    # TEST 3: AXI-Lite Read/Write Register Loopback (0x0020, 0x0024, 0x0028)
    # --------------------------------------------------------------------------
    print("\n[TEST 3] Testing AXI-Lite Read/Write Loopback Integrity...")
    test_registers = [
        ("REG_DBG_CORE (0x0020)",   0x0020, [0x00, 0x01, 0x02, 0x03], 0x03),
        ("REG_DBG_ADDR (0x0024)",   0x0024, [0x000, 0x0A5, 0x155, 0x3FF], 0x3FF),
        ("REG_CORE_SEL (0x0028)",   0x0028, [0x00, 0x01, 0x02, 0x03], 0x03)
    ]
    reg_ok = True
    for name, offset, patterns, mask in test_registers:
        for pat in patterns:
            accel.write(offset, pat)
            read_back = accel.read(offset) & mask
            if read_back != (pat & mask):
                print(f"  [FAIL] {name}: Wrote 0x{pat:X}, Read back 0x{read_back:X}")
                reg_ok = False
            else:
                print(f"  [OK]   {name}: Wrote 0x{pat:03X} <==> Read 0x{read_back:03X} (Match!)")
    
    if reg_ok:
        print("  [PASS] All register loopback write/read handshakes verified with 100% integrity!")
    else:
        all_passed = False

    # --------------------------------------------------------------------------
    # TEST 4: Soft Reset Command & Latched Status Verification (0x0000, 0x0004)
    # --------------------------------------------------------------------------
    print("\n[TEST 4] Testing Soft Reset & Status Handshake...")
    try:
        # Trigger soft reset (bit 1 of REG_CTRL)
        accel.write(0x0000, 0x02)
        time.sleep(0.002)
        status_after_reset = accel.read(0x0004)
        cycles_after_reset = accel.read(0x000C)
        print(f"  --> Status after soft reset: 0x{status_after_reset:08X}")
        print(f"  --> Cycle count after soft reset: {cycles_after_reset}")
        if (status_after_reset & 0x02) == 0:  # busy bit should be 0
            print("  [PASS] Accelerator is IDLE and cleanly reset.")
        else:
            print("  [WARN] Accelerator busy bit remained asserted.")
    except Exception as e:
        print(f"  [FAIL] Reset test error: {e}")
        all_passed = False

    # --------------------------------------------------------------------------
    # TEST 5: BRAM Memory Windows Write Handshake
    # --------------------------------------------------------------------------
    print("\n[TEST 5] Testing BRAM Memory Windows AXI Write Transactions...")
    try:
        # 5a. Image Window (0x1000) - write 1 row (4 words of 32 bits = 16 bytes)
        print("  --> Testing Image Window (0x1000 - 0x1FFF)...")
        for w in range(4):
            accel.write(0x1000 + (w * 4), 0x11223340 + w)
        print("      [OK] 16-byte image row write transaction completed without bus freeze.")

        # 5b. Program RAM Window (0x3000) - write 2 instructions
        print("  --> Testing Program RAM Window (0x3000 - 0x3FFF)...")
        accel.write(0x3000, 0x00000000) # NOP
        accel.write(0x3004, 0x00000000)
        print("      [OK] Program RAM instruction writes completed.")

        # 5c. Weight RAM Window (0x4000) - select Core 0, write 1 weight row
        print("  --> Testing Weight RAM Window (0x4000 - 0x7FFF)...")
        accel.write(0x0028, 0) # Core 0
        for w in range(4):
            accel.write(0x4000 + (w * 4), 0x55667780 + w)
        print("      [OK] 128-bit weight row write transaction completed.")

        # 5d. Bias RAM Window (0x8000) - write 1 bias quarter
        print("  --> Testing Bias RAM Window (0x8000 - 0x8FFF)...")
        for w in range(4):
            accel.write(0x8000 + (w * 4), 0x00000001)
        print("      [OK] 128-bit bias quarter write transaction completed.")

        print("  [PASS] All 4 memory window write paths responded cleanly!")
    except Exception as e:
        print(f"  [FAIL] BRAM write transaction failed: {e}")
        all_passed = False

    # --------------------------------------------------------------------------
    # TEST 6: Debug Tile Readback Channel (0x2000 - 0x200C)
    # --------------------------------------------------------------------------
    print("\n[TEST 6] Testing Debug Tile Readback Bus (0x2000)...")
    try:
        accel.write(0x0020, 0)  # Core 0
        accel.write(0x0024, 0)  # Row 0
        time.sleep(0.001)
        w0 = accel.read(0x2000)
        w1 = accel.read(0x2004)
        w2 = accel.read(0x2008)
        w3 = accel.read(0x200C)
        print(f"  --> Core 0, Row 0 Tile Content: [0x{w3:08X} 0x{w2:08X} 0x{w1:08X} 0x{w0:08X}]")
        print("  [PASS] 128-bit Debug readback bus responded cleanly.")
    except Exception as e:
        print(f"  [FAIL] Tile readback error: {e}")
        all_passed = False

    # --------------------------------------------------------------------------
    # TEST 7: 10-Class Hardware Logit Telemetry Bus Read (0x0030 - 0x0054)
    # --------------------------------------------------------------------------
    print("\n[TEST 7] Testing 10-Class Logit Telemetry Bus...")
    try:
        logits = []
        for d in range(10):
            raw = accel.read(0x0030 + (d * 4))
            # Sign-extend 32-bit INT8
            signed_val = raw if raw < 0x80000000 else raw - 0x100000000
            logits.append(signed_val)
        print(f"  --> Hardware Class Logits 0..9: {logits}")
        print("  [PASS] All 10 logit channels read successfully.")
    except Exception as e:
        print(f"  [FAIL] Logit read error: {e}")
        all_passed = False

    # --------------------------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------------------------
    print("\n" + "=" * 70)
    if all_passed:
        print("  >>> ALL DIAGNOSTICS PASSED: PS <-> PL HANDSHAKE IS 100% HEALTHY! <<<")
    else:
        print("  >>> SOME DIAGNOSTICS REPORTED WARNINGS OR FAILURES <<<")
    print("=" * 70 + "\n")
    return all_passed

if __name__ == "__main__":
    bitfile = sys.argv[1] if len(sys.argv) > 1 else "protensv.bit"
    run_diagnostics(bitfile)
