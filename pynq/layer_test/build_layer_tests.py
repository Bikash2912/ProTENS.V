import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COMPILER_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "compiler"))
sys.path.insert(0, COMPILER_DIR)
import asm

# -----------------------------------------------------------------------------
# 1. Conv1 Test Assembly (Runs 36 tiles -> publishes Tile 35)
# -----------------------------------------------------------------------------
ASM_CONV1 = """
.slot 0
    MASK_SET    0xFFFF
    SET_PRECISION 0
    QUANT_CONFIG 22, 17545, 1

    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 196
    MOVI r0, 0
    AGU_CONFIG 1, r0, r1, 196
    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 196

    MOVI r7, 36

conv1_tile_loop:
    SYS_CLEAR   0
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 1, r0, r1, 3
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD_AGU 0, 1
    SYS_START
    AGU_ADV 0
    SYS_DRAIN_AGU 0x10000
    AGU_ADV 2
    LOOP r7, conv1_tile_loop

    HALT
"""

# -----------------------------------------------------------------------------
# 2. Conv2 Test Assembly (Full Conv1 -> Toggle -> Conv2 Tile 0)
# -----------------------------------------------------------------------------
ASM_CONV2 = """
.slot 0
    MASK_SET    0xFFFF
    SET_PRECISION 0
    QUANT_CONFIG 22, 17545, 1

    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 196
    MOVI r0, 0
    AGU_CONFIG 1, r0, r1, 196
    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 196

    MOVI r7, 196

conv1_tile_loop:
    SYS_CLEAR   0
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 1, r0, r1, 3
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD_AGU 0, 1
    SYS_START
    AGU_ADV 0
    SYS_DRAIN_AGU 0
    AGU_ADV 2
    LOOP r7, conv1_tile_loop

    SYS_DRAIN   0x81F3

    ; Conv2 Tile 0
    QUANT_CONFIG 23, 24559, 1
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 49
    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 49

    SYS_CLEAR   1
    MOVI r0, 9
    MOVI r1, 4
    AGU_CONFIG 1, r0, r1, 18

    MOVI r6, 18
conv2_k_loop:
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, conv2_k_loop

    SYS_DRAIN_AGU 0x10000
    AGU_ADV 2

    HALT
"""

# -----------------------------------------------------------------------------
# 3. Conv3 Test Assembly (Full Conv1 -> Toggle -> Full Conv2 -> Toggle -> Conv3 Tile 0)
# -----------------------------------------------------------------------------
ASM_CONV3 = """
.slot 0
    MASK_SET    0xFFFF
    SET_PRECISION 0
    QUANT_CONFIG 22, 17545, 1

    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 196
    MOVI r0, 0
    AGU_CONFIG 1, r0, r1, 196
    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 196
    MOVI r7, 196

conv1_tile_loop:
    SYS_CLEAR   0
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 1, r0, r1, 3
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD_AGU 0, 1
    SYS_START
    AGU_ADV 0
    SYS_DRAIN_AGU 0
    AGU_ADV 2
    LOOP r7, conv1_tile_loop

    SYS_DRAIN   0x81F3

    ; Conv2 Full (49 tiles)
    QUANT_CONFIG 23, 24559, 1
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 49
    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 49
    MOVI r7, 49

conv2_tile_loop:
    SYS_CLEAR   1
    MOVI r0, 9
    MOVI r1, 4
    AGU_CONFIG 1, r0, r1, 18
    MOVI r6, 18
conv2_k_loop:
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, conv2_k_loop
    SYS_DRAIN_AGU 0
    AGU_ADV 2
    LOOP r7, conv2_tile_loop

    SYS_DRAIN   0x81F3

    ; Conv3 Tile 0
    QUANT_CONFIG 22, 17445, 1
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 16
    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 16

    SYS_CLEAR   2
    MOVI r0, 81
    MOVI r1, 4
    AGU_CONFIG 1, r0, r1, 36
    MOVI r6, 36
conv3_k_loop:
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, conv3_k_loop

    SYS_DRAIN_AGU 0x10000
    AGU_ADV 2

    HALT
"""

# -----------------------------------------------------------------------------
# 4. FC1 Test Assembly (Conv1 -> Conv2 -> Conv3 -> FC1 Tile 0)
# -----------------------------------------------------------------------------
ASM_FC1 = """
.slot 0
    MASK_SET    0xFFFF
    SET_PRECISION 0
    QUANT_CONFIG 22, 17545, 1

    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 196
    MOVI r0, 0
    AGU_CONFIG 1, r0, r1, 196
    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 196
    MOVI r7, 196

conv1_tile_loop:
    SYS_CLEAR   0
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 1, r0, r1, 3
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD_AGU 0, 1
    SYS_START
    AGU_ADV 0
    SYS_DRAIN_AGU 0
    AGU_ADV 2
    LOOP r7, conv1_tile_loop

    SYS_DRAIN   0x81F3

    ; Conv2 Full (49 tiles)
    QUANT_CONFIG 23, 24559, 1
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 49
    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 49
    MOVI r7, 49

conv2_tile_loop:
    SYS_CLEAR   1
    MOVI r0, 9
    MOVI r1, 4
    AGU_CONFIG 1, r0, r1, 18
    MOVI r6, 18
conv2_k_loop:
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, conv2_k_loop
    SYS_DRAIN_AGU 0
    AGU_ADV 2
    LOOP r7, conv2_tile_loop

    SYS_DRAIN   0x81F3

    ; Conv3 Full (16 tiles)
    QUANT_CONFIG 22, 17445, 1
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 16
    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 16
    MOVI r7, 16

conv3_tile_loop:
    SYS_CLEAR   2
    MOVI r0, 81
    MOVI r1, 4
    AGU_CONFIG 1, r0, r1, 36
    MOVI r6, 36
conv3_k_loop:
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, conv3_k_loop
    SYS_DRAIN_AGU 0
    AGU_ADV 2
    LOOP r7, conv3_tile_loop

    SYS_DRAIN   0x81F3

    ; FC1 Tile 0 (outputs 0..3)
    QUANT_CONFIG 23, 25572, 1
    SYS_CLEAR   3
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 64
    MOVI r0, 225
    AGU_CONFIG 1, r0, r1, 64
    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 1

    MOVI r6, 64
fc1_t0_k_loop:
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, fc1_t0_k_loop

    SYS_DRAIN_AGU 0x10000
    AGU_ADV 2

    HALT
"""

def compile_and_save(asm_text, asm_path, hex_path):
    with open(asm_path, "w") as f:
        f.write(asm_text.strip() + "\n")
    image = asm.assemble(asm_text)
    # Output 2048 words (standard instruction memory depth)
    with open(hex_path, "w") as f:
        for addr in range(2048):
            f.write(f"{image[addr]:08X}\n")
    print(f"  [OK] Assembled {os.path.basename(asm_path)} -> {os.path.basename(hex_path)} ({len(image)} words)")

def main():
    print("=" * 65)
    print(" Generating Modular Layer-by-Layer ProTENS-V Diagnostics")
    print("=" * 65)
    
    tests = [
        ("prog_layer1_conv1", ASM_CONV1),
        ("prog_layer2_conv2", ASM_CONV2),
        ("prog_layer3_conv3", ASM_CONV3),
        ("prog_layer4_fc1",   ASM_FC1),
    ]

    for name, asm_str in tests:
        asm_p = os.path.join(BASE_DIR, f"{name}.asm")
        hex_p = os.path.join(BASE_DIR, f"{name}.hex")
        compile_and_save(asm_str, asm_p, hex_p)

    print("=" * 65)
    print(" All layer programs compiled successfully!")
    print("=" * 65)

if __name__ == "__main__":
    main()
