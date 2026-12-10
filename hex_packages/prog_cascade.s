# ==============================================================================
# ProTENS-V V3.0/V3.4M Unified 4-Hex Cascade Microcode
# Dispatch via Bank_A[2047]:
#   0 -> Stage 1 P-Net (12x12x3) -> Bank_A[0]=conv4_1, Bank_A[1]=conv4_2, HALT
#   1 -> Stage 2 RGB2Gray (28x28) + Stage 3 Face-CNN M4 -> publish, HALT
# ==============================================================================
.v3_mode wide
.num_classes 6

MASK_SET 0xFFFF
SET_PRECISION 0
LOAD r0, 2047
MOVI r1, 1
CMP r2, r0, r1
BRANCH stage2_rgb2gray

stage1_pnet:
# LAYER 0: P-Net Conv1 12x12x3 -> 10x10x10 + MaxPool 2x2 -> 5x5x10 (A -> B)
QUANT_CONFIG 1256, 19, relu
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 100
CONV_CONFIG stride=1 pad=0 in=12 out=10 quarters=1 mode=3x3 m4=1
POOL_CONFIG w=10 enable=1 base=0 mode=2x2
MOVI r3, 4
MOVI r4, 4
MOVI r2, 0
AGU_CONFIG 1, r2, r3, 9
AGU_CONFIG 2, r0, r4, 25
MOVI r7, 25
p0_tile_loop:
    AGU_CONFIG 1, r2, r3, 9
    SYS_CLEAR 0
    MOVI r6, 9
p0_k_loop:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, p0_k_loop
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, p0_tile_loop
SYS_DRAIN 2046, toggle

# LAYER 1: P-Net Conv2 5x5x10 -> 3x3x16 (B -> A)
POOL_CONFIG w=10 enable=0 base=0
QUANT_CONFIG 6694, 19, relu
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 9
CONV_CONFIG stride=1 pad=0 in=5 out=3 quarters=4 mode=3x3 m4=1
MOVI r3, 4
MOVI r4, 4
MOVI r2, 36
AGU_CONFIG 1, r2, r3, 36
AGU_CONFIG 2, r0, r4, 3
MOVI r7, 3
p1_tile_loop:
    AGU_CONFIG 1, r2, r3, 36
    SYS_CLEAR 1
    MOVI r6, 36
p1_k_loop:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, p1_k_loop
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, p1_tile_loop
SYS_DRAIN 2046, toggle

# LAYER 2: P-Net Conv3 3x3x16 -> 1x1x32 (A -> B, 2 passes)
QUANT_CONFIG 3458, 19, relu
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 1
CONV_CONFIG stride=1 pad=0 in=3 out=1 quarters=4 mode=3x3
MOVI r3, 4
MOVI r4, 2
MOVI r2, 180
AGU_CONFIG 1, r2, r3, 36
AGU_CONFIG 2, r0, r4, 1
SYS_CLEAR 2
MOVI r6, 36
p2_p0_k:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, p2_p0_k
SYS_DRAIN 0, agu

AGU_CONFIG 0, r0, r1, 1
CONV_CONFIG stride=1 pad=0 in=3 out=1 quarters=4 mode=3x3
MOVI r2, 324
AGU_CONFIG 1, r2, r3, 36
MOVI r5, 1
AGU_CONFIG 2, r5, r4, 1
SYS_CLEAR 3
MOVI r6, 36
p2_p1_k:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, p2_p1_k
SYS_DRAIN 0, agu
SYS_DRAIN 2046, toggle

# LAYER 3: P-Net Head 1 conv4_1 1x1x32 -> 1x1x2 (B -> Bank A[0], no toggle)
QUANT_CONFIG 2946, 19
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 1
CONV_CONFIG stride=1 pad=0 in=1 out=1 quarters=4 mode=1x1
MOVI r3, 4
MOVI r4, 1
MOVI r2, 468
AGU_CONFIG 1, r2, r3, 8
AGU_CONFIG 2, r0, r4, 1
SYS_CLEAR 4
MOVI r6, 8
p3_k:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, p3_k
SYS_DRAIN 0, agu

# LAYER 4: P-Net Head 2 conv4_2 1x1x32 -> 1x1x4 (B -> Bank A[1], publish, no toggle)
QUANT_CONFIG 4712, 19
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 1
CONV_CONFIG stride=1 pad=0 in=1 out=1 quarters=4 mode=1x1
MOVI r3, 4
MOVI r4, 1
MOVI r2, 500
AGU_CONFIG 1, r2, r3, 8
AGU_CONFIG 2, r1, r4, 1
SYS_CLEAR 5
MOVI r6, 8
p4_k:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, p4_k
SYS_DRAIN 0, agu, publish
HALT

stage2_rgb2gray:
# LAYER 5: RGB->Gray 28x28x3 -> 28x28x1 (A -> B, weights=[38,75,14], shift=7, M0=1)
QUANT_CONFIG 1, 7
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 784
CONV_CONFIG stride=1 pad=0 in=28 out=28 quarters=1 mode=1x1
MOVI r3, 4
MOVI r4, 1
MOVI r2, 532
AGU_CONFIG 1, r2, r3, 1
AGU_CONFIG 2, r0, r4, 784
MOVI r7, 784
g0_tile_loop:
    AGU_CONFIG 1, r2, r3, 1
    SYS_CLEAR 6
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, g0_tile_loop
SYS_DRAIN 2046, toggle

# LAYER 6: Face-CNN Conv1 28x28x1 -> 26x26x8 (wgt=536, bias=7)
QUANT_CONFIG 1049, 19, relu
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 676
CONV_CONFIG stride=1 pad=0 in=28 out=26 quarters=1 mode=3x3 m4=1
MOVI r3, 1
MOVI r4, 4
MOVI r2, 536
AGU_CONFIG 1, r2, r3, 9
AGU_CONFIG 2, r0, r4, 169
MOVI r7, 169
f0_tile_loop:
    AGU_CONFIG 1, r2, r3, 9
    SYS_CLEAR 7
    MOVI r6, 9
f0_k_loop:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, f0_k_loop
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, f0_tile_loop
SYS_DRAIN 2046, toggle

# LAYER 7: Face-CNN Conv2 26x26x8 -> 24x24x8 + MaxPool 2x2 (wgt=545, bias=8)
QUANT_CONFIG 627, 19, relu
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 576
CONV_CONFIG stride=1 pad=0 in=26 out=24 quarters=2 mode=3x3 m4=1
POOL_CONFIG w=24 enable=1 base=0 mode=2x2
MOVI r3, 4
MOVI r4, 4
MOVI r2, 545
AGU_CONFIG 1, r2, r3, 18
AGU_CONFIG 2, r0, r4, 144
MOVI r7, 144
f1_tile_loop:
    AGU_CONFIG 1, r2, r3, 18
    SYS_CLEAR 8
    MOVI r6, 18
f1_k_loop:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, f1_k_loop
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, f1_tile_loop
SYS_DRAIN 2046, toggle

# LAYER 8: Face-CNN Conv3 12x12x8 -> 10x10x8 (wgt=617, bias=9)
POOL_CONFIG w=24 enable=0 base=0
QUANT_CONFIG 1884, 19, relu
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 100
CONV_CONFIG stride=1 pad=0 in=12 out=10 quarters=2 mode=3x3 m4=1
MOVI r3, 4
MOVI r4, 4
MOVI r2, 617
AGU_CONFIG 1, r2, r3, 18
AGU_CONFIG 2, r0, r4, 25
MOVI r7, 25
f2_tile_loop:
    AGU_CONFIG 1, r2, r3, 18
    SYS_CLEAR 9
    MOVI r6, 18
f2_k_loop:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, f2_k_loop
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, f2_tile_loop
SYS_DRAIN 2046, toggle

# LAYER 9: Face-CNN Conv4 + MaxPool 2x2 + GAP (wgt=689, bias=10)
QUANT_CONFIG 2983, 19, relu
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 64
CONV_CONFIG stride=1 pad=0 in=10 out=8 quarters=2 mode=3x3 m4=1
POOL_CONFIG w=8 enable=1 base=0 mode=2x2
GAP_SCALE m0=4096
GAP_CONFIG n=16 base=0 enable=1
MOVI r3, 4
MOVI r4, 4
MOVI r2, 689
AGU_CONFIG 1, r2, r3, 18
AGU_CONFIG 2, r0, r4, 16
MOVI r7, 16
f3_tile_loop:
    AGU_CONFIG 1, r2, r3, 18
    SYS_CLEAR 10
    MOVI r6, 18
f3_k_loop:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, f3_k_loop
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, f3_tile_loop
SYS_DRAIN 2046, toggle

# LAYER 10: Face-CNN Dense 8 -> 6 (wgt=761, bias=11)
POOL_CONFIG w=8 enable=0 base=0
GAP_CONFIG n=16 base=0 enable=0
QUANT_CONFIG 5364, 19
MOVI r0, 0
MOVI r1, 1
MOVI r3, 4
AGU_CONFIG 0, r0, r1, 8
CONV_CONFIG stride=1 pad=0 in=1 out=1 quarters=2 mode=1x1
MOVI r2, 761
AGU_CONFIG 1, r2, r3, 2
MOVI r5, 0
AGU_CONFIG 2, r5, r1, 1
SYS_CLEAR 11
SYS_LOAD 0, agu
SYS_START
AGU_ADV 0
AGU_ADV 1
SYS_LOAD 0, agu
SYS_START
AGU_ADV 0
AGU_ADV 1
SYS_DRAIN 0, publish
HALT
