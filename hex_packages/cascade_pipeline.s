# ==============================================================================
# ProTENS-V V3.0/V3.4M Autonomous Microcode  (protensv_cc 3.2)
# Target: Xilinx Zynq-7000 (XC7Z020) on TUL PYNQ-Z2
# Bank convention: input image preloaded in Bank A; layers ping-pong A <-> B
# ==============================================================================

.v3_mode wide
.num_classes 6

MASK_SET 0xFFFF
SET_PRECISION 0

# ------------------------------------------------------------------------------
# LAYER 0: Conv2D[3x3] 12x12x3 -> 10x10x10  k=3 s=1 p=0  (25 tiles = 100/4, M4)
#          wgt_base=0 (36 rows), bias_base=0
# Bank A -> Bank B
# FUSED on drain path: MaxPool2D 2x2/s2 10x10->5x5
# ------------------------------------------------------------------------------
QUANT_CONFIG 1120, 19, relu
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

l0_tile_loop:
    AGU_CONFIG 1, r2, r3, 9
    SYS_CLEAR 0
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, l0_tile_loop
SYS_DRAIN 2046, toggle

# ------------------------------------------------------------------------------
# LAYER 1: Conv2D[3x3] 5x5x10 -> 3x3x16  k=3 s=1 p=0  (3 tiles = 9/4, M4)
#          wgt_base=36 (144 rows), bias_base=1
# Bank B -> Bank A
# ------------------------------------------------------------------------------
POOL_CONFIG w=10 enable=0 base=0
QUANT_CONFIG 1680, 19, relu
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

l1_tile_loop:
    AGU_CONFIG 1, r2, r3, 36
    SYS_CLEAR 1
    MOVI r6, 36
l1_tile_loop_k:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, l1_tile_loop_k
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, l1_tile_loop
SYS_DRAIN 2046, toggle

# ------------------------------------------------------------------------------
# LAYER 2: Conv2D[3x3] 3x3x16 -> 1x1x32  k=3 s=1 p=0  (1 tiles)
#          wgt_base=180 (288 rows), bias_base=2
# Bank A -> Bank B
# ------------------------------------------------------------------------------
QUANT_CONFIG 2350, 19, relu
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 1
CONV_CONFIG stride=1 pad=0 in=3 out=1 quarters=4 mode=3x3
MOVI r3, 4
MOVI r4, 2
# output pass 1/2: channels 0..15
MOVI r2, 180
AGU_CONFIG 1, r2, r3, 36
AGU_CONFIG 2, r0, r4, 1
    AGU_CONFIG 1, r2, r3, 36
    SYS_CLEAR 2
    MOVI r6, 36
l2_p0_tile_loop_k:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, l2_p0_tile_loop_k
    SYS_DRAIN 0, agu
    AGU_ADV 2

# output pass 2/2: channels 16..31
AGU_CONFIG 0, r0, r1, 1
CONV_CONFIG stride=1 pad=0 in=3 out=1 quarters=4 mode=3x3
MOVI r2, 324
AGU_CONFIG 1, r2, r3, 36
MOVI r5, 1
AGU_CONFIG 2, r5, r4, 1
    AGU_CONFIG 1, r2, r3, 36
    SYS_CLEAR 3
    MOVI r6, 36
l2_p1_tile_loop_k:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, l2_p1_tile_loop_k
    SYS_DRAIN 0, agu
    AGU_ADV 2
SYS_DRAIN 2046, toggle

# ------------------------------------------------------------------------------
# LAYER 3: Conv2D[1x1] 1x1x32 -> 1x1x2  k=1 s=1 p=0  (1 tiles)
#          wgt_base=468 (32 rows), bias_base=4
# Bank B -> PUBLISH (output head, drain offset 0); bank not toggled
# ------------------------------------------------------------------------------
QUANT_CONFIG 3000, 19
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 1
CONV_CONFIG stride=1 pad=0 in=1 out=1 quarters=4 mode=1x1
MOVI r3, 4
MOVI r4, 1
MOVI r2, 468
AGU_CONFIG 1, r2, r3, 8
AGU_CONFIG 2, r0, r4, 1
    AGU_CONFIG 1, r2, r3, 8
    SYS_CLEAR 4
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_DRAIN 0, publish

# ------------------------------------------------------------------------------
# LAYER 4: Conv2D[1x1] 1x1x32 -> 1x1x4  k=1 s=1 p=0  (1 tiles)
#          wgt_base=500 (32 rows), bias_base=5
# Bank B -> PUBLISH (output head, drain offset 0); bank not toggled
# ------------------------------------------------------------------------------
QUANT_CONFIG 3000, 19
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 1
CONV_CONFIG stride=1 pad=0 in=1 out=1 quarters=4 mode=1x1
MOVI r3, 4
MOVI r4, 1
MOVI r2, 500
AGU_CONFIG 1, r2, r3, 8
AGU_CONFIG 2, r0, r4, 1
    AGU_CONFIG 1, r2, r3, 8
    SYS_CLEAR 5
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_DRAIN 0, publish

# ------------------------------------------------------------------------------
# LAYER 5: RGB->Gray 28x28  (1x1 conv, weights [38, 75, 14], shift 7, M0=1;
#          wgt_base=532, bias_row=6, 0 extra FPGA LUTs)
# Bank B -> Bank A
# ------------------------------------------------------------------------------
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

l5_tile_loop:
    AGU_CONFIG 1, r2, r3, 1
    SYS_CLEAR 6
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, l5_tile_loop
SYS_DRAIN 2046, toggle

# ------------------------------------------------------------------------------
# LAYER 6: Conv2D[3x3] 28x28x1 -> 26x26x8  k=3 s=1 p=0  (169 tiles = 676/4, M4)
#          wgt_base=536 (9 rows), bias_base=7
# Bank A -> Bank B
# ------------------------------------------------------------------------------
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

l6_tile_loop:
    AGU_CONFIG 1, r2, r3, 9
    SYS_CLEAR 7
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, l6_tile_loop
SYS_DRAIN 2046, toggle

# ------------------------------------------------------------------------------
# LAYER 7: Conv2D[3x3] 26x26x8 -> 24x24x8  k=3 s=1 p=0  (144 tiles = 576/4, M4)
#          wgt_base=545 (72 rows), bias_base=8
# Bank B -> Bank A
# FUSED on drain path: MaxPool2D 2x2/s2 24x24->12x12
# ------------------------------------------------------------------------------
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

l7_tile_loop:
    AGU_CONFIG 1, r2, r3, 18
    SYS_CLEAR 8
    MOVI r6, 18
l7_tile_loop_k:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, l7_tile_loop_k
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, l7_tile_loop
SYS_DRAIN 2046, toggle

# ------------------------------------------------------------------------------
# LAYER 8: Conv2D[3x3] 12x12x8 -> 10x10x8  k=3 s=1 p=0  (25 tiles = 100/4, M4)
#          wgt_base=617 (72 rows), bias_base=9
# Bank A -> Bank B
# ------------------------------------------------------------------------------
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

l8_tile_loop:
    AGU_CONFIG 1, r2, r3, 18
    SYS_CLEAR 9
    MOVI r6, 18
l8_tile_loop_k:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, l8_tile_loop_k
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, l8_tile_loop
SYS_DRAIN 2046, toggle

# ------------------------------------------------------------------------------
# LAYER 9: Conv2D[3x3] 10x10x8 -> 8x8x8  k=3 s=1 p=0  (16 tiles = 64/4, M4)
#          wgt_base=689 (72 rows), bias_base=10
# Bank B -> Bank A
# FUSED on drain path: MaxPool2D 2x2/s2 8x8->4x4
# FUSED on drain path: GAP N=16 M0=4096
# ------------------------------------------------------------------------------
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

l9_tile_loop:
    AGU_CONFIG 1, r2, r3, 18
    SYS_CLEAR 10
    MOVI r6, 18
l9_tile_loop_k:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, l9_tile_loop_k
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, l9_tile_loop
SYS_DRAIN 2046, toggle

# ------------------------------------------------------------------------------
# LAYER 10: Dense 8 -> 6   Bank A -> Bank B
#          wgt_base=761 (8 rows), bias_base=11
# ------------------------------------------------------------------------------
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
