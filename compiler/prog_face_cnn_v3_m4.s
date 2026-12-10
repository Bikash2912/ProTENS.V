# ==============================================================================
# ProTENS-V V3.0 Autonomous Face-CNN Microcode (All 8 Layers on PL)
# Executes Layer 0 to Layer 7 on-chip with zero host CPU round-trips.
# M4 build: every conv tile computes 4 consecutive output pixels (one per PE row).
# Features:
#   - Wide Ping-Pong Activation RAM (2048 rows/bank)
#   - Full 2D AGU Address Stepping (AGU_ADV 0/1/2)
#   - On-Chip Streaming MaxPool (Layer 2 & Layer 5) via POOL_CONFIG
#   - On-Chip Streaming GAP (Layer 6) via GAP_SCALE and GAP_CONFIG
#   - Masked Global ArgMax (Layer 7) with num_classes=6
# ==============================================================================

.v3_mode wide
.num_classes 6

# Global Setup
MASK_SET 0xFFFF
SET_PRECISION 0

# ------------------------------------------------------------------------------
# LAYER 0: Conv2D 28x28x1 -> 26x26x8 (676 tiles, Bank 0 -> Bank 1)
# ------------------------------------------------------------------------------
QUANT_CONFIG 1049, 19, relu
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 676
# FIX: CONV_CONFIG after AGU_CONFIG 0 -> stays in generic AGU mode (current_layer 6)
CONV_CONFIG stride=1 pad=0 in=28 out=26 quarters=1 mode=3x3 m4=1
AGU_CONFIG 1, r0, r1, 9
# M4: output AGU steps 4 rows per tile; 169 tiles of 4 pixels
MOVI r4, 4
AGU_CONFIG 2, r0, r4, 169
MOVI r7, 169

l0_tile_loop:
    # FIX: rewind weight AGU to this layer's kernel base for every tile
    AGU_CONFIG 1, r0, r1, 9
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

# FIX: toggle drain re-writes the last tile's accumulators; send it to scratch row 2046
#      (row 0 = first output pixel; row 2047 = zero-padding row must stay 0)
SYS_DRAIN 2046, toggle

# ------------------------------------------------------------------------------
# LAYER 1: Conv2D 26x26x8 -> 24x24x8 + STREAMING MAXPOOL (L2: 12x12x8 into Bank 0)
# ------------------------------------------------------------------------------
POOL_CONFIG w=24 enable=1 base=0
QUANT_CONFIG 627, 19, relu
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 576
# FIX: CONV_CONFIG after AGU_CONFIG 0 -> stays in generic AGU mode (current_layer 6)
CONV_CONFIG stride=1 pad=0 in=26 out=24 quarters=2 mode=3x3 m4=1
MOVI r2, 9
MOVI r3, 4
AGU_CONFIG 1, r2, r3, 18
# M4: output AGU steps 4 rows per tile; 144 tiles of 4 pixels
MOVI r4, 4
AGU_CONFIG 2, r0, r4, 144
MOVI r7, 144

l1_tile_loop:
    # FIX: rewind weight AGU to this layer's kernel base for every tile
    AGU_CONFIG 1, r2, r3, 18
    SYS_CLEAR 1
    MOVI r6, 18
l1_k_loop:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, l1_k_loop
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, l1_tile_loop

# FIX: toggle drain re-writes the last tile's accumulators; send it to scratch row 2046
#      (row 0 = first output pixel; row 2047 = zero-padding row must stay 0)
SYS_DRAIN 2046, toggle

# ------------------------------------------------------------------------------
# LAYER 3: Conv2D 12x12x8 -> 10x10x8 (100 tiles, Bank 0 -> Bank 1)
# ------------------------------------------------------------------------------
POOL_CONFIG w=24 enable=0 base=0
QUANT_CONFIG 1884, 19, relu
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 100
# FIX: CONV_CONFIG after AGU_CONFIG 0 -> stays in generic AGU mode (current_layer 6)
CONV_CONFIG stride=1 pad=0 in=12 out=10 quarters=2 mode=3x3 m4=1
MOVI r2, 81
MOVI r3, 4
AGU_CONFIG 1, r2, r3, 18
# M4: output AGU steps 4 rows per tile; 25 tiles of 4 pixels
MOVI r4, 4
AGU_CONFIG 2, r0, r4, 25
MOVI r7, 25

l3_tile_loop:
    # FIX: rewind weight AGU to this layer's kernel base for every tile
    AGU_CONFIG 1, r2, r3, 18
    SYS_CLEAR 2
    MOVI r6, 18
l3_k_loop:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, l3_k_loop
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, l3_tile_loop

# FIX: toggle drain re-writes the last tile's accumulators; send it to scratch row 2046
#      (row 0 = first output pixel; row 2047 = zero-padding row must stay 0)
SYS_DRAIN 2046, toggle

# ------------------------------------------------------------------------------
# LAYER 4: Conv2D 10x10x8 -> 8x8x8 + STREAMING MAXPOOL (L5: 4x4x8 into Bank 0)
# ------------------------------------------------------------------------------
POOL_CONFIG w=8 enable=1 base=0
# FIX: fuse GAP: the 16 pooled pixels feed hardware_gap, 1 row lands at base 0 (Bank 0)
GAP_SCALE n=16
GAP_CONFIG n=16 base=0 enable=1
QUANT_CONFIG 2983, 19, relu
MOVI r0, 0
MOVI r1, 1
AGU_CONFIG 0, r0, r1, 64
# FIX: CONV_CONFIG after AGU_CONFIG 0 -> stays in generic AGU mode (current_layer 6)
CONV_CONFIG stride=1 pad=0 in=10 out=8 quarters=2 mode=3x3 m4=1
MOVI r2, 153
MOVI r3, 4
AGU_CONFIG 1, r2, r3, 18
# M4: output AGU steps 4 rows per tile; 16 tiles of 4 pixels
MOVI r4, 4
AGU_CONFIG 2, r0, r4, 16
MOVI r7, 16

l4_tile_loop:
    # FIX: rewind weight AGU to this layer's kernel base for every tile
    AGU_CONFIG 1, r2, r3, 18
    SYS_CLEAR 3
    MOVI r6, 18
l4_k_loop:
    SYS_LOAD 0, agu
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, l4_k_loop
    SYS_DRAIN 0, agu
    AGU_ADV 2
    LOOP r7, l4_tile_loop

# FIX: toggle drain re-writes the last tile's accumulators; send it to scratch row 2046
#      (row 0 = first output pixel; row 2047 = zero-padding row must stay 0)
SYS_DRAIN 2046, toggle

# ------------------------------------------------------------------------------
# LAYER 6: GLOBAL AVERAGE POOLING - now fused into Layer 4's write path
# (MaxPool output streams straight into hardware_gap). Nothing to execute here.
# ------------------------------------------------------------------------------

# ------------------------------------------------------------------------------
# LAYER 7: DENSE CLASSIFIER (8 -> 6) + GLOBAL ARGMAX
# ------------------------------------------------------------------------------
# FIX: turn the write-path units off before the classifier's publish drain
POOL_CONFIG w=8 enable=0 base=0
GAP_CONFIG n=16 base=0 enable=0
QUANT_CONFIG 5364, 19
SYS_CLEAR 4
MOVI r0, 0
MOVI r1, 4
AGU_CONFIG 0, r0, r1, 64
MOVI r5, 225
AGU_CONFIG 1, r5, r1, 8
MOVI r0, 0
MOVI r3, 1
AGU_CONFIG 2, r0, r3, 1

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
