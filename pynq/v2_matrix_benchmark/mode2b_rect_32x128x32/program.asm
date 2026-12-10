; =============================================================================
; ProTENS-V V2.0 - GEMM Kernel Assembly: mode2b_rect_32x128x32
; Inner Depth K = 128 (32 K-chunks of 4)
; Architecture: 4 cores x 2 columns/core = 8 columns/pass via LOGIT_0..7
; =============================================================================
.slot 0

    MASK_SET      0xFFFF      ; Enable all 16 lanes
    SET_PRECISION 0           ; INT8 precision mode
    QUANT_CONFIG  0, 1, 0     ; shift=0, M0=1, relu=0 (exact signed integer math)

    ; Act AGU: count=64 activates hardware FC1 dense-row mode (current_layer=3'd4)
    ; Reads up to 256 elements (16 rows x 16 bytes) densely from Bank A rows 0..15
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 64

    ; Weight AGU: r2 holds starting Weight BRAM row for the 8-col strip (PC = 6)
    ; Host patches PC=6 imm18 with (strip_idx * 128) in 1 AXI write!
    MOVI r2, 0
    AGU_CONFIG 1, r2, r1, 0

    SYS_CLEAR 0               ; Pre-load zero bias row 0 into PE accumulators

    MOVI r6, 32       ; Loop counter = 128 / 4 = 32
gemm_k_loop:
    SYS_LOAD_AGU 0, 4         ; Load 4 A-elements + 4x4 weights across 4 cores
    SYS_START                 ; Systolic MAC pass
    AGU_ADV 0                 ; Advance A quarter/row pointer
    AGU_ADV 1                 ; Advance Wgt BRAM row += 4
    LOOP r6, gemm_k_loop

    SYS_DRAIN 0x10000         ; Bit 16 = PUBLISH -> LOGIT_0..7 (8 cols), NO toggle
    HALT
