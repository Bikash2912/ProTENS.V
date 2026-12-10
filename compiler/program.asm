; =============================================================================
;  ProTENS-V (V2.0) — 5-Layer CNN Inference Program
; =============================================================================
;  Model : Conv1(1→8) → Conv2(8→16) → Conv3(16→16) → FC1(256→32) → FC2(32→10)
;  Dataset : MNIST 28×28 → 99.27% accuracy (INT8 quantized)
;  Architecture : 4×4 systolic array, 4 cores, weight-stationary, ping-pong banks
;
;  MEMORY MAP (per core, column-major weight packing):
;    Weight DPRAM (1024 rows × 128 bits):
;      Conv1 :  rows   0 -   8   (9 rows,    K_total=9,    2 filters/core)
;      Conv2 :  rows   9 -  80   (72 rows,   K_total=72,   4 filters/core)
;      Conv3 :  rows  81 - 224   (144 rows,  K_total=144,  4 filters/core)
;      FC1   :  rows 225 - 736   (512 rows,  K_total=256,  8 outputs/core → 2 tiles)
;      FC2   :  rows 737 - 768   (32 rows,   K_total=32,   3 outputs/core → 1 tile)
;
;    Bias DPRAM (32 rows × 512 bits = 16 × 32-bit values per row):
;      Row 0 : Conv1 biases     (2 filters/core → 2 biases, replicated)
;      Row 1 : Conv2 biases     (4 filters/core → 4 biases)
;      Row 2 : Conv3 biases     (4 filters/core → 4 biases)
;      Row 3 : FC1 tile0 biases (4 outputs)
;      Row 4 : FC1 tile1 biases (4 outputs)
;      Row 5 : FC2 biases       (3 outputs/core → 3 biases)
;
;    Activation DPRAM (512 rows × 128 bits, ping-pong Bank A / Bank B):
;      Input image loaded by host into Bank A (rows 0-N)
;      Each layer reads from read-bank, drains to write-bank, then toggles
;
;  SYSTOLIC EXECUTION MODEL (from systolic_core_execute.v):
;    1. SYS_CLEAR <bias_row>   → load 512-bit bias row into 16 PE accumulators
;    2. SYS_LOAD_AGU <K>       → load K rows from act[agu_base[0]] and wgt[agu_base[1]]
;                                 into internal act_buf_flat / wgt_buf_flat buffers
;    3. SYS_START              → stream K+ROWS+COLS-2 cycles through the 4×4 array,
;                                 accumulating MAC results into PE accumulators
;    4. Repeat steps 2-3 for all K-chunks to complete the full dot product
;    5. SYS_DRAIN_AGU <flags>  → requantize accumulators (multiply by M0, shift,
;                                 ReLU, clamp to INT8) and write to out[agu_base[2]]
;                                 Toggle bank on last drain of layer (SYSDRAIN_TOGGLE_FLAG)
;
;  QUANT_CONFIG encoding (OP_QUANT_CONFIG = 0x25):
;    shift(5 bits) = {imm[17], rd[3:0]}     — total right-shift amount
;    M0            = imm[15:0]               — unsigned 16-bit multiplier
;    relu          = imm[16]                 — 1=clamp negatives to 0
;
;  AGU CONTEXTS:
;    ctx 0 = activation read pointer (feeds SYS_LOAD act side)
;    ctx 1 = weight read pointer     (feeds SYS_LOAD wgt side)
;    ctx 2 = output write pointer    (feeds SYS_DRAIN destination)
;
;  LOOP semantics (from RTL, ST_LOOP):
;    MOVI rN, count  →  LOOP rN, label
;    rN is decremented each iteration; loop body executes 'count' times.
;    Specifically: if rN != 0, decrement; branch taken if rN > 1 BEFORE decrement.
;    So MOVI r7, N → body executes N times total.
;
;  PING-PONG BANK TOGGLING:
;    bank_sel starts at 0 (read Bank A, write Bank B).
;    SYS_DRAIN with SYSDRAIN_TOGGLE_FLAG (bit 15) set → bank_sel flips in ST_DONE.
;    After toggle: read Bank B (previous outputs), write Bank A.
;
;  NOTE ON HOST MEDIATION:
;    This program assumes the host has pre-loaded im2col activations into
;    Bank A of each core, and that between conv layers requiring cross-core
;    data (Conv2 needs all 8 Conv1 channels), the host gathers/scatters.
;    For a single-core demo or when the host handles inter-layer data movement,
;    each layer block below runs independently within one core.
; =============================================================================

.slot 0

; =============================================================================
; INITIALIZATION
; =============================================================================

    ; Enable all 16 lanes (WARP_SIZE=16) for SIMT operations
    ; RTL: OP_MASK_SET (0x20), active_mask <= imm[15:0]
    MASK_SET    0xFFFF

    ; Set precision mode to INT8 (2'b00)
    ; RTL: OP_SET_PRECISION (0x17), precision_mode <= imm[1:0]
    SET_PRECISION 0

; =============================================================================
; LAYER 1: Conv1  (1 input channel → 8 output channels)
; =============================================================================
;   Per core: 2 output filters (8 filters ÷ 4 cores)
;   Kernel: 3×3×1 = 9 weights per filter → K_total = 9
;   K fits in one SYS_LOAD (K ≤ 4? No, K=9, so we need ceil(9/4)=3 loads of K=4,4,1)
;   Wait — K per SYS_LOAD is max 15 (4-bit field, 0→4). K=9 fits in one load!
;   Weight rows: 0..8 (9 rows)
;   Bias row: 0
;   Spatial tiles: depends on im2col layout — host prepares N tiles in act memory
;   Each spatial tile produces one 4-column output (but only 2 columns used for Conv1)
;
;   Quantization: M0=17545, shift=22, ReLU=yes
;   QUANT_CONFIG shift=22 → rd=22&0xF=6, imm[17]=(22>>4)&1=1
;                M0=17545 → imm[15:0]=17545
;                relu=1   → imm[16]=1
; =============================================================================

    ; Configure requantization for Conv1
    ; shift=22, M0=17545, relu=1
    QUANT_CONFIG 22, 17545, 1

    ; --- AGU setup for Conv1 ---
    ; ctx 0 (activation): base=0 (start of Bank A), stride=9 (skip 9 rows per spatial tile)
    ; ctx 1 (weight):     base=0 (weight row 0), stride=0 (same weights for every tile!)
    ; ctx 2 (output):     base=0 (start of Bank B write), stride=1 (1 row per output)
    ;
    ; But wait — we need to RESET weight AGU to base=0 for each tile.
    ; Actually, weights don't advance — each spatial tile uses the SAME weight rows.
    ; So we set wgt stride=0 and never AGU_ADV ctx 1 between tiles.
    ; But SYS_LOAD_AGU reads from agu_base[1], and we want it to always be 0.
    ; Solution: Don't AGU_ADV ctx 1 at all between tiles, only between K-chunks within a tile.
    ;
    ; For K=9, we do: load K=4 → compute → adv act+wgt → load K=4 → compute → adv → load K=1 → compute
    ; Weight base advances: 0→4→8, then resets for next tile.
    ; Act base advances: tile0_start→tile0_start+4→tile0_start+8 within tile, then jumps to tile1_start.
    ;
    ; Hmm, this is getting complicated. Let me reconsider.
    ; The CIFAR10 reference uses stride=3 for act AGU with overlapping reads.
    ; For our case, within a tile, act and wgt AGUs both advance by 1 row per K-chunk.
    ; Actually no — SYS_LOAD reads K consecutive rows starting from agu_base.
    ; So for K=4: reads rows base, base+1, base+2, base+3.
    ; Then AGU_ADV adds stride to base.
    ; If stride=4 for both act and wgt, after the first load:
    ;   act_base: 0→4, wgt_base: 0→4
    ;   Load K=4 from rows 4..7 for both
    ;   AGU_ADV: act_base: 4→8, wgt_base: 4→8
    ;   Load K=1 from row 8 for both (last chunk)
    ;
    ; For next spatial tile, act_base needs to jump to next tile, wgt_base resets to 0.
    ; We'd need to re-configure the AGU for each tile.
    ;
    ; Simpler approach: Use AGU stride for K-chunk advancement within a tile.
    ; Between tiles, reconfigure act AGU base. Weight AGU base resets each tile.
    ;
    ; Actually, let's follow the CIFAR10 pattern more closely but adapt for our K.
    ; For Conv1 with K=9:
    ;   - 3 K-chunks: K=4, K=4, K=1
    ;   - AGU stride for act & wgt = 4 (advance by K per load)
    ;
    ; Number of spatial output positions:
    ;   Conv1 has stride=2 on 28×28 input → 14×14 = 196 output positions per filter
    ;   Each tile produces 4 columns (but only 2 used for Conv1's 2 filters/core)
    ;   So 196 spatial positions, each needs 1 drain → 196 output rows
    ;
    ; Let me simplify: use the AGU to step through spatial tiles and K-chunks.

    ; For Conv1 spatial tiles:
    ; Number of output rows = 196 (14×14 output feature map positions)
    ; Each position: clear accumulators, load 3 K-chunks (4+4+1), drain

    MOVI r0, 0          ; act AGU base = 0
    MOVI r1, 4          ; act/wgt AGU stride = 4 (K per load, advance 4 rows)
    AGU_CONFIG 0, r0, r1, 196  ; ctx 0 (act): base=0, stride=4, count=196

    MOVI r0, 0
    AGU_CONFIG 1, r0, r1, 196  ; ctx 1 (wgt): base=0, stride=4, count=196

    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 196  ; ctx 2 (out): base=0, stride=1

    MOVI r7, 196         ; spatial tile count (14×14 = 196)

conv1_tile_loop:
    ; --- Clear accumulators with Conv1 biases (bias row 0) ---
    SYS_CLEAR   0

    ; --- Reset weight AGU to base=0 for this tile ---
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 1, r0, r1, 3    ; wgt: base=0, stride=4, count=3 (3 K-chunks)

    ; --- K-chunk 0: K=4 from act[agu0] and wgt[0..3] ---
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0           ; act_base += 4
    AGU_ADV 1           ; wgt_base += 4 → now 4

    ; --- K-chunk 1: K=4 from act[agu0+4] and wgt[4..7] ---
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0           ; act_base += 4
    AGU_ADV 1           ; wgt_base += 4 → now 8

    ; --- K-chunk 2: K=1 from act[agu0+8] and wgt[8] ---
    SYS_LOAD_AGU 0, 1
    SYS_START
    AGU_ADV 0           ; act_base moves to next tile start

    ; --- Drain result to write bank ---
    ; No toggle yet (not last tile), no publish
    SYS_DRAIN_AGU 0
    AGU_ADV 2           ; out_base += 1

    LOOP r7, conv1_tile_loop

    ; Toggle bank after Conv1 is complete
    ; SYS_DRAIN with toggle flag but AGU flag clear → use imm[9:0] as address
    ; We'll write to a dummy address; the toggle is what matters
    ; bit 15 = toggle flag → 0x8000
    ; Actually, we already drained the last tile above. We need the LAST drain to have toggle.
    ; Let's restructure: the last iteration's drain should have toggle flag.
    ; But LOOP doesn't let us special-case the last iteration easily.
    ; Alternative: do an extra SYS_DRAIN with toggle after the loop.
    ; Since accumulators are already drained, a second drain would produce garbage.
    ;
    ; Better: Use a standalone SYS_DRAIN (not AGU) with toggle flag to a safe address.
    ; This writes the (already-drained, re-cleared or stale) accumulator contents to some
    ; row, but we don't care — the toggle is the goal.
    ; SYS_DRAIN 0x8000  → imm = 0x8000, bit 15 = toggle, addr = 0
    ; This will overwrite row 0 of the write bank — bad!
    ; Use address 499 (safe, out of our output range): 0x8000 | 499 = 0x81F3
    SYS_DRAIN   0x81F3

; =============================================================================
; LAYER 2: Conv2  (8 input channels → 16 output channels)
; =============================================================================
;   Per core: 4 output filters (16 ÷ 4)
;   Kernel: 3×3×8 = 72 weights per filter → K_total = 72
;   K-chunks: ceil(72/4) = 18 loads of K=4
;   Weight rows: 9..80 (72 rows)
;   Bias row: 1
;   Output: 7×7 = 49 spatial positions (14×14 input with stride 2)
;   Quantization: M0=24559, shift=23, ReLU=yes
;
;   After bank toggle, Conv1 outputs are in the read bank.
;   Conv2 reads im2col data from the read bank (host must have prepared it).
; =============================================================================

    QUANT_CONFIG 23, 24559, 1

    ; AGU ctx 0 (act): base=0 (read bank start), stride=4
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 49

    ; AGU ctx 2 (out): base=0, stride=1
    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 49

    MOVI r7, 49          ; spatial tile count (7×7)

conv2_tile_loop:
    SYS_CLEAR   1        ; bias row 1

    ; Reset act AGU for this tile's K-walk
    ; (The outer AGU stride handles tile-to-tile advancement)
    ; Actually, we need the act pointer to walk through the im2col patch for THIS tile.
    ; The im2col for conv2 has 72 rows per spatial position.
    ; So act_base should start at tile_idx * 72 and advance by 4 per K-chunk.
    ; But we've set stride=4, so after 18 advances we've moved 72 rows.
    ; For the next tile, we DON'T advance again — the 18th AGU_ADV already moved us.
    ; So the outer loop shouldn't AGU_ADV ctx 0 again.
    ; Wait, that works if the im2col data is laid out sequentially:
    ;   Tile 0: rows 0..71, Tile 1: rows 72..143, etc.
    ; With stride=4, after 18 loads+advances, act_base = 0 + 18*4 = 72 = tile 1 start. 

    ; Reset weight AGU for this tile
    MOVI r0, 9           ; wgt base = row 9 (Conv2 weight start)
    MOVI r1, 4           ; stride = 4
    AGU_CONFIG 1, r0, r1, 18

    ; K-loop: 18 chunks of K=4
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

    ; Toggle bank after Conv2
    SYS_DRAIN   0x81F3

; =============================================================================
; LAYER 3: Conv3  (16 input channels → 16 output channels)
; =============================================================================
;   Per core: 4 output filters (16 ÷ 4)
;   Kernel: 3×3×16 = 144 weights per filter → K_total = 144
;   K-chunks: ceil(144/4) = 36 loads of K=4
;   Weight rows: 81..224 (144 rows)
;   Bias row: 2
;   Output: 4×4 = 16 spatial positions (7×7 input with stride 2 → ceil gives ~4)
;   Quantization: M0=17445, shift=22, ReLU=yes
; =============================================================================

    QUANT_CONFIG 22, 17445, 1

    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 16

    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 16

    MOVI r7, 16          ; 4×4 = 16 spatial positions

conv3_tile_loop:
    SYS_CLEAR   2

    MOVI r0, 81          ; wgt base = row 81 (Conv3 weight start)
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

    ; Toggle bank after Conv3
    SYS_DRAIN   0x81F3

; =============================================================================
; LAYER 4: FC1  (256 inputs → 32 outputs)
; =============================================================================
;   Per core: 8 outputs (32 ÷ 4), computed in 2 output tiles of 4 columns each
;   K_total = 256, K-chunks: 256/4 = 64 loads of K=4
;   Weight rows per tile: 256 rows (one set of 4-column weights)
;     Tile 0: rows 225..480 (256 rows)  — WRONG, total is 512 rows for 8 outputs
;     Actually: 8 outputs, 256 weights each = 2048 total weights
;     Column-major: 4 columns × 256 rows = 1024 per tile? No...
;     256 K-values × 4 columns = 256 rows per tile (each row has 4 bytes for 4 columns)
;     Tile 0: rows 225..480 (256 rows)
;     Tile 1: rows 481..736 (256 rows)
;   Bias row 3 (tile 0), row 4 (tile 1)
;   Quantization: M0=25572, shift=23, ReLU=yes
;
;   For FC layers, each "spatial tile" has 1 position, but the input vector
;   is 256 elements laid out as 256 act rows (each replicated across 4 lanes).
;   FC1 input = Conv3 output flattened = 16 positions × 16 channels = 256 values
; =============================================================================

    QUANT_CONFIG 23, 25572, 1

    ; --- FC1 Tile 0: outputs 0-3 ---
    SYS_CLEAR   3        ; bias row 3

    ; Act AGU: base=0, stride=4, walk through 256 input values
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 64

    ; Wgt AGU: base=225, stride=4
    MOVI r0, 225
    AGU_CONFIG 1, r0, r1, 64

    ; Out AGU: base=0, stride=1 (FC outputs go to write bank)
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

    SYS_DRAIN_AGU 0
    AGU_ADV 2

    ; --- FC1 Tile 1: outputs 4-7 ---
    SYS_CLEAR   4        ; bias row 4

    ; Act AGU: reset to base=0 (same input vector)
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 64

    ; Wgt AGU: base=481 (tile 1 weights)
    MOVI r0, 481
    AGU_CONFIG 1, r0, r1, 64

    MOVI r6, 64
fc1_t1_k_loop:
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, fc1_t1_k_loop

    SYS_DRAIN_AGU 0
    AGU_ADV 2

    ; Toggle bank after FC1
    SYS_DRAIN   0x81F3

; =============================================================================
; LAYER 5: FC2  (32 inputs → 10 outputs)
; =============================================================================
;   Per core: 3 outputs (core 0..2 get 3 each, core 3 gets 1; or 10/4 rounded)
;   Actually with 4 columns per core, each core produces 4 outputs but only
;   some are valid (total 10). Core 0: out 0-3, core 1: out 4-7, core 2: out 8-9
;   (2 valid), core 3: none? Or distributed differently.
;   For simplicity in the program (same instructions run on all cores):
;     All 4 cores compute 4 outputs each (total 16), only 10 are used.
;   K_total = 32, K-chunks: 32/4 = 8 loads of K=4
;   Weight rows: 737..768 (32 rows)
;   Bias row: 5
;   Quantization: M0=29984, shift=23, ReLU=no (final layer, logits)
;
;   FC2 drain with PUBLISH flag for the argmax classification.
;   Also TOGGLE flag since this is the last computational layer.
; =============================================================================

    QUANT_CONFIG 23, 29984, 0

    SYS_CLEAR   5        ; bias row 5

    ; Act AGU: base=0, stride=4 (FC1 outputs in read bank, 8 values per core)
    ; FC2 input is 32 values total → 8 per core, laid out as 8 act rows
    ; But K_total=32, so each core needs all 32 inputs.
    ; If host has replicated all 32 FC1 outputs into each core's act memory: 32 rows
    ; With stride=4, 8 K-chunks of K=4
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 8

    ; Wgt AGU: base=737, stride=4
    MOVI r0, 737
    AGU_CONFIG 1, r0, r1, 8

    ; Out AGU: base=0, stride=1
    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 1

    MOVI r6, 8
fc2_k_loop:
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, fc2_k_loop

    ; Drain with PUBLISH + TOGGLE flags
    ; bit 17 = AGU flag (use agu_base[2] for address)
    ; bit 16 = PUBLISH (latch into final_result_row)
    ; bit 15 = TOGGLE (flip bank_sel)
    ; 0x38000 = bit17 + bit16 + bit15 = 0x20000 + 0x10000 + 0x8000
    SYS_DRAIN_AGU 0x38000

; =============================================================================
; ARGMAX — Find the class with highest logit
; =============================================================================
;   FC2 outputs are in final_result_row (via PUBLISH flag).
;   But for per-core argmax, we use LOAD_OUT to read from the output tile buffer.
;   After the toggle, the FC2 results are in the read bank.
;   Core 0 has outputs 0-3, core 1 has 4-7, core 2 has 8-9, core 3 has padding.
;
;   Each core's FC2 output is at read bank row 0 (where drain wrote it).
;   LOAD_OUT reads from the output tile buffer (write bank side in RTL:
;   actually it reads from out_rdata which is the ~bank_sel side).
;   After toggle, bank_sel flipped, so LOAD_OUT reads from the old write bank
;   (now the read side for output).
;
;   We use LOAD_OUT to get the 16-byte row, then REDUCE_MAX + ARGMAX to find
;   the per-core winner. The global argmax across cores is handled by
;   the top-level global_argmax module using final_result_row.
;
;   For the global argmax, the PUBLISH flag already latched the final row
;   into final_result_row, which the global_argmax module uses.
;   So we can just HALT here — the hardware handles it.
; =============================================================================

    ; Load FC2 output row from the output tile buffer
    ; LOAD_OUT rd, addr → rd gets sign-extended bytes from out_rdata (16 lanes)
    LOAD_OUT    r5, 0

    ; Only first 4 lanes are valid per core
    MASK_SET    0x000F

    ; Find maximum value across active lanes
    REDUCE_MAX  r6, r5       ; r6 = max value in lanes 0-3

    ; Find index of maximum lane
    ARGMAX      r7, r5       ; r7 = lane index of max (0-3)

    ; The global argmax module handles cross-core comparison using final_result_row
    ; Our job is done — HALT
    HALT
