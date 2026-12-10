// accelerator_pkg.vh
// Programmable SIMT-Systolic Accelerator — shared parameters / ISA encoding
`ifndef ACCELERATOR_PKG_VH
`define ACCELERATOR_PKG_VH

// Top-level fabric geometry
`define NUM_CORES          4
`define ARRAY_ROWS         4
`define ARRAY_COLS         4
`define PES_PER_CORE       16          // ARRAY_ROWS * ARRAY_COLS
`define TOTAL_PES          64          // NUM_CORES * PES_PER_CORE

`define WARPS_PER_CORE     1
`define WARP_ID_W          1           // log2(WARPS_PER_CORE)
`define WARP_SIZE          16          // logical lanes/work items per warp

// PE-local register bank
`define PE_REG_DEPTH       8
`define PE_REG_ADDR_W      3           // log2(PE_REG_DEPTH)
`define PE_REG_W           32

// Datapath / accumulator
`define ACC_W               32
`define DATA_W               8         // native operand memory width (INT8 lane)
`define MAX_OPERAND_W       32         // widest value carried on internal buses

// Precision modes
`define PREC_INT8          2'b00
`define PREC_INT4          2'b01
// 2'b10 / 2'b11 reserved for future modes (e.g. INT16)

// ---------------------------------------------------------------------------
// ISA
// ---------------------------------------------------------------------------
`define INSTR_W             32
`define OPCODE_W              6
`define REG_ADDR_W            4        // register-index field width in ISA (room past PE_REG_DEPTH)
`define IMM_W                 18
`define BRANCH_OFF_W          18

// --- Program memory --------------------------------------------------------
// Sized to hold MODEL_SLOTS independent programs back-to-back in one BRAM
// image, so several trained models (e.g. digit recogniser, character
// recogniser) can live in the same bitstream and be selected at runtime by
// the top-level `model_sel` pin. Slot n starts at PC = n * PROG_SLOT_SIZE.
`define MODEL_SLOTS           1
`define PROG_SLOT_SIZE      2048       // instructions per model slot
`define PROG_SLOT_W          11        // log2(PROG_SLOT_SIZE)
`define PROGRAM_MEM_DEPTH   2048       // MODEL_SLOTS * PROG_SLOT_SIZE
`define PROGRAM_ADDR_W        11       // log2(PROGRAM_MEM_DEPTH) - increased to fit 1024+ instructions

// --- Tile buffer / data memory (core-local BRAM) ---------------------------
// One addressable row = WARP_SIZE * DATA_W = 16 * 8 = 128 bits = 16 bytes.
// Depths are set per-region so the weight region (which holds the trained
// parameters for every model slot) is the deep one, while the activation and
// result regions stay small. See README "BRAM budget".
`define TILE_ADDR_W          10        // address-bus width, covers the deepest region

// RTL v2: activations + results now live in ONE unified 16 KiB ping-pong
// dual-port RAM (core_tile_buffer.v) made of two 8 KiB banks. The row address
// is `TILE_ADDR_W bits wide; its MSB (bit ACT_BANK_BIT = byte-address bit 13)
// selects the bank when the host addresses the array directly (raw), and is
// supplied by the bank_sel register when the core's own instructions address it.
`define TILE_IN_DEPTH       512        //  8 KiB  = depth of ONE bank (Bank A / Bank B)
`define TILE_WGT_DEPTH     1024        // 16 KiB  trained weights (all model slots)
`define TILE_OUT_DEPTH      512        //  8 KiB  = depth of ONE bank (kept for port compatibility)
`define ACT_BANK_BIT          9        // row-address bit that selects the bank (TILE_ADDR_W-1)
`define ACT_BANK_ROWS       512        // rows per bank (must equal 1 << ACT_BANK_BIT)

// ---------------------------------------------------------------------------
// V3: 64 KiB DOUBLE-BUFFERED PING-PONG SHARED ACTIVATION RAM
// shared_activation_ram.v now holds two physical 32 KiB banks (bank_0/bank_1),
// each 2048 rows x 128 bit. The cores address it with a LOGICAL row OFFSET
// (ACT_OFF_W bits); the RAM's bank_toggle_reg decides which physical bank is
// the READ (input) bank and which is the WRITE (output) bank:
//     bank_toggle_reg == 0 : read bank_0, write bank_1   (even layers)
//     bank_toggle_reg == 1 : read bank_1, write bank_0   (odd layers)
// The host addresses the RAM RAW: ACT_ADDR_W bits, MSB = physical bank.
// The TILE_* / ACT_BANK_BIT macros above are kept unchanged for the core-local
// tile buffer, weights and biases.
// ---------------------------------------------------------------------------
`define ACT_OFF_W            11        // row offset inside one 32 KiB bank (0..2047)
`define ACT_ADDR_W           12        // raw physical row address: {bank, offset}
`define ACT_BANK_ROWS_V3   2048        // rows per physical bank
`define RAM_DEPTH          4096        // total activation rows (64 KiB) - roadmap 3.1
`define ACT_RAM_DEPTH      4096        // alias of RAM_DEPTH
`define ACT_PAD_ROW_V2      511        // zero-padding row used by V2 (compat) microcode
`define ACT_PAD_ROW_V3     2047        // zero-padding row in wide (V3) mode: last row of a bank

// Activation addressing mode (AXI REG_V3_MODE bit 0, distributed to every core)
//   0 = V2-compatible: only offset bits [8:0] are used (bit-exact with V2.1 microcode)
//   1 = V3 wide     : full 11-bit offsets, 2048 rows per bank (28x28 input fits unchunked)
`define ACT_MODE_V2_COMPAT  1'b0
`define ACT_MODE_V3_WIDE    1'b1

// Global hardware comparator (global_argmax.v) mode flag
`define ARG_MODE_MAX        1'b0        // classification (max logit)
`define ARG_MODE_MIN        1'b1        // distance minimisation (k-NN, k-Means, PSO)

// Convolution / AGU kernel modes (OP_CONV_CONFIG rd[1:0])
`define MODE_CONV3X3       2'b00       // K = 3 sliding window (V2 behaviour, default)
`define MODE_CONV1X1       2'b01       // K = 1: pointwise conv / dense / GEMM, pure linear AGU
`define MODE_DEPTHWISE     2'b10       // K = 3 addressing; per-channel weights packed by compiler

// 32-bit bias buffer: BIAS_DEPTH rows, each row = 16 PE biases x 32 bit = 512 bit.
// The host writes a row as 4 consecutive 128-bit beats (see core_tile_buffer.v).
`define BIAS_DEPTH           32

// ---------------------------------------------------------------------------
// Opcode map (6-bit). Multi-format 32-bit instructions.
// ---------------------------------------------------------------------------
`define OP_NOP           6'h00
`define OP_HALT          6'h01
`define OP_LOAD          6'h02   // I-type : rd <= MEM[rs1 + imm]
`define OP_STORE         6'h03   // I-type : MEM[rs1 + imm] <= rd
`define OP_MOVI          6'h04   // I-type : rd <= imm
`define OP_MOV           6'h05   // R-type : rd <= rs1
`define OP_ADD           6'h06   // R-type
`define OP_SUB           6'h07   // R-type
`define OP_MUL           6'h08   // R-type
`define OP_MAC           6'h09   // R-type : acc(rd) += rs1*rs2
`define OP_CMP           6'h0A   // R-type : flags <= cmp(rs1,rs2)
`define OP_MIN           6'h0B   // R-type
`define OP_MAX           6'h0C   // R-type
`define OP_AND           6'h0D   // R-type
`define OP_OR            6'h0E   // R-type
`define OP_XOR           6'h0F   // R-type
`define OP_SHIFT         6'h10   // R-type (shamt field, dir bit in aux[0])
`define OP_ZERO          6'h11   // R-type : rd <= 0
`define OP_NEG           6'h12   // R-type unary (rs1)
`define OP_ABS           6'h13   // R-type unary (rs1)
`define OP_BRANCH        6'h14   // B-type : branch if flag condition true
`define OP_JUMP          6'h15   // B-type : unconditional
`define OP_LOOP          6'h16   // B-type : rs1-- ; branch if rs1 != 0
`define OP_SET_PRECISION 6'h17   // P-type
`define OP_SYS_CLEAR     6'h18   // S-type : clear PE accumulators
`define OP_SYS_LOAD      6'h19   // S-type : load input/weight tile into array
                                //   imm[9:0]   = tile base row (both tiles)
                                //   imm[13:10] = K depth, 0 => 4 (see SYSLOAD_* below)
`define OP_SYS_START     6'h1A   // S-type : start systolic compute pass
`define OP_SYS_DRAIN     6'h1B   // S-type : drain results to tile buffer
`define OP_REDUCE_SUM    6'h1C   // RD-type
`define OP_REDUCE_MIN    6'h1D   // RD-type
`define OP_REDUCE_MAX    6'h1E   // RD-type
`define OP_RNG_NEXT      6'h1F   // I-type-like : rd <= rng_value
`define OP_MASK_SET      6'h20   // I-type : active_mask(warp) <= imm[WARP_SIZE-1:0]
`define OP_AGU_CONFIG    6'h21   // S-type: rd=AGU context, rs1=base reg, rs2=stride reg, imm=count
`define OP_AGU_ADV       6'h22   // S-type: rd=AGU context, advance by configured stride
`define OP_LOAD_OUT      6'h23   // I-type: load a byte from the output tile buffer
`define OP_ARGMAX        6'h24   // RD-type: running argmax over active lane scores
`define OP_QUANT_CONFIG  6'h25   // S-type: configure multiplier/right-shift/ReLU
                                //   imm[15:0] = M0 (UNSIGNED 16-bit multiplier)
                                //   {imm[17], rd[3:0]} = shift_n (5-bit right shift)
                                //   imm[16]   = ReLU enable
`define OP_AGU_CFG2      6'h26   // S-type (v2): 2-D row-wrap for an AGU context
                                //   rd = AGU context, rs1 = reg holding signed row_adv,
                                //   imm[13:0] = row_len (ADV steps per row; 0 => 1-D mode)
`define OP_CONV_CONFIG   6'h27   // S-type: configure stride, pad, in_dim, out_dim, quarters
                                //   imm[1:0]   = stride (1 or 2)
                                //   imm[3:2]   = pad (0: valid, 1: pad-1)
                                //   imm[9:4]   = in_dim (e.g. 28, 26, 14, 12, 10, 8, 7)
                                //   imm[15:10] = out_dim (e.g. 26, 24, 10, 8, 7, 4)
                                //   imm[17:16] = quarters (0: 1Q/4ch, 1: 2Q/8ch, 3: 4Q/16ch)
                                //   V3: rd[1:0] = kernel mode (MODE_CONV3X3 / MODE_CONV1X1 /
                                //       MODE_DEPTHWISE). rd = 0 keeps exact V2 behaviour.
`define OP_ARGMIN        6'h28   // V3 RD-type: running ARGMIN over active lane scores
                                //   (k-NN / k-Means / PSO distance minimisation).
                                //   NOTE: the ISA is 6-bit and OP_MIN (6'h0B) is the
                                //   element-wise R-type MIN; 4'h7 is PEOP_AND. ArgMin
                                //   therefore gets its own 6-bit opcode.
`define OP_POOL_CONFIG   6'h29   // V3 S-type: configure the streaming MaxPool on the
                                //   activation-RAM write path
                                //   imm[5:0]  = W (row width of the conv output, 2..POOL_MAX_W)
                                //   imm[6]    = enable (1 = pool every drained pixel row)
                                //   imm[17:7] = base row offset (in the WRITE bank) of the
                                //               pooled output map
                                //   Executing it also clears the pool's (x, y) counters.
`define OP_GAP_SCALE     6'h2A   // V3 S-type: stage the GAP multiplier  imm[15:0] = M0 = round(65536/N)
`define OP_GAP_CONFIG    6'h2B   // V3 S-type: configure streaming Global Average Pool on the write path
                                //   imm[10:0]  = output row offset (WRITE bank)
                                //   imm[11]    = enable (1 = average every drained pixel row)
                                //   {rd[3:0], imm[17:12]} = N, pixels per average (2..1023)
                                //   Uses the M0 staged by the preceding OP_GAP_SCALE.
                                //   Clears the accumulators. Mutually exclusive with POOL (GAP wins).
// 6'h2C - 6'h3F reserved
`define GAP_CFG_W            38        // {en, n[9:0], m0[15:0], base[10:0]}

// PE internal op field (drives systolic_pe ALU mux) — subset reused directly
`define PEOP_MAC   4'h0
`define PEOP_ADD   4'h1
`define PEOP_SUB   4'h2
`define PEOP_MUL   4'h3
`define PEOP_CMP   4'h4
`define PEOP_MIN   4'h5
`define PEOP_MAX   4'h6
`define PEOP_AND   4'h7
`define PEOP_OR    4'h8
`define PEOP_XOR   4'h9
`define PEOP_SHIFT 4'hA
`define PEOP_PASS  4'hB
`define PEOP_ZERO  4'hC
`define PEOP_NEG   4'hD
`define PEOP_ABS   4'hE

// ---------------------------------------------------------------------------
// SYS_LOAD immediate field layout
// The base-address and K fields used to overlap on imm[11:8]; they are now
// disjoint so a program can address any tile base with any K.
// ---------------------------------------------------------------------------
`define SYSLOAD_BASE_LSB      0
`define SYSLOAD_BASE_MSB      9        // 10-bit base row, matches TILE_ADDR_W
`define SYSLOAD_K_LSB        10
`define SYSLOAD_K_MSB        13        // 4-bit K, 0 is decoded as 4
`define SYSLOAD_AGU_FLAG     17        // use configured activation/weight AGUs
`define SYSDRAIN_AGU_FLAG    17        // use configured output AGU
`define SYSDRAIN_PUBLISH_FLAG 16       // also latch this drain's row into
                                        // final_result_row for top-level
                                        // classification export (Gap 2/3)
`define SYSDRAIN_TOGGLE_FLAG 15        // v2: toggle bank_sel after this drain lands
                                        // (set on the LAST drain of a layer)
`define SYSDRAIN_RESIDUAL_FLAG 14      // v2: add identity row (already in the WRITE
                                        // bank at the destination row) before ReLU/clamp
`define SYSLOAD_GATHER_FLAG  14        // v2: build the 4x4 activation tile from ONE
                                        // drained row (lane = r*4 + k) instead of 4 rows
`define SYSDRAIN_ARGMIN_FLAG 13        // v3: when PUBLISH is also set, the global
                                        // comparator runs in ArgMin mode for this result
// v3: SYS_DRAIN destination offset = imm[ACT_OFF_W-1:0] (bits 10..0) in wide mode;
//     bits 13..10 were unused in V2, so V2 programs are unaffected.

// Streaming MaxPool line-buffer depth (max conv-output row width W)
// V3 upgrade: expanded from 26 to 64 to natively support high-resolution MTCNN/FaceNet
`define POOL_MAX_W           64
`define POOL_W_BITS           7
`define POOL_MODE_2X2      1'b0        // standard 2x2 MaxPool (stride 2)
`define POOL_MODE_3X3      1'b1        // MTCNN R-Net/O-Net 3x3 MaxPool (stride 2)

// ---------------------------------------------------------------------------
// Warp state encoding (kept from original control model)
// ---------------------------------------------------------------------------
`define WARP_READY         2'b00
`define WARP_RUNNING       2'b01
`define WARP_WAITING       2'b10
`define WARP_DONE          2'b11

`endif
