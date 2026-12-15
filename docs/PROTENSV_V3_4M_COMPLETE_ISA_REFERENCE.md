# ProTENS-V V3.4M — Complete Instruction Set Architecture (ISA) & Possibilities Reference

This reference documents **all `44` hardware opcodes (`0x00`–`0x2B`)**, **all assembler directives**, **every 32-bit bitfield**, and **every flag/mode possibility**, verified directly against [accelerator_pkg.vh](../rtl/accelerator_pkg.vh), [protensv_asm.py](../compiler/protensv_asm.py), [systolic_core_execute.v](../rtl/systolic_core_execute.v), [simt_alu.v](../rtl/simt_alu.v), and [core_top.v](../rtl/core_top.v).

*(Note: The older `docs/PROTENSV_V3_ISA_AND_ASSEMBLY_MANUAL.md` lists `42` opcodes and omits V3.4M fields such as `CONV_CONFIG m4=1`, `.argmin`, and exact RTL bit layouts.)*

---

## 1. Instruction Word Formats (32-Bit Fixed Width)

Program memory (`0x3000` AXI window) stores up to **`1,024`** addressable 32-bit instructions (`PROGRAM_MEM_DEPTH = 2048` in package).

| Bit Slice | Width | R-Type (`ADD`, `SHIFT`, …) | I/B-Type (`MOVI`, `LOAD`, `BRANCH`, …) | S/P-Type (`CONV_CONFIG`, `SYS_DRAIN`, …) |
| :--- | :--- | :--- | :--- | :--- |
| `[31:26]` | `6` | `opcode` (`0x00`–`0x2B`) | `opcode` (`0x00`–`0x2B`) | `opcode` (`0x00`–`0x2B`) |
| `[25:22]` | `4` | `rd` (`r0`–`r7` exist in HW) | `rd` (or `0`) | Mode / AGU ctx / top bits (`shift[3:0]`, `n[9:6]`, `pool_mode`, `conv_mode+m4`) |
| `[21:18]` | `4` | `rs1` (`r0`–`r7`) | `rs1` (used by `LOOP`) | `rs1` (used by `AGU_CONFIG`, `AGU_CFG2`) |
| `[17:14]` | `4` | `rs2` (`r0`–`r7`) | `imm[17:14]` | `rs2` (`AGU_CONFIG`) or `imm[17:14]` |
| `[13:9]` | `5` | `shamt` (`0..31`, `SHIFT` only) | `imm[13:9]` | `imm[13:9]` |
| `[8]` | `1` | `sdir` (`0=L`, `1=R`, `SHIFT` only) | `imm[8]` | `imm[8]` |
| `[7:0]` | `8` | `0` (reserved) | `imm[7:0]` | `imm[7:0]` |

- **Hardware Registers:** `r0`–`r7` (`PE_REG_DEPTH = 8`), each `32`-bit signed per lane across **`16` SIMT lanes** (`WARP_SIZE = 16`). Note `protensv_asm.py` allows encoding `r0..r15` (`4` bits), while physical RTL indexes `rd[2:0]`, `rs1[2:0]`, `rs2[2:0]`.
- **Reserved / Unassigned Opcodes:** `0x2C`–`0x3F` (unused).

---

## 2. Assembler Directives (Metadata & AXI Mode Setup)

Directives emit `.json` metadata consumed by the PYNQ driver (`0x002C V3_MODE`) rather than 32-bit machine instructions:

| Directive | Possibilities | Hardware Effect (`protensv_axi_wrapper.v`) |
| :--- | :--- | :--- |
| `.v3_mode <m>` | `wide` (`1`) \| `compat` (`0`) | Sets `V3_MODE[0]`: `0` = V2 9-bit activation offsets (`512` rows/bank); `1` = V3 11-bit wide offsets (`2,048` rows/bank, `64 KiB` ping-pong). |
| `.num_classes <N>` | `0..15` (`0` means `10`) | Sets `V3_MODE[7:4]`: limits `global_argmax.v` scan to classes `0..N-1` (e.g., `6` for Face-CNN, `2` for P-Net). |
| `.argmin` | *(flag, no argument)* | Sets `V3_MODE[1]` (`argmin_force = 1`): forces `global_argmax.v` into minimum-score selection (`k-NN`, `k-Means`, `PSO`). |
| `.equ NAME, VAL` | Any constant expression | Compile-time constant substitution in assembly source. |

---

## 3. Master Table of All 44 Opcodes (`0x00`–`0x2B`)

### Family A — Control Flow & System State
| Hex | Mnemonic | Syntax & Possibilities | Exact Encoding & RTL Behavior |
| :--- | :--- | :--- | :--- |
| `0x00` | `NOP` | `NOP` | `imm=0`. Transitions `ST_IDLE -> ST_DONE` (1 instruction slot, no state mutation). |
| `0x01` | `HALT` | `HALT` | `0x04000000`. Handled directly in `core_top.v`: sets `halt_seen=1`, halts PC, latches `done_latched` (`STATUS[0]`), raises `interrupt`. |
| `0x14` | `BRANCH` | `BRANCH label` \| `BRANCH addr18` | Sets `branch_redirect=1` in `core_top.v` **iff `flag_any_eq == 1`** (updated by prior `CMP` / ALU ops). |
| `0x15` | `JUMP` | `JUMP label` \| `JUMP addr18` | Unconditional branch to `imm[10:0]` in `core_top.v`. |
| `0x16` | `LOOP` | `LOOP rs1, label` \| `LOOP rs1, addr18` | Decrements active lanes of `rs1`: if `lane != 0`, writes `lane - 1`; jumps if **`rs1[lane 0] > 1`** (1 executes body once then exits; 0 exits immediately). |
| `0x17` | `SET_PRECISION` | `SET_PRECISION 0` \| `1` (`2`,`3` reserved) | Sets `prec_mode_in = imm[1:0]`: `0 = PREC_INT8`, `1 = PREC_INT4` (`2,3` reserved for future precision). |
| `0x20` | `MASK_SET` | `MASK_SET mask16` (e.g., `0xFFFF`, `0x00FF`) | Sets 16-bit lane predicate `active_mask(warp) <= imm[15:0]`. Bit `i=0` masks lane `i` out of `flag_all_eq`, reductions, and `STORE` byte enables. |

---

### Family B — Data Movement & Local Register / BRAM Access
| Hex | Mnemonic | Syntax & Possibilities | Exact Encoding & RTL Behavior |
| :--- | :--- | :--- | :--- |
| `0x02` | `LOAD` | `LOAD rd, imm18` (`0..2047` in wide mode) | Reads 128-bit row at `imm[10:0]` from current **READ bank** (`in_rdata`) and **sign-extends each INT8 lane** (`[7:0] -> [31:0]`) into all 16 lanes of `rd`. |
| `0x23` | `LOAD_OUT` | `LOAD_OUT rd, imm18` (`0..2047`) | Same as `LOAD`, but reads from `out_rdata` (output/write port) and sign-extends INT8 lanes into `rd`. |
| `0x03` | `STORE` | `STORE rd, imm18` (`0..2047`) | **Note:** `imm` only (`rs1` is ignored; `rd` holds the source register!). Writes low 8 bits (`[7:0]`) of each lane in `rd` masked by `active_mask_out` into core-local tile memory at `imm[10:0]`. |
| `0x04` | `MOVI` | `MOVI rd, imm18` (`-131072..+131071` signed) | Sign-extends 18-bit immediate to 32 bits (`imm_val`) and broadcasts it via `PEOP_PASS` across **all 16 lanes** of `rd`. |
| `0x05` | `MOV` | `MOV rd, rs1` | Vector copy across all 16 lanes: `rd[i] <= rs1[i]` (`PEOP_PASS`). Also updates `flag_any_eq` / `flag_all_eq` via ALU writeback. |

---

### Family C — 16-Lane SIMT Vector ALU (`simt_alu.v`)
All R-type instructions execute across 16 parallel 32-bit lanes (`4` ALUs time-shared over `4` rounds inside `simt_alu_cluster.v`). All ALU writebacks also update **`flag_any_eq`** (`|cmp_eq_bus`) and **`flag_all_eq`** (`&(cmp_eq_bus | ~active_mask_out)`).

| Hex | Mnemonic | Syntax & Possibilities | Exact RTL Operation per Lane (`i = 0..15`) |
| :--- | :--- | :--- | :--- |
| `0x06` | `ADD` | `ADD rd, rs1, rs2` | `rd[i] <= rs1[i] + rs2[i]` (32-bit signed). |
| `0x07` | `SUB` | `SUB rd, rs1, rs2` | `rd[i] <= rs1[i] - rs2[i]` (32-bit signed). |
| `0x08` | `MUL` | `MUL rd, rs1, rs2` | **`$signed(rs1[i][15:0]) * $signed(rs2[i][15:0])`** -> full 32-bit signed product (`mul16_comb` on DSP48, no `>> 8`). |
| `0x09` | `MAC` | `MAC rd, rs1, rs2` | **Reserved / legacy mnemonic:** `ACC` MAC lives in systolic `SYS_START`. In `decode_pe_op()` (`systolic_core_execute.v`), `OP_MAC` currently falls into `default: PEOP_PASS` (`rd <= rs1`). Do not use as scalar vector MAC. |
| `0x0A` | `CMP` | `CMP rd, rs1, rs2` | `rd[i] <= (rs1[i] == rs2[i]) ? 32'd1 : 32'd0`. Latches `flag_any_eq` (used by `BRANCH`) and `flag_all_eq`. |
| `0x0B` | `MIN` | `MIN rd, rs1, rs2` | `rd[i] <= (rs1[i] < rs2[i]) ? rs1[i] : rs2[i]` (signed 32-bit). |
| `0x0C` | `MAX` | `MAX rd, rs1, rs2` | `rd[i] <= (rs1[i] > rs2[i]) ? rs1[i] : rs2[i]` (signed 32-bit; `MAX rd, rs1, zero_reg` gives vector ReLU). |
| `0x0D` | `AND` | `AND rd, rs1, rs2` | `rd[i] <= rs1[i] & rs2[i]` (32-bit bitwise AND). |
| `0x0E` | `OR` | `OR rd, rs1, rs2` | `rd[i] <= rs1[i] | rs2[i]` (32-bit bitwise OR). |
| `0x0F` | `XOR` | `XOR rd, rs1, rs2` | `rd[i] <= rs1[i] ^ rs2[i]` (32-bit bitwise XOR). |
| `0x10` | `SHIFT` | `SHIFT rd, rs1, shamt` \| `SHIFT rd, rs1, shamt, L\|R` | `shamt = [13:9]` (`0..31`), `dir = [8]` (`0` = `L` default arithmetic left `<<<`, `1` = `R` arithmetic right `>>>`). |
| `0x11` | `ZERO` | `ZERO rd` | `rd[i] <= 32'sd0` (`PEOP_ZERO`). |
| `0x12` | `NEG` | `NEG rd, rs1` | `rd[i] <= -rs1[i]` (32-bit two's-complement negation). |
| `0x13` | `ABS` | `ABS rd, rs1` | `rd[i] <= (rs1[i] < 0) ? -rs1[i] : rs1[i]`. |
| `0x1F` | `RNG_NEXT` | `RNG_NEXT rd` | Defined in ISA/assembler (`0x1F`, comment mentions LFSR for PSO), **but** currently has no `case` arm in `systolic_core_execute.v` (falls through `default` as `PEOP_PASS`). |

---

### Family D — Horizontal Reductions & Vector Index Finders (`ST_REDUCE_*`)
Fold sequentially across all `16` lanes in `LANES` cycles (`ST_REDUCE_WAIT`), respecting `active_mask_out[lane]`. Result broadcasts to **all 16 lanes of `rd`** AND `reduce_result`.

| Hex | Mnemonic | Syntax | Exact Hardware Behavior |
| :--- | :--- | :--- | :--- |
| `0x1C` | `REDUCE_SUM` | `REDUCE_SUM rd, rs1` | Sums active 32-bit signed lanes of `rs1`; writes scalar sum to `rd`. |
| `0x1D` | `REDUCE_MIN` | `REDUCE_MIN rd, rs1` | Finds minimum value across active lanes of `rs1`; writes value to `rd`. |
| `0x1E` | `REDUCE_MAX` | `REDUCE_MAX rd, rs1` | Finds maximum value across active lanes of `rs1`; writes value to `rd`. |
| `0x24` | `ARGMAX` | `ARGMAX rd, rs1` | Finds lane index `0..15` holding the maximum active value (`reduce_best_idx`); writes index to `rd`. |
| `0x28` | `ARGMIN` | `ARGMIN rd, rs1` | Finds lane index `0..15` holding the minimum active value (`k-NN` / `k-Means` / `PSO`); writes index to `rd`. |

---

### Family E — Systolic Array Control (`systolic_core_execute.v`)

#### 1. `SYS_CLEAR` (`0x18`)
- **Syntax:** `SYS_CLEAR` (defaults to bias row `0`) \| `SYS_CLEAR bias_row` (`0..31`)
- **Encoding:** `imm[9:0] = bias_addr` (uses lower 5 bits `0..31` for `BIAS_DEPTH = 32`).
- **Behavior:** Clears PE accumulators (`clear_all = 1`) and preloads 16 × `INT32` biases from `bias_mem[bias_row]` per core.

#### 2. `SYS_LOAD` (`0x19`)
- **Syntax:** `SYS_LOAD [base] [, k=N] [, gather] [, agu]`
- **Exact Bitfield Possibilities (`imm[17:0]`):**
  - `imm[9:0]`: Static tile base row (`0..1023`; default `0` if omitted or ignored when `agu` set).
  - `imm[13:10]`: K-depth (`1..15`; `0` and `16` decode as **`4`**, default `4`).
  - `imm[14]` (`gather`): `1` = build a `4×4` activation tile from **one** drained row (`lane = r*4 + k`) instead of 4 consecutive rows (ignored in M4 mode).
  - `imm[17]` (`agu`): `1` = ignore static `base` and take Activation address from **AGU Context `0`** (`agu_base[0]`) and Weight address from **AGU Context `1`** (`agu_base[1]`).
  - *(In `CONV_CONFIG ... m4=1` mode, always fetches 4 consecutive output pixels' rows via `row_off_m`.)*

#### 3. `SYS_START` (`0x1A`)
- **Syntax:** `SYS_START`
- **Behavior:** Streams the loaded `act_buf_flat` & `wgt_buf_flat` tiles through the `4×4` systolic array (`stream_k + 4 + 4 - 2 = stream_k + 6` cycles).

#### 4. `SYS_DRAIN` (`0x1B`)
- **Syntax:** `SYS_DRAIN [offset] [, agu] [, publish] [, toggle] [, residual] [, argmin]`
- **Exact Bitfield Possibilities (`imm[17:0]`):**
  - `imm[10:0]`: Explicit write-bank row offset (`0..2047` in wide mode, `0..511` in compat mode). Note: dummy address `2046` is commonly used with `SYS_DRAIN 2046, toggle` when the layer's tiles already drained inside a loop.
  - `imm[17]` (`agu`): Write to **AGU Context `2`** (`agu_base[2]`). When `m4=1` is active AND `agu` is set, writes up to `4` sequential output pixel rows (`out_addr + 0..3`) masked by `pix_valid`!
  - `imm[16]` (`publish`): Latch drained row into `final_result_row` -> drives `global_argmax.v` (`CLASS_ID`, `RESULT`, `LOGIT_0..9`).
  - `imm[15]` (`toggle`): Flip `act_bank_state` (`Bank 0 <-> Bank 1`) **after** the drain write commits (`ST_DONE`). Use on the final instruction of a layer.
  - `imm[14]` (`residual`): Add existing row already sitting at destination address in the WRITE bank (`out_rdata`) before ReLU/INT8 clamp (skip connection; do **not** combine with `POOL_CONFIG enable=1` or `GAP_CONFIG enable=1`).
  - `imm[13]` (`argmin`): Only valid with `publish`; sets `final_argmin_flag` so `global_argmax.v` picks the **minimum** logit (`ARG_MODE_MIN`).

---

### Family F — Configurable Hardware Engines (AGU, Requantizer, Conv, Pool, GAP)

#### 1. `AGU_CONFIG` (`0x21`), `AGU_ADV` (`0x22`), `AGU_CFG2` (`0x26`)
- **`AGU_CONFIG ctx, rs1, rs2, count`**:
  - `ctx` (`rd[3:0]`): `0` = Activation/Kernel walk, `1` = Weights, `2` = Output write (`>2` ignored).
  - `rs1`, `rs2`: Scalar registers (`lane 0` read) holding initial `base` and signed `stride`.
  - `count` (`imm[13:0]`): Total steps (`0..16383`). Also resets `2D` row-wrap counters (`agu_rowlen=0`); when `ctx == 0`, resets `simt_agu.v` conv counters (keeps conv geometry).
- **`AGU_ADV ctx`**:
  - Advances Context `0`, `1`, or `2` by `stride` (and triggers `simt_agu` `adv_kernel` when `ctx == 0`, `adv_tile` when `ctx == 2` if `current_layer == 6`).
- **`AGU_CFG2 ctx, rs1, row_len`**:
  - Configures 2D wrap for Context `ctx`: after `row_len` (`imm[13:0]`, `0` = 1D) advances, adds `rs1` (`lane 0` signed `row_adv`).

#### 2. `QUANT_CONFIG` (`0x25`)
- **Syntax:** `QUANT_CONFIG m0, shift [, relu]`
- **Bit Encoding:** `imm[15:0] = m0` (`0..65535` unsigned), `imm[16] = relu` (`1` = clamp `<0` to `0`, `0` = preserve signed `[-128..127]`), `{imm[17], rd[3:0]} = shift` (`0..31`).
- **Hardware Formula:** `sat_int8((acc_int32 * m0 + (1 << (shift-1))) >>> shift)`.

#### 3. `CONV_CONFIG` (`0x27`)
- **Syntax:** `CONV_CONFIG stride=1|2 [pad=0|1] in=1..63 out=1..63 quarters=1|2|4 [mode=3x3|1x1|dw] [m4=0|1]`
- **All Bitfields (`simt_agu.v`):**
  - `imm[1:0]` = `stride` (`1` or `2`)
  - `imm[3:2]` = `pad` (`0` = valid, `1` = zero-pad 1 using `Bank[2047]`/`Bank[511]`)
  - `imm[9:4]` = `in_dim` (`1..63`)
  - `imm[15:10]` = `out_dim` (`1..63`)
  - `imm[17:16]` = `quarters`: `0` (`1Q` = `1..4` ch), `1` (`2Q` = `5..8` ch), `3` (`4Q` = `9..16` ch)
  - `rd[1:0]` = `mode`: `0` = `3x3` (`MODE_CONV3X3`), `1` = `1x1` / linear / Dense (`MODE_CONV1X1`), `2` = depthwise (`MODE_DEPTHWISE` / `dw`)
  - `rd[2]` = `m4`: `0` = standard 1 output pixel/tile; `1` = **M4 mode** (processes 4 consecutive raster output pixels per tile, one per PE row — `4x` throughput!).

#### 4. `POOL_CONFIG` (`0x29`)
- **Syntax:** `POOL_CONFIG w=W enable=0|1 base=0..2047 [mode=2x2|3x3]`
- **All Bitfields (`hardware_maxpool2d.v` + `streaming_line_buffer.v`):**
  - `imm[5:0]` = `W` (`2..64`, `0` encodes `64` when `enable=1`) — incoming conv-output row width (`<= POOL_MAX_W = 64`).
  - `imm[6]` = `enable` (`1` = intercept drained pixels and maxpool on write bus; `0` = bypass).
  - `imm[17:7]` = `base` (`0..2047`) — write-bank row offset where pooled map starts.
  - `rd[0]` = `mode`: `0` = `2x2` stride `2` (default), `1` = `3x3` stride `2` (MTCNN `R-Net`/`O-Net` mode).
  - Resets internal line-buffer `(x, y)` counters on execution.

#### 5. `GAP_SCALE` (`0x2A`) & `GAP_CONFIG` (`0x2B`)
- **`GAP_SCALE n=N` \| `GAP_SCALE m0=M0`**:
  - Stages 16-bit unsigned reciprocal multiplier `gap_m0_stage = imm[15:0]`. Passing `n=N` (`2..1023`) auto-computes `round(65536 / N)` (e.g., `n=16 -> 4096`).
- **`GAP_CONFIG n=N base=0..2047 [enable=0|1]`**:
  - `imm[10:0] = base`, `imm[11] = enable`, `{rd[3:0], imm[17:12]} = N` (`2..1023`).
  - Must follow `GAP_SCALE`. Clears 16 parallel 18-bit accumulators; drops raw intermediate drained rows until `N` pixels arrive, then emits one averaged row `sat_int8((sum * m0 + 32768) >>> 16)` at `base`. **GAP wins over POOL** if both enabled; do not combine with `residual`.
