# ProTENS-V V3.4M — Complete Program Execution, Cascade Pipeline & 4-Core Hardware Behavior Guide

**Scope:** Unified `prog_cascade.s` (`265` machine instructions across P-Net, `0-LUT` RGB→Gray, and 8-Layer Face-CNN), `rs1` & Family-F ISA primers, multi-scale pyramid scan, Stage-2 conversion math, and exact cycle-by-cycle behavior of **Cores 0–3** and all hardware subsystems per instruction.

**Primary Verified Sources:**
- Program & Builder: [`prog_cascade.s`](../hex_packages/prog_cascade.s), [`build_cascade_4hex.py`](../scripts/build_cascade_4hex.py)
- Hardware RTL: [`top.v`](../rtl/top.v), [`core_top.v`](../rtl/core_top.v), [`systolic_core_execute.v`](../rtl/systolic_core_execute.v), [`decoder.v`](../rtl/decoder.v), [`shared_activation_ram.v`](../rtl/shared_activation_ram.v), [`core_tile_buffer.v`](../rtl/core_tile_buffer.v), [`global_argmax.v`](../rtl/global_argmax.v)
- Deployment & TBs: [`run_cascade_pynq.py`](../pynq/run_cascade_pynq.py), [`run_live_webcam_pynq.py`](../pynq/run_live_webcam_pynq.py), [`tb_v3_cascade_pipeline.v`](../tb/tb_v3_cascade_pipeline.v)

---

## Section 1: Instruction Format Primer — `rs1` & Family F Opcodes

### 1.1 What Is `rs1` in Opcodes?
In ProTENS-V’s 32-bit instruction format ([`decoder.v`](../rtl/decoder.v#L30-L36), [`accelerator_pkg.vh`](../rtl/accelerator_pkg.vh#L18-L39)):

```text
[31:26]  opcode   (6 bits)  -> Which instruction (ADD, LOOP, AGU_CONFIG, etc.)
[25:22]  rd       (4 bits)  -> Destination register (or mode/ctx bits in S/P-type)
[21:18]  rs1      (4 bits)  -> Source Register 1   <-- HERE
[17:14]  rs2      (4 bits)  -> Source Register 2   (or upper bits of 18-bit imm)
[13:0]   ...                -> shamt/sdir or lower bits of imm
```

**`rs1` = Source Register 1** (**Register Source 1**). Each core physically implements **`8` vector registers (`r0`–`r7`)** of `16 lanes × 32 bits` (`PE_REG_DEPTH = 8`). Per `reads_rs1` in `decoder.v`, `rs1` supplies `reg_rd_a[0..15]` in four cases:

| Opcode Group | Example Syntax | What `rs1` Supplies |
| :--- | :--- | :--- |
| **Vector ALU (R-type)** | `ADD r3, r1, r2`, `CMP r2, r0, r1`, `SHIFT r3, r1, 4, L` | **1st 16-lane input vector** (`r1` or `r0`). |
| **Horizontal Reductions** | `REDUCE_SUM r2, r1`, `ARGMAX r2, r1`, `ARGMIN r2, r1` | **16-lane vector** scanned sequentially across cycles into a scalar/index in `rd`. |
| **Loop Counter** | `LOOP r7, tile_loop` | **Loop counter register (`r7`)**: active lanes decrement by 1; jumps iff `r7[lane 0] > 1`. |
| **AGU Configuration** | `AGU_CONFIG ctx, r2, r3, 9`, `AGU_CFG2 ctx, r1, 28` | Lane 0 of `rs1` supplies **base row offset** (`AGU_CONFIG`) or **2D row-wrap stride** (`AGU_CFG2`). |

*(Instructions where `reads_rs1 = 0`—like `MOVI`, `LOAD`, `STORE`, `BRANCH`, `CONV_CONFIG`, `POOL_CONFIG`, `SYS_CLEAR/LOAD/START/DRAIN`—ignore `rs1` as a register port and reuse bits `[17:0]` for immediate payloads.)*

---

### 1.2 Family F — Configurable Hardware Engine Opcodes (`8` Opcodes)
Family F configures ProTENS-V’s autonomous address, scaling, convolution, pooling, and GAP datapaths ([`protensv_asm.py`](../compiler/protensv_asm.py#L250-L327)):

1. **`AGU_CONFIG` (`0x21`) — `AGU_CONFIG ctx, rs1, rs2, count`**  
   Configures Context `ctx` (`0`=Activation, `1`=Weight, `2`=Output) with base `rs1[0]`, stride `rs2[0]`, and `count` (`0..16383`). Context `0` also resets `simt_agu` conv counters.  
   *Example:* `AGU_CONFIG 1, r2, r3, 36` → Weight AGU starts at row `r2=36`, steps `+4` rows (`r3`), `36` k-steps.
2. **`AGU_ADV` (`0x22`) — `AGU_ADV ctx`**  
   Steps Context `0`, `1`, or `2` forward (`ctx=0` steps `simt_agu` kernel tap `(ky, kx, q)`; `ctx=1` steps weights; `ctx=2` advances output row pointer by `+4` in M4 mode).  
   *Example:* `AGU_ADV 0` then `AGU_ADV 1`.
3. **`AGU_CFG2` (`0x26`) — `AGU_CFG2 ctx, rs1, row_len`**  
   Sets 2D row-wrap jump: every `row_len` advances, adds signed `rs1[0]` (`row_adv`).  
   *Example:* `AGU_CFG2 0, r5, 28` → jumps by `+r5` after every `28` advances.
4. **`QUANT_CONFIG` (`0x25`) — `QUANT_CONFIG m0, shift [, relu]`**  
   Programs dyadic requantizer: $\text{sat}_{\text{INT8}}(\text{ReLU}(\lfloor(\text{acc}\cdot M_0 + 2^{\text{shift}-1}) / 2^{\text{shift}}\rfloor))$.  
   *Example:* `QUANT_CONFIG 1256, 19, relu` ($M_0=1256$, `>>> 19`, clamp `<0` to `0`).
5. **`CONV_CONFIG` (`0x27`) — `CONV_CONFIG stride=1|2 [pad=0|1] in=.. out=.. quarters=1|2|4 [mode=3x3|1x1|dw] [m4=0|1]`**  
   Programs `simt_agu.v` for zero-`im2col` 2D kernel walking; **`m4=1`** computes 4 consecutive output pixels across the 4 PE rows simultaneously. *(Always issue `AGU_CONFIG 0, ...` **before** `CONV_CONFIG`.)*  
   *Example:* `CONV_CONFIG stride=1 pad=0 in=28 out=26 quarters=1 mode=3x3 m4=1`.
6. **`POOL_CONFIG` (`0x29`) — `POOL_CONFIG w=W enable=0|1 base=B [mode=2x2|3x3]`**  
   Intercepts drained activations on the write bus with `streaming_line_buffer.v` + `hardware_maxpool2d.v` at zero extra compute cycles.  
   *Example:* `POOL_CONFIG w=10 enable=1 base=0 mode=2x2` (pools `10×10 → 5×5` at `Bank 1[0]`).
7. **`GAP_SCALE` (`0x2A`) — `GAP_SCALE n=N | m0=M0`**  
   Stages unsigned 16-bit reciprocal $M_0 = \text{round}(65536 / N)$ for Global Average Pooling.  
   *Example:* `GAP_SCALE m0=4096` (divides `16` samples by `16` via `>>> 16`).
8. **`GAP_CONFIG` (`0x2B`) — `GAP_CONFIG n=N base=B enable=0|1`**  
   Clears 16 parallel 18-bit accumulators in `hardware_gap.v`, sums `N` drained pixels, and emits one averaged row at `base`. When used with `POOL_CONFIG`, MaxPool feeds directly into GAP.  
   *Example:* `GAP_CONFIG n=16 base=0 enable=1`.

---

## Section 2: Unified `prog_cascade.s` Dispatch & Stage 1 — MTCNN P-Net

### 2.1 P-Net Provenance, Layers (`6,632` Params) & Quantization Parameters
* **Source:** We did **not** train P-Net. It uses the official pretrained MTCNN checkpoint **[`pnet.pt`](../pnet.pt)** (`28,570` bytes, `6,632` FP32 parameters, legacy Fortran-stride pickle), quantized offline by [`build_cascade_4hex.py`](../scripts/build_cascade_4hex.py).
* **PReLU → ReLU Mapping:** `pnet.pt` has `58` PReLU negative-slope weights, which are replaced by hardware `ReLU` (`QUANT_CONFIG ..., relu`) on `conv1..conv3` and Linear (no ReLU) on `conv4_1` / `conv4_2`.
* **Normalization:** `P-Net` expects zero-mean inputs `(pixel - 128) / 128` (`INT8 ∈ [-128, +127]`, `SCALE_IN = 1/128 = 0.0078125`).

| Layer | Input → Output (`12×12` Patch) | Tensor Shapes (`W`, `B`, `PReLU`) | Calibrated `S_OUT` / `M0` (`shift=19`) | BRAM Rows (`prog_cascade.s`) |
| :--- | :--- | :--- | :--- | :--- |
| **`conv1` + `2×2` Pool** | `12×12×3 → 10×10×10 → 5×5×10` | `(10,3,3,3)`, `(10,)`, `(10,)` | `0.08` / `M0=1256` (ReLU) | Wgt `0..35`, Bias `0` |
| **`conv2`** | `5×5×10 → 3×3×16` | `(16,10,3,3)`, `(16,)`, `(16,)` | `0.09` / `M0=6694` (ReLU) | Wgt `36..179`, Bias `1` |
| **`conv3` (2 passes)** | `3×3×16 → 1×1×32` | `(32,16,3,3)`, `(32,)`, `(32,)` | `0.09` / `M0=3458` (ReLU) | Wgt `180..467`, Bias `2..3` |
| **`conv4_1` (Head 1)** | `1×1×32 → 1×1×2` `[nf, face]` | `(2,32,1,1)`, `(2,)` | `0.08` / `M0=2946` (Linear) | Wgt `468..499`, Bias `4` (`Bank 0[0]`) |
| **`conv4_2` (Head 2)** | `1×1×32 → 1×1×4` `[dx1,dy1,dx2,dy2]` | `(4,32,1,1)`, `(4,)` | `1/64=0.015625` / `M0=4712` | Wgt `500..531`, Bias `5` (`Bank 0[1]`) |

### 2.2 Block-by-Block Side-by-Side Assembly (`PC 0..123`)

#### Block 0 — Hardware Dispatcher (`prog_cascade.s`, lines 10–16)
```asm
MASK_SET 0xFFFF
SET_PRECISION 0
LOAD r0, 2047
MOVI r1, 1
CMP r2, r0, r1
BRANCH stage2_rgb2gray
```
Reads **`Bank 0[2047]`**: `0` falls through into `stage1_pnet`; `1` jumps to `stage2_rgb2gray` (`PC 124`).

#### Block 1 — Layer 0: `conv1` + Streaming `2×2` Pool (`Bank 0 → Bank 1`, lines 17–44)
- `QUANT_CONFIG 1256, 19, relu`: Requantize + ReLU for `conv1`.
- `AGU_CONFIG 0, r0, r1, 100` then `CONV_CONFIG stride=1 pad=0 in=12 out=10 quarters=1 mode=3x3 m4=1`: Configures `10×10` output grid in **4-pixel-parallel M4 mode**.
- `POOL_CONFIG w=10 enable=1 base=0 mode=2x2`: Streams `10×10` drain into `2×2` MaxPool, storing **`5×5×10` (`25` rows)** into `Bank 1[0..24]` with zero extra cycles.
- `p0_tile_loop` (`25` M4 tiles) × `p0_k_loop` (`9` taps, stride `r3=4` over weights `0..35`, Bias `0`), ending with `SYS_DRAIN 2046, toggle` (`Bank 1` becomes READ).

#### Block 2 — Layer 1: `conv2` (`Bank 1 → Bank 0`, lines 46–72)
- `POOL_CONFIG w=10 enable=0 base=0`: Disables pooling.
- `QUANT_CONFIG 6694, 19, relu`, `CONV_CONFIG in=5 out=3 quarters=4 mode=3x3 m4=1`.
- `MOVI r2, 36` (`weights 36..179`), `36` k-steps (`9` taps × `4` quarters), Bias `1`, `r7=3` M4 tiles (`ceil(9/4)=3`; `pix_valid` masks the 3 unused lanes on the 3rd tile), draining `9` rows into `Bank 0[0..8]` + `SYS_DRAIN 2046, toggle`.

#### Block 3 — Layer 2: `conv3` in 2 Passes (`Bank 0 → Bank 1`, lines 74–110)
- Since all 4 cores produce **`16` channels/pass**, `32` output channels split cleanly into 2 passes with **`m4=0`** (`1×1` output):
  - **Pass 0 (`ch 0..15`):** Weights `180..323` (`36` k-steps), Bias `2`, Output `ctx=2` at `Bank 1[0]`.
  - **Pass 1 (`ch 16..31`):** Re-inits `ctx=0` (`r0=0`), Weights `324..467`, Bias `3`, Output `ctx=2` at **`r5=1`** (`Bank 1[1]`).
- `SYS_DRAIN 2046, toggle` makes `Bank 1[0..1]` the active READ bank (`32` channels).

#### Block 4 & 5 — Heads `conv4_1` & `conv4_2` (`Bank 1 → Bank 0[0..1]`, lines 112–153)
- **Head 1 (`conv4_1`):** `QUANT_CONFIG 2946, 19` (linear), `CONV_CONFIG in=1 out=1 quarters=4 mode=1x1`, Weights `468..499` (`8` k-steps), Bias `4`, `SYS_DRAIN 0, agu` → **`Bank 0[0]`**. **No `toggle`** so `Bank 1` stays readable for Head 2!
- **Head 2 (`conv4_2`):** `QUANT_CONFIG 4712, 19` (linear), Weights `500..531` (`8` k-steps), Bias `5`, `ctx=2` base **`r1=1`**, `SYS_DRAIN 0, agu, publish` → **`Bank 0[1]`**, followed by `HALT`.

---

## Section 3: Pyramid Scan & Stage-2 P-Net → Face-CNN Conversion

### 3.1 Multi-Scale Pyramid Scan (`12×12` Stride `2`)
Because P-Net’s receptive field is fixed at `12×12`, the host downscales the `64×64` frame to multiple scales (`n × n`) so faces of any size fit inside a `12×12` window (`grid = (n - 10) // 2` positions per axis):
- **`5` scales** (`[45, 32, 20, 14, 12]`): `289 + 121 + 25 + 4 + 1 = 440` patches (default accuracy mode).
- **`3` scales** (`[20, 14, 12]`): `25 + 4 + 1 = 30` patches (live webcam mode).
- **`7` scales**: `113` patches; **`11` scales**: `1,004` patches.

### 3.2 Step 1 of Stage 2 — ROI Recovery, Square Crop & `28×28` Staging
1. **Unpack Heads (`Bank 0[0..1]`):**
   $$\text{margin} = (\text{fa\_i} - \text{nf\_i}) \times 0.08, \quad P(\text{face}) = \frac{1}{1 + e^{-\text{margin}}}, \quad d_i = q_i \times 0.015625$$
2. **Project Winning Cell `(best_gy, best_gx)` at `best_scale` Back to `64×64` (`pyr_f = 64.0 / best_scale`):**
   - `rx1 = floor((best_gx * 2 + dx1 * 12.0) * pyr_f)`, `ry1 = floor((best_gy * 2 + dy1 * 12.0) * pyr_f)`
   - `rx2 = floor((best_gx * 2 + 12 + dx2 * 12.0) * pyr_f)`, `ry2 = floor((best_gy * 2 + 12 + dy2 * 12.0) * pyr_f)`
3. **Square Clamp:** `side = clamp(max(rx2 - rx1, ry2 - ry1), 12, 64)` centered around `(cx, cy)` and clamped inside `[0, 64 - side]`.
4. **Resample `28×28` + `>> 1` Signed Safe Conversion:** Nearest-center resample of the `side×side` crop yields `784` RGB pixels `(R, G, B)`. Shifting right by `1` bit (`rv >> 1, gv >> 1, bv >> 1` ∈ `[0, 127]`) prevents unsigned values `>= 128` from wrapping negative in signed `INT8` MACs. Host writes rows `0..783` to `Bank 0` and sets **`Bank 0[2047] = {16{8'd1}}`**.

### 3.3 Stage 2 Assembly: `0-LUT` Hardware `RGB → Grayscale` (`prog_cascade.s`, lines 155–178)
On launch, `PC 4` branches to `stage2_rgb2gray` (`Bank 0 → Bank 1`). Systolic Core 0 evaluates a `1×1` conv with Rec.601 weights **`[38, 75, 14]`** (`[77, 150, 29] >> 1`, sum `= 127`, Bias `6` = `0`, weight rows `532..535`):
$$\text{Gray}_{\text{INT8}} = \frac{38(R \gg 1) + 75(G \gg 1) + 14(B \gg 1)}{128} \in [0, 127]$$
using `QUANT_CONFIG 1, 7` over `784` pixels (`g0_tile_loop`), followed by `SYS_DRAIN 2046, toggle` so `Bank 1` now holds the **`28×28×1`** grayscale image for Face-CNN.

---

## Section 4: Stage 3 — 8-Layer Face-CNN (`cnn_d3_ip`) & Side-by-Side Assembly

### 4.1 Provenance & Layer Summary (`1,886` Learned Parameters)
Trained offline on our **6-subject face dataset** (`0: Subhransu`, `1: Raghunandan`, `2: Rashmita`, `3: Banoj`, `4: Sasmita`, `5: Snigdha`); FP32 ROM weights extracted from [`hls_source_dat`](../../ProTENS-V_V2.0/custom_cnn_d3/hls_source_dat) into [`quant_manifest.json`](../../ProTENS-V_V2.0/custom_cnn_d3/quantized_int8/quant_manifest.json). All 8 layers run autonomously inside PL BRAM (`275,068` cycles in M4 mode vs `1,096,125` non-M4 = `3.985×` speedup):

| Cascade / CNN Layer | Transform | Params (`W + B`) | `M0` (`shift=19`) | BRAM Weights / Bias | Microcode Behavior (`prog_cascade.s`, lines 180–316) |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **L6 (`CNN L0`) Conv1** | `28×28×1 → 26×26×8` | `72 + 8 = 80` | `1049` (ReLU) | `536..544` (`r3=1`), `B7` | `169` M4 tiles × `9` taps (`676÷4=169`), toggle `B0` READ |
| **L7 (`CNN L1+L2`) Conv2+Pool** | `26×26×8 → 24×24×8 → 12×12×8` | `576 + 8 = 584` | `627` (ReLU) | `545..616` (`r3=4`), `B8` | `144` M4 tiles × `18` steps + `POOL_CONFIG w=24 mode=2x2` |
| **L8 (`CNN L3`) Conv3** | `12×12×8 → 10×10×8` | `576 + 8 = 584` | `1884` (ReLU) | `617..688` (`r3=4`), `B9` | `POOL enable=0`, `25` M4 tiles × `18` steps (`Bank 0[0..99]`) |
| **L9 (`CNN L4+L5+L6`) Conv4+Pool+GAP** | `10×10×8 → 8×8 → 4×4 → 1×8` | `576 + 8 = 584` | `2983` + GAP `m0=4096` | `689..760` (`r3=4`), `B10` | **Triple-fused pass**: `Conv4` (`16` M4 tiles) → `2×2 Pool` (`w=8`) → `16`-pt `GAP` → `Bank 1[0]` |
| **L10 (`CNN L7`) Dense** | `1×8 → 1×6` + **ArgMax** | `48 + 6 = 54` | `5364` (Linear) | `761..768` (`r3=4`), `B11` | `Pool/GAP off`, `2` k-steps (`ch 0..3`, `4..7`), `SYS_DRAIN 0, publish`, `HALT` |

---

## Section 5: Deep Architectural Behavior — What All 4 Cores Do on Every Command

### 5.1 Lockstep Execution Model: What Is Shared vs. What Each Core Owns (`top.v`)
Across the entire execution of `prog_cascade.hex`, **Cores 0, 1, 2, and 3 operate as a single SIMD/SIMT lockstep grid** driven by identical instruction streams, while each core owns distinct weights/biases and computes a disjoint slice of **4 output channels**:

```text
                +----------------------------------------------------------+
                |  SHARED CONTROL & INSTRUCTION FETCH (top.v)             |
                |  shared_instruction_ram (4 Read Ports) -> PC synced!    |
                +----+----------------+----------------+----------------+--+
                     |                |                |                |
        +------------v----+  +--------v--------+  +----v------------+  +v----------------+
        |     CORE 0      |  |     CORE 1      |  |     CORE 2      |  |     CORE 3      |
        |  4x4 PE Array   |  |  4x4 PE Array   |  |  4x4 PE Array   |  |  4x4 PE Array   |
        | w_core0 / bias0 |  | w_core1 / bias1 |  | w_core2 / bias2 |  | w_core3 / bias3 |
        | Out Ch: 0,4,8,12|  | Out Ch: 1,5,9,13|  | Out Ch: 2,6,10,14| | Out Ch: 3,7,11,15|
        | WR mask: 0x1111 |  | WR mask: 0x2222 |  | WR mask: 0x4444 |  | WR mask: 0x8888 |
        | + Master Cfg:   |  |                 |  |                 |  |                 |
        |   pool_cfg_*    |  |                 |  |                 |  |                 |
        |   gap_cfg_*     |  |                 |  |                 |  |                 |
        |   layer_toggle  |  |                 |  |                 |  |                 |
        +--------+--------+  +--------+--------+  +--------+--------+  +--------+--------+
                 |                    |                    |                    |
                 +--------------------+--------------------+--------------------+
                                      | OR-Merged 128-bit Pixel (16 Bytes)
                                      v
              +-----------------------------------------------------------------+
              |  shared_activation_ram.v (Pool / GAP -> 4 Coherent BRAM Copies) |
              +-----------------------------------------------------------------+
```

| Hardware Resource | Shared Across Cores or Per-Core Private? | Exact Ownership Mapping (`CORE_ID = 0..3`) |
| :--- | :--- | :--- |
| **Program Memory & PC** | **Shared Instruction RAM** (`4` independent read ports, synced PC) | Every core executes the exact same opcode on the exact same cycle (`dispatcher` starts all 4 together). |
| **Scalar Registers (`r0..r7`)** | **Per-core private** (`pe_local_regs`), identical values in lockstep | Each core runs its own loop counters (`r6`, `r7`) and AGU pointers (`ctx 0/1/2`) identically. |
| **Weight & Bias BRAM (`tilebuf`)** | **Per-core private** (`core_tile_buffer.v`) | `Core cid` loads `weights_cascade_core{cid}.hex` & `bias_cascade_core{cid}.hex`, storing filters for **`oc = out_off + cid + 4*col`** (`col = 0..3`). |
| **Activation BRAM (`Bank 0/1`)** | **4 coherent replicas** (`shared_activation_ram.v`) | Every core reads its own replica simultaneously with zero bank conflict; writes are **interleaved by byte mask** `16'h1111 << CORE_ID` and broadcast to all 4 replicas! |
| **Streaming Pool / GAP / Toggle** | **Mastered solely by Core 0** (`top.v` lines `227–240`) | Because all 4 cores execute identically, only Core 0’s `pool_cfg_we`, `gap_cfg_we`, and `bank_toggle_req` wire to `shared_activation_ram.v`. |
| **Global ArgMax Comparator** | **Stitches `core_result_row` of all 4 cores** (`global_argmax.v`) | Class `i` maps to `Core (i % 4), Lane (i / 4)` (`Class 0→C0.L0`, `Class 1→C1.L0`, ..., `Class 4→C0.L1`, `Class 5→C1.L1`). |

---

### 5.2 Command-by-Command 4-Core & Architecture Execution Trace

Here is precisely what happens inside the silicon hardware on **every instruction type** appearing in `prog_cascade.s`:

#### 1. `MASK_SET 0xFFFF` & `SET_PRECISION 0`
* **4 Cores:** All 4 cores simultaneously latch `active_mask_out = 16'hFFFF` in `active_mask.v` and `precision_mode = 2'b00` (`INT8`) in `precision_control.v`. All `16` register lanes and all `4×4` PEs in every core are active.

#### 2. `LOAD r0, 2047` → `MOVI r1, 1` → `CMP r2, r0, r1` → `BRANCH stage2_rgb2gray`
* **`LOAD r0, 2047`:** All 4 cores assert `act_rd_addr = 11'd2047` to their own replica of the active **READ bank** (`Bank 0` at kernel start), sign-extend each of the 16 bytes into 32 bits, and store them into `pe_local_regs` (`r0`).
* **`MOVI r1, 1`:** `simt_alu_cluster.v` time-shares physical ALUs across `ALU_ROUNDS` to broadcast `32'sd1` into all 16 lanes of `r1` in all 4 cores.
* **`CMP r2, r0, r1`:** Evaluates `(r0[lane] == r1[lane])` across all 16 lanes and updates **`flag_any_eq`** inside each core (`1` if `Bank 0[2047] == 1`, `0` if `Bank 0[2047] == 0`).
* **`BRANCH stage2_rgb2gray`:** `core_top.v` inspects `flag_any_eq`: all 4 cores simultaneously either keep incrementing PC (`PC = 6`, Stage 1 P-Net) or redirect `warp_pc.v` to `PC = 124` (`stage2_rgb2gray`).

#### 3. `QUANT_CONFIG m0, shift [, relu]`
* **4 Cores:** Every core’s `systolic_core_execute.v` latches identical `quant_m0` (`16b`), `quant_shift` (`5b`), and `quant_relu` (`1b`) registers to parameterize its 4-lane post-accumulator drain multiplier.

#### 4. `AGU_CONFIG ctx, rs1, rs2, count` & `CONV_CONFIG ... [m4=0|1]`
* **4 Cores:** Each core configures its own identical `simt_agu.v`:
  * **`AGU_CONFIG 0, ...` + `CONV_CONFIG`:** Arms the 2D convolution spatial walker (`in_dim`, `out_dim`, `stride`, `pad`, `quarters`, `mode`, **`m4`**). In **M4 mode (`m4=1`)**, `simt_agu` prepares 4 consecutive output pixel coordinates `(p+0, p+1, p+2, p+3)` on every tile pass (`4` read addresses per k-step!).
  * **`AGU_CONFIG 1, r2, r3, k_steps`:** Points each core’s private `core_tile_buffer` weight reader to `w_mem[base]`. Note: even though `r2` is identical across all 4 cores (`e.g. 545`), each core reads **different filter channels** from its own private `w_mem` (`Core 0` filters `oc 0,4`, `Core 1` filters `oc 1,5`, etc.)!
  * **`AGU_CONFIG 2, r0, r4, tiles`:** Sets output write address pointer (`step = 4` in M4 mode, `step = 1` in `m4=0` mode).

#### 5. `POOL_CONFIG w=W enable=.. base=..` / `GAP_SCALE` / `GAP_CONFIG`
* **Core 0 (Master):** Writes `pool_cfg_*` / `gap_cfg_bus` into **`shared_activation_ram.v`**, arming `streaming_line_buffer.v`, `hardware_maxpool2d.v`, and `hardware_gap.v` on the shared write bus.
* **Cores 1–3:** Execute identically to preserve lockstep cycle counts; their unconnected `pool_cfg_we`/`gap_cfg_we` ports are ignored in `top.v`.

#### 6. `SYS_CLEAR bias_row`
* **4 Cores:** Every core reads 1 full **512-bit row (`16 × INT32`)** from its private `bias_mem[bias_row]` inside `core_tile_buffer.v` and asserts `clear_all = 1` on `systolic_array_4x4.v`.
* **Inside Each `4×4` PE Array:** All 16 PEs load their initial 32-bit bias directly through the DSP48E1 **C-port** into `acc`:
  - PE columns `col = 0..3` load the biases for `Core cid`’s 4 assigned output channels (`cid + 4*col`), replicated across all `4` PE rows (`r = 0..3`) so all 4 M4 spatial pixels start with the same channel bias!

#### 7. `SYS_LOAD 0, agu` (FSM State `ST_LOAD`)
* **When `m4 = 1` (e.g., Conv1, Conv2, Conv3, Conv4):**
  * **Weights (`wgt_buf_flat`):** Each core reads `4` consecutive weight rows (`q*4 + r=0..3`, or `1` row repeated when `r3=1`) from its private `w_mem[agu_1]`: row `r` holds weights for input channel `r` across `Core cid`’s `4` output channels (`col = 0..3`).
  * **Activations (`act_buf_flat`):** `simt_agu` issues the exact `(ky, kx, q)` patch addresses for **`4` consecutive output pixels (`p+0, p+1, p+2, p+3`)** to the core’s dedicated replica of `shared_activation_ram` — placing pixel `p+r`’s 4 input channels `[q*4 + 0..3]` into PE row **`r`**!
* **When `m4 = 0` (e.g., P-Net `conv3`, `conv4_1`, `conv4_2`, `RGB→Gray`, `Face-CNN Dense`):**
  * Only PE **row `0`** receives active pixel data (`1` pixel/tile); in `RGB→Gray` (`1×1`) and `Dense`, each k-step feeds `4` consecutive input channels from Bank `READ`.

#### 8. `SYS_START` (FSM State `ST_SYS` — `stream_k + 6` Cycles)
* **All `64` MACs Compute Simultaneously (`4 cores × 16 PEs`):**
  * Activations flow **West → East** across each PE row; weights flow **North → South** across each PE column (`systolic_pe.v`).
  * On every clock cycle, each PE performs a signed INT8 multiply in `MREG` (`s1_mult`) and adds into `PREG` (`acc`).
  * In **M4 mode (`4` PE rows × `4` PE cols per core):**
    - Row `0..3` = Output Pixels `p+0, p+1, p+2, p+3`
    - Col `0..3` = Output Channels `cid+0, cid+4, cid+8, cid+12`
  * Accumulators remain at full **32-bit signed `INT32`** precision across all `k_loop` iterations (`SYS_LOAD`/`SYS_START`/`AGU_ADV` never truncate mid-sum!).

#### 9. `AGU_ADV 0` / `AGU_ADV 1` & `LOOP reg, label`
* **Inner `k_loop` (`LOOP r6, ...`):** All 4 cores step their input kernel coordinate (`AGU_ADV 0`) and weight row pointer (`AGU_ADV 1`) simultaneously, decrement `r6`, and jump back until all kernel taps `(ky, kx, q)` for the current pixel(s) have finished accumulating.

#### 10. `SYS_DRAIN 0, agu` (and Variants: `toggle`, `publish`)
1. **Hardware Dyadic Requantization (Per-Core Drain Pipeline):**
   Each core passes its finished PE accumulators through 4 parallel drain lanes (`(acc * quant_m0 + rounding) >>> quant_shift`, optional `ReLU`, saturate to `[-128, +127]`), generating `out_wdata[0..3]` (`4` INT8 bytes per output pixel across `col = 0..3`).
   - In **M4 mode (`m4=1` + `agu`)**: Each core drains up to **4 output rows (`agu_2 + 0..3`)** sequentially over 4 cycles, suppressed if `pix_valid[row] == 0` (tail padding protection).
2. **Interleaved 4-Core → 16-Channel Write Merge (`shared_activation_ram.v`):**
   Every core asserts `act_wr_mask = (16'h1111 << CORE_ID)`:
   - **Core 0** writes bytes `{0, 4, 8, 12}`
   - **Core 1** writes bytes `{1, 5, 9, 13}`
   - **Core 2** writes bytes `{2, 6, 10, 14}`
   - **Core 3** writes bytes `{3, 7, 11, 15}`
   Inside `shared_activation_ram.v`, all 4 cores’ writes arrive on the **same clock cycle** and merge into one complete **16-channel (`128-bit`) feature map pixel**.
3. **In-Flight Bus Interceptors (`POOL_CONFIG` / `GAP_CONFIG`):**
   - If **`POOL_CONFIG enable=1`**: `streaming_line_buffer.v` + `hardware_maxpool2d.v` intercept the merged `128-bit` pixel stream, compute `2×2` max across all `16` channels in parallel, and only commit writes to all 4 **WRITE-bank replicas** on odd `(x, y)` coordinates (`÷ 4` writes!).
   - If **`GAP_CONFIG enable=1`**: `hardware_gap.v` sums the incoming pixels across 16 parallel 18-bit accumulators and blocks BRAM writes until sample `N` (`16`), at which point it outputs `(sum * gap_m0 + 32768) >>> 16` into row `base` of all 4 replicas.
   - If **neither is enabled**: The merged 128-bit pixel writes directly into `agu_2` in all 4 WRITE-bank replicas.
4. **End-of-Layer Toggle (`SYS_DRAIN 2046, toggle`):**
   Because `SYS_DRAIN` re-drains the final PE accumulators on execution, `prog_cascade.s` targets **scratch row `2046`** (leaving data rows `0..2045` and padding/dispatch row `2047` untouched). When Core 0’s write retires, `bank_toggle_req_bus[0]` flips `bank_state` (`Bank 0 <-> Bank 1`), immediately turning the layer’s output bank into the **READ bank** for the next layer!
5. **Final Classifier Publish (`SYS_DRAIN 0, publish`):**
   In `conv4_2` (`PC 122`) and `Face-CNN Dense` (`PC 263`), all 4 cores latch their `4` drained bytes into **`final_result_row`** (`core_result_row`). [`global_argmax.v`](../rtl/global_argmax.v#L45-L60) reads `{Core 0.L0, Core 1.L0, Core 2.L0, Core 3.L0, Core 0.L1, Core 1.L1}` = **Subject Logits `0..5`**, scans across `.num_classes 6`, and presents `class_id_out` (`REG_CLASS 0x0008`), `winning_logit_out` (`REG_RESULT 0x0010`), and individual logits (`0x0030..0x0044`) to the Zynq ARM host.

#### 11. `HALT` (`PC 123` or `PC 264`)
* **All 4 Cores:** `core_top.v` sets `halt_seen = 1` and lowers `core_running`, asserting `core_done_bus[3:0] = 4'b1111`.
* **System Level (`device_control.v` & `protensv_axi_wrapper.v`):** Sees all 4 cores done, freezes the `REG_CYCLES` counter, latches `STATUS[0] = 1` (`done_latched`), clears `STATUS[1]` (`busy`), and drives the **`interrupt`** line back to the Zynq PS7 ARM core.
