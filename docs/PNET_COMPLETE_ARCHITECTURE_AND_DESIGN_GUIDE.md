# ProTENS-V3.4M — Complete P-Net Implementation, Bit-by-Bit Dataflow & Design Rationale

This folder (`PNet_Implementation_Package`) contains every `.hex`, `.s`, `.json`, `.pt`, Python packer/quantizer, and RTL testbench needed to understand, inspect, rebuild, simulate, or deploy the **Stage-1 MTCNN Proposal Network (P-Net)** and its handoff into **Stage 2 (`RGB->Gray`) + Stage 3 (`Face-CNN`)** on the Xilinx Zynq-7020 (`xc7z020clg400-1`, PYNQ-Z2).

---

## 1. Folder Inventory

| Subfolder / File | Purpose |
| :--- | :--- |
| `hex/prog_cascade.hex`, `hex/prog_cascade.s`, `hex/prog_cascade_meta.json` | Unified 265-instruction microcode (`Bank_A[2047] == 0` → Stage-1 P-Net; `== 1` → Stage 2+3 RGB→Gray + Face-CNN). |
| `hex/weights_cascade_core0..3.hex` | 4-core quantized INT8 weights (`769` rows/core × 128-bit): P-Net (`0..531`), RGB→Gray (`532..535`), Face-CNN (`536..768`). |
| `hex/bias_cascade_core0..3.hex` | 4-core INT32 biases (`12` rows/core × 512-bit): P-Net (`0..5`), RGB→Gray (`6`), Face-CNN (`7..11`). |
| `hex/prog_pnet_v3.hex`, `hex/prog_pnet_v3.s`, `hex/prog_pnet_v3.json` | Earlier standalone P-Net-only microcode (before unification into `prog_cascade.hex`). |
| `hex/cascade.hex`, `hex/cascade_test2.hex`, `hex/cascade_test3.hex`, `hex/frame_64x64.hex`, `hex/user_frame_64x64.hex` | `64x64` RGB camera frames (`4,096` lines of 32-bit `RRGGBB00`). |
| `hex/cascade_28x28.hex`, `hex/cascade_pipeline.*` | Legacy `28x28` frame and compiler-generated cascade variant. |
| `hex/pnet_golden.hex`, `hex/pnet_pyramid.hex` | Legacy software-golden reference tables (used only by earlier `tb_v3_pnet_roi.v`; **not** used in live cascade or `tb_v3_cascade_pipeline.v`). |
| `model/pnet.pt` | Official pretrained MTCNN P-Net FP32 PyTorch checkpoint (never retrained). |
| `scripts/build_cascade_4hex.py`, `scripts/protensv_asm.py` | Active builder & assembler generating the unified 4-hex cascade package. |
| `scripts/quantize_pnet_v3.py`, `scripts/gen_pnet_golden.py` | Standalone quantizer and legacy golden generator. |
| `tb/tb_v3_cascade_pipeline.v`, `tb/tb_v3_pnet_roi.v` | SystemVerilog/Verilog testbenches (4-hex RTL cascade vs. legacy standalone ROI). |

---

## 2. P-Net Neural Architecture (`model/pnet.pt`)

P-Net is a compact, fully convolutional **5-layer** binary face detector + bounding-box regressor trained in MTCNN (`pnet.pt`). Facial landmark prediction (eyes/nose/mouth) belongs to O-Net in full 3-stage MTCNN and is **not** present in P-Net — P-Net only predicts **face probability (`conv4_1`)** and **bounding-box corner shifts (`conv4_2`)**.

| Layer | Tensor Shape `(Cout, Cin, kH, kW)` | Spatial Map | Activation | Weight Rows (`weights_cascade_core0..3`) | Bias Row | Requant Scale (`s_out`) | `M0` (`shift=19`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Input Patch** | `—` | `12 × 12 × 3` | Signed INT8 (`val - 128`) | `—` | `—` | `SCALE_IN = 1/128 = 0.0078125` | `—` |
| **Layer 0 (`conv1` + `2x2 Pool`)** | `(10, 3, 3, 3)` | `12×12×3 → 10×10×10 → 5×5×10` | ReLU | `0..35` (`36` rows) | `0` | `0.08` | `1256` |
| **Layer 1 (`conv2`)** | `(16, 10, 3, 3)` | `5×5×10 → 3×3×16` | ReLU | `36..179` (`144` rows) | `1` | `0.09` | `6694` |
| **Layer 2 (`conv3`, 2 passes)** | `(32, 16, 3, 3)` | `3×3×16 → 1×1×32` | ReLU | `180..323` (`ch 0..15`), `324..467` (`ch 16..31`) | `2, 3` | `0.09` | `3458` |
| **Layer 3 (`conv4_1` Head 1)** | `(2, 32, 1, 1)` | `1×1×32 → 1×1×2` | Linear (`no relu`) | `468..499` (`32` rows) | `4` | `0.08` | `2946` |
| **Layer 4 (`conv4_2` Head 2)** | `(4, 32, 1, 1)` | `1×1×32 → 1×1×4` | Linear (`no relu`) | `500..531` (`32` rows) | `5` | `0.015625` (`1/64`) | `4712` |

*(Followed inside the same BRAM image by Stage 2 RGB→Gray weights `532..535` / bias `6`, and Stage 3 Face-CNN weights `536..768` / biases `7..11`.)*

---

## 3. Bit-by-Bit Memory & Hex Encoding Specification

### 3.1 Input Frame `.hex` Format (`cascade*.hex`, `frame_64x64.hex`)
- `4,096` lines (`64 × 64` raster order: `idx = y * 64 + x`).
- Each line is `8` hex digits (`32` bits):

```text
Bit:    [31:24]   [23:16]   [15:8]    [7:0]
Field:     R         G         B       0x00 (padding)
```

### 3.2 Activation BRAM Row Format (`shared_activation_ram.v`, Bank `0` & Bank `1`)
- Two physical banks (`Bank 0` / `Bank 1`), **`2,048` rows × `128` bits (`16` bytes)** per bank (`ACT_OFF_W = 11`, `32 KiB` per bank, `64 KiB` total).
- Host AXI V3 window: `0x1_0000 .. 0x1_7FFF` (`Bank 0`), `0x1_8000 .. 0x1_FFFF` (`Bank 1`). Row address = `{bank[0], row_offset[10:0]}`.
- **12×12 P-Net Patch Staging (`Bank 0`, rows `0..143`):**
  For each pixel `(py, px)` inside a `12x12` window, each channel is shifted to zero-mean signed INT8 (`c_i8 = clamp(val - 128, -128, 127)`):

```text
Bit:    [127:24]    [23:16]     [15:8]      [7:0]
Lane:  Lanes 3..15  Lane 2      Lane 1      Lane 0
Value:   0x00..       B_i8        G_i8        R_i8
```

- **Dispatch Control Row (`Bank 0`, row `2047` = `ACT_PAD_ROW_V3`):**
  - Writing `0x000...0000` (`0`) to `Bank_0[2047]` selects **Stage 1: P-Net (`12x12x3`)**.
  - Writing `{16{8'd1}}` (`1` in lanes) to `Bank_0[2047]` makes `prog_cascade.hex` branch at `PC = 4` (`BRANCH stage2_rgb2gray`) into **Stage 2 (`RGB->Gray`) + Stage 3 (`Face-CNN`)**.

### 3.3 Weight BRAM Bit Layout (`weights_cascade_core0..3.hex`)
- Each core (`core 0..3`) holds up to **`1,024` rows × `128` bits** (`32` hex characters/line). Cascade uses **`769 / 1024`** rows.
- Every convolution filter tensor `qw[oc, ic, ky, kx]` (`INT8` in `[-127, 127]`) is packed identically to `simt_agu.v` + `systolic_core_execute.v`:
  ```text
  Loop order: ky (0..kH-1) -> kx (0..kW-1) -> q (0..ceil(Cin/4)-1) -> r (0..3)
  Inside 128-bit row for Core `cid` (cid in 0..3):
    ic = q * 4 + r
    byte[col] (bits [8*col+7 : 8*col], col=0..3) = qw[out_offset + cid + 4*col, ic, ky, kx]   (if ic < Cin and oc < Cout, else 0)
    byte[4..15] = 0x00
  ```
- **Why 4 Cores × 4 Columns = 16 Channels per Pass:**  
  Each systolic core has a `4×4` PE array (`4` columns produce `4` output channels; `4` cores produce `4 × 4 = 16` output channels in parallel: Core `cid` computes channels `cid, cid+4, cid+8, cid+12`).  
  That is why `conv3` (`32` output channels) runs in **2 passes**: Pass 0 computes `ch 0..15` (`Bank 1[0]`), Pass 1 computes `ch 16..31` (`Bank 1[1]`).

### 3.4 Bias BRAM Bit Layout (`bias_cascade_core0..3.hex`)
- Each core holds up to **`32` rows × `512` bits** (`16 × INT32`, `128` hex characters/line). Cascade uses **`12 / 32`** rows.
- Each `512`-bit line replicates four `128`-bit chunks (one per PE row `r=0..3`), where each `128`-bit chunk stores `{col3_i32, col2_i32, col1_i32, col0_i32}`:
  - `oc = out_offset + core_id + 4 * col` (`col = 0..3`).
- **AXI4-Lite Host Write Rule (`0x8000` window):** Simulation `$readmemh` loads 512-bit lines directly, whereas AXI transfers **four `128`-bit quarter beats per row** (`bias_wr_addr = {row[4:0], quarter[1:0]}`). Host drivers must slice each 512-bit line into `4` little-endian `128`-bit beats (`q0 = bits[127:0]` through `q3 = bits[511:384]`).

### 3.5 Quantization & Hardware Dyadic Requantization Math
Every layer quantizes FP32 weights/biases from `pnet.pt` offline in `build_cascade_4hex.py`:

$$\text{s\_w} = \frac{\max(|W_{\text{fp32}}|)}{127.0}, \qquad W_{q} = \text{clip}\!\left(\text{round}\!\left(\frac{W_{\text{fp32}}}{\text{s\_w}}\right), -127, 127\right) \in \text{INT8}$$

$$B_q = \text{round}\!\left(\frac{B_{\text{fp32}}}{s_{\text{prev}} \cdot s_w}\right) \in \text{INT32}, \qquad M_0 = \text{round}\!\left(\frac{s_{\text{prev}} \cdot s_w}{s_{\text{out}}} \cdot 2^{19}\right)$$

Inside FPGA silicon, the accumulator outputs exact rounded fixed-point scaling with **zero floating point**:

$$\text{out}_{\text{int8}} = \text{clip}\!\left(\left\lfloor \frac{\text{acc}_{\text{int32}} \cdot M_0 + 2^{18}}{2^{19}} \right\rfloor,\ -128,\ 127\right) \quad (\text{ReLU clamps } < 0 \text{ to } 0\text{ when enabled})$$

---

## 4. Instruction-by-Instruction Hardware Execution Flow (`prog_cascade.hex`)

1. **Dispatcher (`PC 0..5`):**
   - `MASK_SET 0xFFFF`, `SET_PRECISION 0` (INT8), `LOAD r0, 2047`, `MOVI r1, 1`, `CMP r2, r0, r1`, `BRANCH stage2_rgb2gray`.
   - With `Bank_0[2047] == 0`, execution falls through into `stage1_pnet` (`PC 6`).
2. **Layer 0 — `conv1` + Fused `2x2` Streaming MaxPool (`PC 6..30`, `Bank 0 -> Bank 1`):**
   - `QUANT_CONFIG 1256, 19, relu`.
   - `CONV_CONFIG stride=1 pad=0 in=12 out=10 quarters=1 mode=3x3 m4=1`: **M4 mode** schedules `4` consecutive raster output pixels per tile across the `4` PE rows inside each core (`10×10 = 100` outputs → `25` tile iterations, `9` k-steps each).
   - `POOL_CONFIG w=10 enable=1 base=0 mode=2x2`: As Conv1 drains `10×10×10` activations onto the write bus, `streaming_line_buffer.v` + `hardware_maxpool2d.v` pool `2×2` stride-`2` windows **in flight with 0 extra latency cycles**, writing `5×5×10` (`25` rows, `lanes 0..9`) directly into `Bank 1`.
   - `SYS_DRAIN 2046, toggle`: Flips `act_bank_state` (`Bank 1` becomes READ, `Bank 0` becomes WRITE).
3. **Layer 1 — `conv2` (`PC 31..53`, `Bank 1 -> Bank 0`):**
   - Disables pooling (`POOL_CONFIG w=10 enable=0`).
   - `QUANT_CONFIG 6694, 19, relu`, `CONV_CONFIG in=5 out=3 quarters=4 mode=3x3 m4=1`.
   - `3×3 = 9` output pixels in M4 mode = `ceil(9/4) = 3` tile loops (`pix_valid` masks unused 4th row on the 3rd tile). Each tile walks `3×3 × 4 quarters = 36` k-steps (`weights 36..179`), draining `9` rows (`3×3×16`) into `Bank 0` before toggling back (`Bank 0` = READ, `Bank 1` = WRITE).
4. **Layer 2 — `conv3` (`PC 54..86`, `Bank 0 -> Bank 1`, 2 passes):**
   - `QUANT_CONFIG 3458, 19, relu`, `CONV_CONFIG in=3 out=1 quarters=4 mode=3x3` (`m4=0` because output is `1×1`).
   - **Pass 0:** reads weights `180..323` (`36` k-steps), bias `2`, drains channels `0..15` to `Bank 1[0]`.
   - **Pass 1:** reads weights `324..467` (`36` k-steps), bias `3`, drains channels `16..31` to `Bank 1[1]`.
   - `SYS_DRAIN 2046, toggle`: sets `Bank 1` as READ (`Bank 0` becomes WRITE).
5. **Layer 3 — Head 1 `conv4_1` Classifier (`PC 87..104`, `Bank 1 -> Bank 0[0]`, No Toggle):**
   - `QUANT_CONFIG 2946, 19` (linear, no ReLU), `CONV_CONFIG in=1 out=1 quarters=4 mode=1x1` (`1×1` pointwise over `32` channels = `8` k-steps across `2` rows of `16` channels).
   - `SYS_DRAIN 0, agu`: writes `[non_face_i8, face_i8]` into physical **`Bank 0[0]`** without toggling banks!
6. **Layer 4 — Head 2 `conv4_2` BBox Regressor (`PC 105..123`, `Bank 1 -> Bank 0[1]`, Halt):**
   - `QUANT_CONFIG 4712, 19`, `8` k-steps over weights `500..531`, bias `5`.
   - `SYS_DRAIN 0, agu, publish` writes `[dx1_i8, dy1_i8, dx2_i8, dy2_i8]` into physical **`Bank 0[1]`** (`r1 = 1` output offset), then executes `HALT`.

---

## 5. Pyramid Scan, Bounding-Box Math & Stage-2 Handoff

1. **Multi-Scale Pyramid Generation:**  
   Because P-Net's receptive field is fixed at `12×12`, scanning a `64×64` frame at multiple downscaled sizes detects faces regardless of size:
   - Each scale `N` (`grid = (N - 10) / 2`, stride `2` pixels) evaluates `grid²` patches sequentially:
     - **`11` scales** (`[64,45,32,24,20,18,16,15,14,13,12]`): `1,004` patches
     - **`7` scales** (`[24,20,18,16,14,13,12]`): `113` patches
     - **`5` scales** (`[45,32,20,14,12]` — default RTL & notebook accuracy mode): `289 + 121 + 25 + 4 + 1 = 440` patches
     - **`3` scales** (`[20,14,12]` — fast live USB webcam mode): `25 + 4 + 1 = 30` patches
2. **Reading & Scoring Head 1 / Head 2 from FPGA (`Bank 0` rows `0` & `1`):**
   - `nf_i = s8(Bank_0[0][7:0])`, `fa_i = s8(Bank_0[0][15:8])`
   - $\text{margin} = (\text{fa\_i} - \text{nf\_i}) \times 0.08$, $\quad P(\text{face}) = \frac{1}{1 + e^{-\text{margin}}}$
   - `dx1, dy1, dx2, dy2 = s8(Bank_0[1][byte 0..3]) * 0.015625`
3. **Mapping Back to `64×64` Square ROI:**  
   Let `pyr_f = 64.0 / best_scale` for the patch with highest `margin` at `(best_gy, best_gx)`:
   - `x1 = floor((best_gx * 2 + dx1 * 12) * pyr_f)`
   - `y1 = floor((best_gy * 2 + dy1 * 12) * pyr_f)`
   - `x2 = floor((best_gx * 2 + 12 + dx2 * 12) * pyr_f)`
   - `y2 = floor((best_gy * 2 + 12 + dy2 * 12) * pyr_f)`
   - Square around center `(cx, cy)`: `side = clamp(max(x2 - x1, y2 - y1), 12, 64)`, then clamp `[x1, y1]` inside `[0, 64 - side]`.
4. **Stage-2 Crop & Handoff to `Face-CNN` (`Bank_A[2047] = 1`):**
   - Nearest-center resample of the `side × side` ROI into `28 × 28` RGB.
   - Right-shifted by 1 (`c_i8 = rv >> 1` ∈ `[0, 127]`) so positive RGB fits signed INT8 without wrapping negative!
   - Staged into `Bank 0[0..783]` with `Bank_0[2047] = {16{8'd1}}`.
   - FPGA branches to `stage2_rgb2gray`, runs `1x1` conv with `[38, 75, 14] >> 7` (Rec.601 luminance using **0 extra LUTs** inside the systolic array!), then runs Face-CNN Layers `6..10` autonomously.

---

## 6. Design Alternatives Considered & Why We Chose This Architecture

| Decision Point | Alternatives Considered | Why This Architecture Was Chosen |
| :--- | :--- | :--- |
| **1. `12×12` Patch-by-Patch Pyramid vs. Full `64×64` Unchunked FCN on FPGA** | Run `conv1` directly over the entire `64×64` image inside Bank `0`. | `shared_activation_ram.v` holds `2,048` rows per physical bank (`32 KiB`). A `64×64` frame requires `4,096` rows (`2×` overflow), and `conv1` output (`62×62 = 3,844`) overflows too. Scanning `12×12` patches uses only `144 / 2,048` rows (`7%`), preserves exact MTCNN `12×12` receptive field across scales, and works with zero RTL memory bloat. |
| **2. Real FPGA Execution vs. Software Golden (`pnet_golden.hex` / `tb_v3_pnet_roi.v`)** | Pre-compute MTCNN outputs on host (`gen_pnet_golden.py`) and only verify ROI + Face-CNN on FPGA. | Only useful as an offline reference sanity check; rejected for deployment because P-Net compute itself wasn't accelerated on the systolic array. The unified `prog_cascade.hex` actually runs `conv1..conv4_2` on the 4-core PL fabric. |
| **3. Unified 4-Hex BRAM Image (`prog_cascade.hex`) vs. Separate P-Net & Face-CNN Hex Sets (`prog_pnet_v3.hex`)** | Load `prog_pnet_v3.hex` + P-Net weights to detect faces, then reload `prog_face_cnn_v3_m4.hex` + Face-CNN weights over AXI. | Combined footprint (`265 / 2,048` instructions, `769 / 1,024` weight rows, `12 / 32` bias rows) fits simultaneously inside BRAM. Using `Bank_A[2047]` as a 1-instruction dispatcher eliminates thousands of runtime AXI weight/program reloads per frame. |
| **4. P-Net Only (2 Heads) vs. Full 3-Stage MTCNN (P-Net + R-Net + O-Net Landmarks)** | Add R-Net + O-Net to refine boxes and align 5 facial landmarks (eyes, nose, mouth). | R-Net/O-Net weights would exceed the `1,024`-row BRAM limit and require DDR weight streaming, and Face-CNN takes centered square `28×28` grayscale crops directly without requiring 5-point affine eye-alignment. P-Net alone with multi-scale pyramid regression already extracts clean face crops within `532` weight rows. |
| **5. `pixel - 128` (P-Net Input) vs. `pixel >> 1` (Stage-2 Input)** | Use one shared input scaling convention for both models. | Official `pnet.pt` was trained on zero-mean `[-1, 1]` pixels (`(img - 128)/128`), whereas `Face-CNN` was trained on unsigned `[0, 1]` pixels (`img/255`). Splitting scaling cleanly at `Bank_A[2047]` gives bit-exact math for both models without retraining either network. |
| **6. Strictly Sequential Python Loop vs. Multiprocessing/Threaded Patch Dispatch** | Spawn Python threads/processes to submit patches concurrently. | There is only **one** physical `protensv_axi_wrapper_0` AXI peripheral owning Bank `0`/`1`. Parallel submissions would collide and corrupt Activation RAM. Sequential dispatch guarantees deterministic, race-free hardware state (`5` scales = `440` patches for accuracy, `3` scales = `30` patches for higher live webcam FPS). |
