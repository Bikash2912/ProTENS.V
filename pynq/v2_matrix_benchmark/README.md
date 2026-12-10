# ProTENS-V V2.0: Hierarchical GEMM Suite & Auto-Dispatcher

This package unifies **4 structured benchmark modes** + **Mode 5 (Smart Auto-Dispatcher)** capable of running **arbitrary matrix sizes** (from $3\times3$ up to $1000\times1000$+) from live typed inputs, `.txt` files, or `.hex` files — with **zero assembler/compiler dependency on the PYNQ-Z2 board**.

---

## 📁 Directory Structure

```
v2_matrix_benchmark/
├── auto_gemm_dispatcher.py         # Hierarchical Master Controller (Modes 1-5)
├── gemm_engine.py                  # Base AXI GEMM Hardware Driver
├── run_auto_gemm.py                # CLI Auto-GEMM runner (--a / --b or --size M K N)
├── protensv_gemm_suite.ipynb       # Interactive Jupyter UI + Live Mode + Heatmaps
│
├── benchmark_mode1_square.py       # Standalone Mode 1 (64x64x64)
├── benchmark_mode2_rectangular.py  # Standalone Mode 2A & 2B
├── benchmark_mode3_input_chunk.py  # Standalone Mode 3 (256x64x64)
├── benchmark_mode4_tiled_ddr.py    # Standalone Mode 4 (256x256x256)
│
├── kernels/                        # 64 Pre-Compiled Kernels (K=4..256 .asm & .hex)
├── mode1_square_64x64/             # Mode 1 pre-compiled hex & text matrices
├── mode2a_rect_128x32x64/          # Mode 2A pre-compiled hex & text matrices
├── mode2b_rect_32x128x32/          # Mode 2B pre-compiled hex & text matrices
├── mode3_chunk_256x64/             # Mode 3 streamed chunk hex & text matrices
└── mode4_blocked_256x256/          # Mode 4 large DDR3 matrix texts & block kernel
```

---

## 🤖 How Auto-Dispatch Chooses Modes Automatically

When you submit arbitrary matrices $A_{(M \times K)}$ and $B_{(K \times N)}$:
1. Measures $M$, $K$, and $N$ (validates $K_A = K_B$).
2. Checks against on-chip BRAM limits ($K_{\text{pad}} \le 256$ and $\lceil N/8 \rceil \cdot K_{\text{pad}} \le 1024$):
   - **Mode 1**: Native Square ($M = N = K \le 64$)
   - **Mode 2**: Native Rectangular ($M \le 128$ and full $B$ fits on-chip)
   - **Mode 3**: Input Chunking / Streamed $A$ ($M > 128$ and full $B$ fits on-chip, e.g., $1000 \times 64$)
   - **Mode 4**: 2D Blocked DDR3 Hierarchical ($K > 256$ or Weight BRAM exceeded, e.g., $1000 \times 1000$)
3. Automatically loads the exact pre-compiled `kernels/program_k{tile_K}.hex`, handles padding & **Auto-Quantization Shift** (if sub-tile products $> 127$), streams in weight-stationary `(k -> j -> i)` loop order, unpads output, and exports all artifacts (`program.asm`, `program.hex`, `hw_result_c.txt`, `dispatch_report.json`) into `auto_last_run/`.

---

## 📤 Manual Upload & Execution on PYNQ-Z2 (`http://192.168.2.99:9090`)

1. Upload `v2_matrix_benchmark.zip` into `/home/xilinx/jupyter_notebooks/protensv/` (next to `protensv.bit`, `protensv.hwh`, `protensv_driver.py`).
2. In Jupyter Terminal:
   ```bash
   cd /home/xilinx/jupyter_notebooks/protensv
   unzip -o v2_matrix_benchmark.zip
   cd v2_matrix_benchmark
   ```
3. Launch **`protensv_gemm_suite.ipynb`** and use **Cell 2 (Live Interactive Console)** to:
   - **Tab 1**: Type or paste live matrices of any size
   - **Tab 2**: Upload `.txt` or `.hex` files directly
   - **Tab 3**: Test presets up to **$1000 \times 1000$** with live progress bar!
4. Or run via Terminal:
   ```bash
   python3 run_auto_gemm.py --size 12 20 10
   python3 run_auto_gemm.py --a my_a.txt --b my_b.hex
   python3 run_auto_gemm.py --size 1000 1000 1000
   ```
