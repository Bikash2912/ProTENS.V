`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
`ifndef PKG_DIR
`define PKG_DIR "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0"
`endif

// ==============================================================================
// tb_v3_cascade_pipeline.v -- 4-Hex-Input Autonomous RTL Cascade Testbench
//
//   NO reference / golden .hex files are used anywhere.
//   Only 4 hex inputs drive the entire pipeline on real RTL (top.v):
//     1. PROGRAM_FILE         : hex_packages/prog_cascade.hex
//     2. CORE0..3_WEIGHT_FILE : hex_packages/weights_cascade_core0..3.hex
//     3. CORE0..3_BIAS_FILE   : hex_packages/bias_cascade_core0..3.hex
//     4. IMAGE_FILE           : hex_packages/cascade.hex  (or +IMG=<path>)
//
//   Execution Flow (All on RTL DUT):
//     STAGE 1 : P-Net runs on 12x12 pyramid patches from IMAGE_FILE (Bank_A[2047]=0)
//               TB reads Head 1 (Bank_0[0]) & Head 2 (Bank_0[1]) via host_act_rd_en
//               and selects the max-margin face detection + bounding box crop.
//     STAGE 2 : RGB->Gray 1x1 conv (Bank_A[2047]=1, 28x28x3 -> 28x28x1 on RTL)
//     STAGE 3 : 8-layer M4 Face-CNN runs back-to-back on RTL -> class_id_out
//
//   Optional plusargs: +IMG=<path>  +OUT=<dir>  +FULL_PYR  +ZERO_INPUT
// ==============================================================================
module tb_v3_cascade_pipeline #(
    parameter PROGRAM_FILE      = {`PKG_DIR, "/hex_packages/prog_cascade.hex"},
    parameter CORE0_WEIGHT_FILE = {`PKG_DIR, "/hex_packages/weights_cascade_core0.hex"},
    parameter CORE1_WEIGHT_FILE = {`PKG_DIR, "/hex_packages/weights_cascade_core1.hex"},
    parameter CORE2_WEIGHT_FILE = {`PKG_DIR, "/hex_packages/weights_cascade_core2.hex"},
    parameter CORE3_WEIGHT_FILE = {`PKG_DIR, "/hex_packages/weights_cascade_core3.hex"},
    parameter CORE0_BIAS_FILE   = {`PKG_DIR, "/hex_packages/bias_cascade_core0.hex"},
    parameter CORE1_BIAS_FILE   = {`PKG_DIR, "/hex_packages/bias_cascade_core1.hex"},
    parameter CORE2_BIAS_FILE   = {`PKG_DIR, "/hex_packages/bias_cascade_core2.hex"},
    parameter CORE3_BIAS_FILE   = {`PKG_DIR, "/hex_packages/bias_cascade_core3.hex"},
    parameter IMAGE_FILE        = {`PKG_DIR, "/hex_packages/cascade_test2.hex"}
);

    localparam real PNET_S_OUT_H1 = 0.08;
    localparam real PNET_S_OUT_H2 = 0.015625;

    reg clk   = 1'b0;
    reg reset = 1'b1;
    reg start = 1'b0;
    always #5 clk = ~clk;                       // 100 MHz
    task tick; begin @(posedge clk); #1; end endtask

    wire done;
    wire busy;
    wire load_ready;
    wire act_bank_state;
    wire pool_active;
    wire argmin_active;

    wire signed [31:0] result_out;
    wire [31:0]        class_id_out;
    wire [`NUM_CORES-1:0] core_done_bus;

    wire signed [7:0] class_logit_0, class_logit_1, class_logit_2, class_logit_3, class_logit_4;
    wire signed [7:0] class_logit_5, class_logit_6, class_logit_7, class_logit_8, class_logit_9;
    wire signed [31:0] winning_logit_out;

    // ---- Host Activation RAM Ports -----------------------------------------
    reg         host_act_wr_en   = 1'b0;
    reg  [11:0] host_act_wr_addr = 12'd0;
    reg [127:0] host_act_wr_data = 128'd0;
    reg  [15:0] host_act_wr_mask = 16'h0000;

    reg         host_act_rd_en   = 1'b0;
    reg  [11:0] host_act_rd_addr = 12'd0;
    wire [127:0] host_act_rd_data;

    // ---- Top-Level RTL DUT Instance (4 Hex Inputs) -------------------------
    top #(
        .PROGRAM_FILE(PROGRAM_FILE),
        .CORE0_WEIGHT_FILE(CORE0_WEIGHT_FILE),
        .CORE1_WEIGHT_FILE(CORE1_WEIGHT_FILE),
        .CORE2_WEIGHT_FILE(CORE2_WEIGHT_FILE),
        .CORE3_WEIGHT_FILE(CORE3_WEIGHT_FILE),
        .CORE0_BIAS_FILE(CORE0_BIAS_FILE),
        .CORE1_BIAS_FILE(CORE1_BIAS_FILE),
        .CORE2_BIAS_FILE(CORE2_BIAS_FILE),
        .CORE3_BIAS_FILE(CORE3_BIAS_FILE)
    ) dut (
        .clk(clk),
        .reset(reset),
        .start(start),
        .done(done),
        .busy(busy),

        .prog_wr_en(1'b0),
        .prog_wr_addr({`PROGRAM_ADDR_W{1'b0}}),
        .prog_wr_data(32'd0),

        .load_valid(1'b0),
        .load_core_sel(2'd0),
        .load_broadcast(1'b0),
        .load_target(2'd0),
        .load_addr({`TILE_ADDR_W{1'b0}}),
        .load_data(128'd0),
        .load_lane_en(16'd0),
        .load_ready(load_ready),

        .host_rd_en(1'b0),
        .host_rd_addr({`TILE_ADDR_W{1'b0}}),

        .bias_we_0(1'b0), .bias_wr_addr_0({`TILE_ADDR_W{1'b0}}), .bias_wdata_0(128'd0),
        .bias_we_1(1'b0), .bias_wr_addr_1({`TILE_ADDR_W{1'b0}}), .bias_wdata_1(128'd0),
        .bias_we_2(1'b0), .bias_wr_addr_2({`TILE_ADDR_W{1'b0}}), .bias_wdata_2(128'd0),
        .bias_we_3(1'b0), .bias_wr_addr_3({`TILE_ADDR_W{1'b0}}), .bias_wdata_3(128'd0),

        .host_act_wr_en(host_act_wr_en),
        .host_act_wr_addr(host_act_wr_addr),
        .host_act_wr_data(host_act_wr_data),
        .host_act_wr_mask(host_act_wr_mask),
        .host_act_rd_en(host_act_rd_en),
        .host_act_rd_addr(host_act_rd_addr),
        .host_act_rd_data(host_act_rd_data),

        .act_wide_mode(1'b1),
        .argmin_force(1'b0),
        .num_classes(4'd6),
        .host_bank_we(1'b0),
        .host_bank_val(1'b0),
        .act_bank_state(act_bank_state),
        .pool_active(pool_active),
        .argmin_active(argmin_active),

        .result_out(result_out),
        .class_id_out(class_id_out),
        .core_done_bus(core_done_bus),

        .class_logit_0(class_logit_0),
        .class_logit_1(class_logit_1),
        .class_logit_2(class_logit_2),
        .class_logit_3(class_logit_3),
        .class_logit_4(class_logit_4),
        .class_logit_5(class_logit_5),
        .class_logit_6(class_logit_6),
        .class_logit_7(class_logit_7),
        .class_logit_8(class_logit_8),
        .class_logit_9(class_logit_9),
        .winning_logit_out(winning_logit_out),

        .dbg_core_sel(2'd0),
        .dbg_thread_id_bus(),
        .dbg_tile_row()
    );

    // ---- Stimulus & Pyramid Working Buffers --------------------------------
    reg [8*256-1:0] img_path = IMAGE_FILE;
    reg [8*256-1:0] out_dir  = "C:/Users/bikas/Downloads/temp";
    reg [8*300-1:0] fname    = 0;

    reg [31:0] frame_64x64 [0:4095];    // {R,G,B,8'h00}
    reg [7:0]  pyr_r [0:4095];
    reg [7:0]  pyr_g [0:4095];
    reg [7:0]  pyr_b [0:4095];

    integer scales [0:10];
    integer num_scales = 7;

    reg [23:0] roi_rgb_28x28  [0:783];
    reg [7:0]  roi_gray_28x28 [0:783];

    // ---- Cycle counter & watchdog ------------------------------------------
    integer total_cycles = 0;
    integer stage1_cycles = 0;
    integer stage23_cycles = 0;
    always @(posedge clk) if (busy === 1'b1) total_cycles <= total_cycles + 1;

    initial begin
        #250000000;                     // 250 ms watchdog
        $display("[TIMEOUT] Simulation exceeded 250 ms - aborting.");
        $finish;
    end

    // ---- Helper: Host write a single 128-bit row to physical Bank 0 --------
    task host_write_bank0;
        input [10:0]  addr;
        input [127:0] data;
        begin
            @(posedge clk);
            host_act_wr_en   <= 1'b1;
            host_act_wr_addr <= {1'b0, addr};
            host_act_wr_data <= data;
            host_act_wr_mask <= 16'hFFFF;
        end
    endtask

    // ---- Helper: Area resize 64x64 -> NxN (matches gen_pnet_golden.py) -----
    task resize_frame_to_scale;
        input integer n;
        integer r, c, iy, ix, y_lo, y_hi, x_lo, x_hi;
        real f, wy, wx, k, w_sum, sum_r, sum_g, sum_b;
        real y0, y1, x0, x1;
        integer sidx, vr, vg, vb;
        begin
            f = 64.0 / n;
            for (r = 0; r < n; r = r + 1) begin
                y0 = r * f;
                y1 = (r + 1) * f;
                y_lo = $rtoi($floor(y0));
                y_hi = $rtoi($ceil(y1));
                if (y_hi > 64) y_hi = 64;
                for (c = 0; c < n; c = c + 1) begin
                    x0 = c * f;
                    x1 = (c + 1) * f;
                    x_lo = $rtoi($floor(x0));
                    x_hi = $rtoi($ceil(x1));
                    if (x_hi > 64) x_hi = 64;
                    sum_r = 0.0; sum_g = 0.0; sum_b = 0.0; w_sum = 0.0;
                    for (iy = y_lo; iy < y_hi; iy = iy + 1) begin
                        wy = ((iy + 1 < y1) ? (iy + 1.0) : y1) - ((iy > y0) ? (iy * 1.0) : y0);
                        for (ix = x_lo; ix < x_hi; ix = ix + 1) begin
                            wx = ((ix + 1 < x1) ? (ix + 1.0) : x1) - ((ix > x0) ? (ix * 1.0) : x0);
                            k = wy * wx;
                            sidx = iy * 64 + ix;
                            sum_r = sum_r + frame_64x64[sidx][31:24] * k;
                            sum_g = sum_g + frame_64x64[sidx][23:16] * k;
                            sum_b = sum_b + frame_64x64[sidx][15:8]  * k;
                            w_sum = w_sum + k;
                        end
                    end
                    vr = $rtoi(sum_r / w_sum + 0.5);
                    vg = $rtoi(sum_g / w_sum + 0.5);
                    vb = $rtoi(sum_b / w_sum + 0.5);
                    if (vr > 255) vr = 255; if (vg > 255) vg = 255; if (vb > 255) vb = 255;
                    pyr_r[r * n + c] = vr[7:0];
                    pyr_g[r * n + c] = vg[7:0];
                    pyr_b[r * n + c] = vb[7:0];
                end
            end
        end
    endtask

    // ---- Stage 1 P-Net RTL Pyramid Scanner ---------------------------------
    integer best_scale = 12, best_gy = 0, best_gx = 0, patches_run = 0;
    real    best_margin = -1000.0, best_prob = 0.0;
    real    best_dx1 = 0.0, best_dy1 = 0.0, best_dx2 = 0.0, best_dy2 = 0.0;
    integer roi_x1 = 0, roi_y1 = 0, roi_x2 = 63, roi_y2 = 63, roi_w = 64, roi_h = 64;
    integer roi_clamped = 0;

    task run_pnet_patch_rtl;
        input integer n;
        input integer gy;
        input integer gx;
        output real   margin_out;
        output real   dx1_out, dy1_out, dx2_out, dy2_out;
        integer py, px, idx, row_off;
        integer sr, sg, sb;
        reg [7:0] i8_r, i8_g, i8_b;
        reg [127:0] h1_row, h2_row;
        reg signed [7:0] q_dx1, q_dy1, q_dx2, q_dy2;
        integer nf_i, fa_i;
        integer cyc_guard;
        begin
            // Soft reset per patch preserves shared RAM contents while resetting FSM
            reset <= 1'b1; start <= 1'b0;
            repeat (4) tick;
            reset <= 1'b0;
            repeat (2) tick;

            row_off = 0;
            for (py = 0; py < 12; py = py + 1) begin
                for (px = 0; px < 12; px = px + 1) begin
                    idx = (gy * 2 + py) * n + (gx * 2 + px);
                    sr = pyr_r[idx] - 128; if (sr < -128) sr = -128; if (sr > 127) sr = 127;
                    sg = pyr_g[idx] - 128; if (sg < -128) sg = -128; if (sg > 127) sg = 127;
                    sb = pyr_b[idx] - 128; if (sb < -128) sb = -128; if (sb > 127) sb = 127;
                    i8_r = sr[7:0]; i8_g = sg[7:0]; i8_b = sb[7:0];
                    host_write_bank0(row_off[10:0], {104'd0, i8_b, i8_g, i8_r});
                    row_off = row_off + 1;
                end
            end
            // Bank_A[2047] = 0 -> Stage 1 P-Net microcode path
            host_write_bank0(11'd2047, 128'd0);
            @(posedge clk); host_act_wr_en <= 1'b0; host_act_wr_mask <= 16'h0000;
            repeat (2) tick;

            start <= 1'b1; tick; start <= 1'b0;
            cyc_guard = 0;
            while (!done && cyc_guard < 100000) begin tick; cyc_guard = cyc_guard + 1; end

            // Read P-Net outputs from Bank 0 row 0 (conv4_1) & row 1 (conv4_2)
            @(posedge clk); host_act_rd_en <= 1'b1; host_act_rd_addr <= 12'd0;
            @(posedge clk); host_act_rd_addr <= 12'd1; #1; h1_row = host_act_rd_data;
            @(posedge clk); host_act_rd_en <= 1'b0;    #1; h2_row = host_act_rd_data;

            nf_i = $signed(h1_row[7:0]);
            fa_i = $signed(h1_row[15:8]);
            q_dx1 = $signed(h2_row[7:0]);
            q_dy1 = $signed(h2_row[15:8]);
            q_dx2 = $signed(h2_row[23:16]);
            q_dy2 = $signed(h2_row[31:24]);

            margin_out = (fa_i - nf_i) * PNET_S_OUT_H1;
            dx1_out = q_dx1 * PNET_S_OUT_H2;
            dy1_out = q_dy1 * PNET_S_OUT_H2;
            dx2_out = q_dx2 * PNET_S_OUT_H2;
            dy2_out = q_dy2 * PNET_S_OUT_H2;
        end
    endtask

    task scan_pyramid_rtl;
        integer si, n, grid_h, gy, gx;
        real m, d1, d2, d3, d4, scale_best_m;
        integer s_gy, s_gx;
        real s_d1, s_d2, s_d3, s_d4, pyr_f, fx1, fy1, fx2, fy2;
        integer raw_x1, raw_y1, raw_x2, raw_y2, side, cx, cy;
        begin
            best_margin = -1000.0;
            patches_run = 0;
            for (si = 0; si < num_scales; si = si + 1) begin
                n = scales[si];
                grid_h = (n - 10) / 2;
                resize_frame_to_scale(n);
                scale_best_m = -1000.0; s_gy = 0; s_gx = 0;
                for (gy = 0; gy < grid_h; gy = gy + 1) begin
                    for (gx = 0; gx < grid_h; gx = gx + 1) begin
                        run_pnet_patch_rtl(n, gy, gx, m, d1, d2, d3, d4);
                        patches_run = patches_run + 1;
                        if (m > scale_best_m) begin
                            scale_best_m = m; s_gy = gy; s_gx = gx;
                            s_d1 = d1; s_d2 = d2; s_d3 = d3; s_d4 = d4;
                        end
                        if (m > best_margin) begin
                            best_margin = m; best_scale = n; best_gy = gy; best_gx = gx;
                            best_dx1 = d1; best_dy1 = d2; best_dx2 = d3; best_dy2 = d4;
                        end
                    end
                end
                $display("  [P-Net RTL] scale=%2dx%2d (%2d patches) best_cell=(%2d,%2d) margin=%0.3f",
                         n, n, grid_h * grid_h, s_gy, s_gx, scale_best_m);
                $fflush();
            end

            pyr_f = 64.0 / best_scale;
            best_prob = 1.0 / (1.0 + $exp(-best_margin));
            raw_x1 = $rtoi(best_gx * 2 * pyr_f);
            raw_y1 = $rtoi(best_gy * 2 * pyr_f);
            raw_x2 = $rtoi((best_gx * 2 + 12) * pyr_f);
            raw_y2 = $rtoi((best_gy * 2 + 12) * pyr_f);
            fx1 = (best_gx * 2      + best_dx1 * 12.0) * pyr_f;
            fy1 = (best_gy * 2      + best_dy1 * 12.0) * pyr_f;
            fx2 = (best_gx * 2 + 12 + best_dx2 * 12.0) * pyr_f;
            fy2 = (best_gy * 2 + 12 + best_dy2 * 12.0) * pyr_f;
            roi_x1 = $rtoi($floor(fx1)); roi_y1 = $rtoi($floor(fy1));
            roi_x2 = $rtoi($floor(fx2)); roi_y2 = $rtoi($floor(fy2));

            roi_w = roi_x2 - roi_x1; roi_h = roi_y2 - roi_y1;
            side = (roi_w > roi_h) ? roi_w : roi_h;
            if (side < 12) side = 12;
            if (side > 64) begin side = 64; roi_clamped = 1; end
            cx = (roi_x1 + roi_x2) / 2; cy = (roi_y1 + roi_y2) / 2;
            roi_x1 = cx - side / 2;     roi_y1 = cy - side / 2;
            roi_clamped = 0;
            if (roi_x1 < 0)         begin roi_x1 = 0;         roi_clamped = 1; end
            if (roi_y1 < 0)         begin roi_y1 = 0;         roi_clamped = 1; end
            if (roi_x1 + side > 64) begin roi_x1 = 64 - side; roi_clamped = 1; end
            if (roi_y1 + side > 64) begin roi_y1 = 64 - side; roi_clamped = 1; end
            roi_x2 = roi_x1 + side - 1; roi_y2 = roi_y1 + side - 1;
            roi_w  = side;              roi_h  = side;
            $display("--------------------------------------------------------------------------------");
            $display("  RTL Patches Evaluated       : %0d", patches_run);
            $display("  Winning Pyramid Scale       : %0dx%0d", best_scale, best_scale);
            $display("  Winning Cell                : (Grid_Y=%0d, Grid_X=%0d) margin=%0.3f P(face)=%0.4f%%",
                     best_gy, best_gx, best_margin, best_prob * 100.0);
            $display("  RTL Head-2 Offsets          : dx1=%0.3f dy1=%0.3f dx2=%0.3f dy2=%0.3f",
                     best_dx1, best_dy1, best_dx2, best_dy2);
            $display("  Final Square Crop (64x64)   : [X1=%0d Y1=%0d X2=%0d Y2=%0d] %0dx%0d%0s",
                     roi_x1, roi_y1, roi_x2, roi_y2, roi_w, roi_h, roi_clamped ? " (CLAMPED)" : "");
            $display("--------------------------------------------------------------------------------");
        end
    endtask

    // ---- Crop 64x64 -> 28x28 RGB + Stage into Bank 0 for RTL RGB2Gray+CNN --
    integer px_y, px_x, r_idx, src_x, src_y, src_idx, rv, gv, bv, gfull;
    integer f_rgb_hex, f_rgb_ppm, f_gray_pgm;
    reg zero_input = 1'b0;

    task crop_and_stage_rgb28;
        reg [7:0] r_i8, g_i8, b_i8;
        begin
            reset <= 1'b1; start <= 1'b0;
            repeat (6) tick;
            reset <= 1'b0;
            repeat (2) tick;

            for (px_y = 0; px_y < 28; px_y = px_y + 1) begin
                for (px_x = 0; px_x < 28; px_x = px_x + 1) begin
                    r_idx = px_y * 28 + px_x;
                    src_x = roi_x1 + (px_x * roi_w + roi_w / 2) / 28;
                    src_y = roi_y1 + (px_y * roi_h + roi_h / 2) / 28;
                    if (src_x > 63) src_x = 63;
                    if (src_y > 63) src_y = 63;
                    src_idx = src_y * 64 + src_x;
                    rv = frame_64x64[src_idx][31:24];
                    gv = frame_64x64[src_idx][23:16];
                    bv = frame_64x64[src_idx][15:8];
                    roi_rgb_28x28[r_idx]  = {rv[7:0], gv[7:0], bv[7:0]};
                    gfull = (77 * rv + 150 * gv + 29 * bv) >> 8;
                    roi_gray_28x28[r_idx] = gfull[7:0];

                    // INT8-safe RGB [0..127] fed directly into RTL Layer 5 (RGB2Gray 1x1 conv)
                    r_i8 = rv[7:1];
                    g_i8 = gv[7:1];
                    b_i8 = bv[7:1];
                    host_write_bank0(r_idx[10:0], zero_input ? 128'd0 : {104'd0, b_i8, g_i8, r_i8});
                end
            end
            // Bank_A[2047] = 1 (all lanes = 1) -> Stage 2 RGB2Gray + Stage 3 Face-CNN path
            host_write_bank0(11'd2047, {16{8'd1}});
            @(posedge clk); host_act_wr_en <= 1'b0; host_act_wr_mask <= 16'h0000;
            repeat (3) tick;

            $sformat(fname, "%0s/pnet_extracted_roi_rgb.hex", out_dir);
            f_rgb_hex = $fopen(fname, "w");
            if (f_rgb_hex) begin
                for (r_idx = 0; r_idx < 784; r_idx = r_idx + 1) $fdisplay(f_rgb_hex, "%06h", roi_rgb_28x28[r_idx]);
                $fclose(f_rgb_hex); $display("         [SAVED] %0s", fname);
            end
            $sformat(fname, "%0s/pnet_extracted_roi_rgb.ppm", out_dir);
            f_rgb_ppm = $fopen(fname, "w");
            if (f_rgb_ppm) begin
                $fdisplay(f_rgb_ppm, "P3"); $fdisplay(f_rgb_ppm, "28 28"); $fdisplay(f_rgb_ppm, "255");
                for (r_idx = 0; r_idx < 784; r_idx = r_idx + 1)
                    $fdisplay(f_rgb_ppm, "%0d %0d %0d", roi_rgb_28x28[r_idx][23:16], roi_rgb_28x28[r_idx][15:8], roi_rgb_28x28[r_idx][7:0]);
                $fclose(f_rgb_ppm); $display("         [SAVED] %0s", fname);
            end
            $sformat(fname, "%0s/pnet_extracted_roi_gray.pgm", out_dir);
            f_gray_pgm = $fopen(fname, "w");
            if (f_gray_pgm) begin
                $fdisplay(f_gray_pgm, "P2"); $fdisplay(f_gray_pgm, "28 28"); $fdisplay(f_gray_pgm, "255");
                for (r_idx = 0; r_idx < 784; r_idx = r_idx + 1) $fdisplay(f_gray_pgm, "%0d", roi_gray_28x28[r_idx]);
                $fclose(f_gray_pgm); $display("         [SAVED] %0s", fname);
            end
        end
    endtask

    // ---- Read & Print Final Results ----------------------------------------
    reg signed [7:0] lg [0:5];
    integer k = 0, hw_best = 0, hw_best_val = 0;
    task print_name; input integer id;
        begin
            case (id)
                0: $write("Subhransu Sekhar Mallick");
                1: $write("Raghunandan Swain       ");
                2: $write("Rashmita Karna          ");
                3: $write("Banoj Kumar Panda       ");
                4: $write("Sasmita Padhy           ");
                5: $write("Snigdha Rani Patra      ");
                default: $write("?                      ");
            endcase
        end
    endtask

    initial begin
        if (!$value$plusargs("IMG=%s", img_path)) img_path = IMAGE_FILE;
        if (!$value$plusargs("OUT=%s", out_dir))  out_dir  = "C:/Users/bikas/Downloads/temp";
        zero_input = $test$plusargs("ZERO_INPUT");
        if ($test$plusargs("FULL_PYR")) begin
            num_scales = 11;
            scales[0]=64; scales[1]=45; scales[2]=32; scales[3]=24; scales[4]=20;
            scales[5]=18; scales[6]=16; scales[7]=15; scales[8]=14; scales[9]=13; scales[10]=12;
        end else if ($test$plusargs("MED_PYR")) begin
            num_scales = 7;
            scales[0]=24; scales[1]=20; scales[2]=18; scales[3]=16; scales[4]=14; scales[5]=13; scales[6]=12;
        end else begin
            num_scales = 5;
            scales[0]=32; scales[1]=20; scales[2]=16; scales[3]=14; scales[4]=12;
        end

        for (k = 0; k < 4096; k = k + 1) frame_64x64[k] = 32'd0;
        $readmemh(img_path, frame_64x64);

        $display("********************************************************************************");
        $display("  PROTENS-V3.4M  4-HEX-INPUT RTL CASCADE VERIFICATION (ZERO GOLDEN REFS)");
        $display("  1. Program : %0s", PROGRAM_FILE);
        $display("  2. Weights : %0s .. core3", CORE0_WEIGHT_FILE);
        $display("  3. Biases  : %0s .. core3", CORE0_BIAS_FILE);
        $display("  4. Image   : %0s", img_path);
        $display("********************************************************************************");

        $display("[STAGE 1] Running P-Net across %0d pyramid scales directly on RTL DUT...", num_scales);
        scan_pyramid_rtl;
        stage1_cycles = total_cycles;

        $display("[STAGE 2] Cropping %0dx%0d -> 28x28 RGB & staging into Bank A (RTL RGB2Gray + Face-CNN)...", roi_w, roi_h);
        crop_and_stage_rgb28;

        $display("[STAGE 3] Launching RTL RGB->Gray (1x1 Conv) + 8-Layer M4 Face-CNN...");
        start <= 1'b1; tick; start <= 1'b0;
        wait (done === 1'b1);
        repeat (5) tick;
        stage23_cycles = total_cycles - stage1_cycles;

        lg[0] = class_logit_0; lg[1] = class_logit_1; lg[2] = class_logit_2;
        lg[3] = class_logit_3; lg[4] = class_logit_4; lg[5] = class_logit_5;
        hw_best = 0; hw_best_val = lg[0];
        for (k = 1; k < 6; k = k + 1) if (lg[k] > hw_best_val) begin hw_best = k; hw_best_val = lg[k]; end

        $display("================================================================================");
        $display("  Stage 1 P-Net RTL cycles     : %0d (%0d patches)", stage1_cycles, patches_run);
        $display("  Stage 2+3 RGB2Gray+CNN cycles: %0d (%0.3f ms @ 100 MHz)", stage23_cycles, stage23_cycles * 10.0 / 1.0e6);
        $display("--------------------------------------------------------------------------------");
        $display("  Logits read from DUT (class_logit_0..5):");
        for (k = 0; k < 6; k = k + 1) begin
            $write("    Class %0d  ", k); print_name(k);
            $write(" : %4d", lg[k]);
            if (k == hw_best) $write("   <-- arg-max of logits");
            $write("\n");
        end
        $display("--------------------------------------------------------------------------------");
        $display("  DUT class_id_out = %0d    DUT winning_logit_out = %0d", class_id_out, winning_logit_out);
        if (class_id_out == hw_best[3:0] && winning_logit_out == hw_best_val)
            $display("  [SELF-CHECK OK] DUT arg-max agrees with class logits.");
        else
            $display("  [SELF-CHECK MISMATCH] DUT class %0d (%0d) != argmax %0d (%0d)", class_id_out, winning_logit_out, hw_best, hw_best_val);
        $display("  PREDICTED IDENTITY: class %0d  (score %0d)", hw_best, hw_best_val);
        $display("================================================================================");
        $finish;
    end
endmodule
