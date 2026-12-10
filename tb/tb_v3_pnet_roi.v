`timescale 1ns / 1ps
// ==============================================================================
// tb_v3_pnet_roi.v  --  P-Net ROI extraction testbench (standalone, no DUT)
//
//  * Loads cascade.hex (64x64 RGB, 4096 words) and pnet_golden.hex (27x27 grid
//    of {logit margin, dx1, dy1, dx2, dy2}; made by scripts/gen_pnet_golden.py).
//  * Scans the 27x27 grid, takes the arg-max of the face margin, decodes the box
//    from the REAL Head-2 outputs, squares/clamps it, resamples to 28x28 and
//    applies Gray = (77R+150G+29B)>>8.
//  * Writes pnet_extracted_roi_{rgb.hex,gray.hex,rgb.ppm,gray.pgm} (+ _gray_i8.hex).
//  * Nothing is hardcoded: no fixed cell, no fixed probability, no fixed crop,
//    no fixed verdict.  All variables are initialised -> no 'X' from t = 0.
//
//  This TB does NOT exercise the RTL.  It is the software-golden ROI step that
//  tb_v3_cascade_pipeline.v reuses (same block) before driving the Face-CNN RTL.
//
//  Options (xsim:  xsim <snapshot> -testplusarg NAME=value ; or Tcl: set via
//  -testplusarg in launch_simulation -xsim_args):
//    +PKG=<dir>  +OUT=<dir>   +USE_SPEC_BOX   +ROI_MANUAL +ROI_X=4 +ROI_Y=0 +ROI_S=60
// ==============================================================================
module tb_v3_pnet_roi;

    reg clk   = 1'b0;
    reg reset = 1'b1;
    reg start = 1'b0;
    always #5 clk = ~clk;                       // 100 MHz

    task tick; begin @(posedge clk); #1; end endtask

    // =========================================================================
    // SHARED ROI BLOCK  (identical text in tb_v3_pnet_roi.v and
    // tb_v3_cascade_pipeline.v).  Stage 1 = P-Net golden (pnet_golden.hex,
    // made by scripts/gen_pnet_golden.py), Stage 2 = 0-LUT gray model.
    // EVERY variable is initialised at declaration -> no red 'X' at t = 0.
    // =========================================================================
    // ---- paths: override with  +PKG=<dir>  +OUT=<dir>  (forward slashes) ----
    reg [8*256-1:0] pkg_dir = "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0";
    reg [8*256-1:0] out_dir = "C:/Users/bikas/Downloads/temp";
    reg [8*300-1:0] fname   = 0;

    // ---- stimulus --------------------------------------------------------
    reg [31:0] frame_64x64  [0:4095];   // {R,G,B,8'h00}
    reg [79:0] pnet_golden  [0:728];    // {margin,dx1,dy1,dx2,dy2} Q8.8 signed
    reg [127:0] pnet_pyr    [0:15];     // {n,gy,gx,margin,dx1,dy1,dx2,dy2}, n = 0 -> unused
    integer pyr_i = 0, best_scale = 64; // best_scale = resized image side of the winner
    real    pyr_f = 1.0;                // 64 / best_scale
    reg [23:0] roi_rgb_28x28   [0:783];
    reg [7:0]  roi_gray_28x28  [0:783]; // full-range 8-bit gray  (files / PGM)
    reg [7:0]  roi_gray_hw     [0:783]; // int8-scaled gray 0..127 -> Face-CNN input

    // ---- P-Net scan / decode state (module-level => visible in waveform) --
    integer roi_mode        = 0;   // 0 = pyramid argmax (default), 1 = spec box (4,14), 2 = manual, 3 = single scale 1
    integer gx              = 0;
    integer gy              = 0;
    integer best_gx         = 0;
    integer best_gy         = 0;
    integer cell_idx        = 0;
    integer n_face_cells    = 0;   // cells with margin > 0 (prob > 0.5)
    integer margin_q88      = 0;
    integer best_margin_q88 = -32768;
    real    best_face_prob  = 0.0;
    real    reg_dx1 = 0.0;
    real    reg_dy1 = 0.0;
    real    reg_dx2 = 0.0;
    real    reg_dy2 = 0.0;
    integer raw_x1 = 0;
    integer raw_y1 = 0;
    integer raw_x2 = 0;
    integer raw_y2 = 0;
    integer roi_x1 = 0;            // final SQUARE crop, 64x64 frame coordinates
    integer roi_y1 = 0;
    integer roi_x2 = 0;
    integer roi_y2 = 0;
    integer roi_w  = 0;
    integer roi_h  = 0;
    integer man_x  = 4;            // +ROI_X= +ROI_Y= +ROI_S=  (roi_mode 2)
    integer man_y  = 0;
    integer man_s  = 60;
    integer roi_clamped = 0;       // 1 if the decoded box had to be clamped
    reg [79:0] gword = 80'd0;

    // ---- resample / convert scratch ---------------------------------------
    integer r_idx = 0, px_x = 0, px_y = 0, src_x = 0, src_y = 0, src_idx = 0;
    integer r_val = 0, g_val = 0, b_val = 0, gray_full = 0, gray_hw = 0;
    integer side = 0, cx = 0, cy = 0;
    integer file_rgb_hex = 0, file_gray_hex = 0, file_rgb_ppm = 0, file_gray_pgm = 0, file_gray_i8 = 0;
    integer init_i = 0;

    task roi_init_all;   // called at t = 0 from the main initial block
        begin
            for (init_i = 0; init_i < 784; init_i = init_i + 1) begin
                roi_rgb_28x28[init_i]  = 24'd0;
                roi_gray_28x28[init_i] = 8'd0;
                roi_gray_hw[init_i]    = 8'd0;
            end
            for (init_i = 0; init_i < 4096; init_i = init_i + 1) frame_64x64[init_i] = 32'd0;
            for (init_i = 0; init_i < 729;  init_i = init_i + 1) pnet_golden[init_i] = 80'd0;
            for (init_i = 0; init_i < 16;   init_i = init_i + 1) pnet_pyr[init_i] = 128'd0;
            if (!$value$plusargs("PKG=%s", pkg_dir)) pkg_dir = pkg_dir;
            if (!$value$plusargs("OUT=%s", out_dir)) out_dir = out_dir;
            if ($test$plusargs("SINGLE_SCALE")) roi_mode = 3;
            if ($test$plusargs("USE_SPEC_BOX")) roi_mode = 1;
            if ($test$plusargs("ROI_MANUAL"))   roi_mode = 2;
            if (!$value$plusargs("ROI_X=%d", man_x)) man_x = man_x;
            if (!$value$plusargs("ROI_Y=%d", man_y)) man_y = man_y;
            if (!$value$plusargs("ROI_S=%d", man_s)) man_s = man_s;
        end
    endtask

    task roi_load_stimulus;
        begin
            $sformat(fname, "%0s/hex_packages/cascade.hex", pkg_dir);
            $readmemh(fname, frame_64x64);
            $sformat(fname, "%0s/hex_packages/pnet_golden.hex", pkg_dir);
            $readmemh(fname, pnet_golden);
            $sformat(fname, "%0s/hex_packages/pnet_pyramid.hex", pkg_dir);
            $readmemh(fname, pnet_pyr, 0, 10);
            // memories are zero-initialised, so test for all-zero rather than for X
            if (frame_64x64[0] === 32'd0 && frame_64x64[2048] === 32'd0) $display("[ERROR] cascade.hex looks empty (check +PKG=)");
            if (pnet_golden[0] === 80'd0 && pnet_golden[364] === 80'd0)  $display("[ERROR] pnet_golden.hex looks empty - run scripts/gen_pnet_golden.py");
            if (pnet_pyr[0] === 128'd0) $display("[ERROR] pnet_pyramid.hex looks empty - run scripts/gen_pnet_golden.py");
        end
    endtask

    // ---- STAGE 1: 27x27 grid scan (argmax of face-logit margin) + decode ---
    task pnet_scan_and_decode;
        real fx1, fy1, fx2, fy2;
        begin
            best_margin_q88 = -32768; n_face_cells = 0; roi_clamped = 0;
            for (gy = 0; gy < 27; gy = gy + 1) begin
                for (gx = 0; gx < 27; gx = gx + 1) begin
                    cell_idx   = gy * 27 + gx;
                    gword      = pnet_golden[cell_idx];
                    margin_q88 = $signed(gword[79:64]);
                    if (margin_q88 > 0) n_face_cells = n_face_cells + 1;
                    if (margin_q88 > best_margin_q88) begin     // first max wins on ties
                        best_margin_q88 = margin_q88;
                        best_gx = gx;
                        best_gy = gy;
                    end
                end
            end
            if (roi_mode == 1) begin best_gx = 14; best_gy = 4; end   // spec cell
            gword          = pnet_golden[best_gy * 27 + best_gx];
            best_scale = 64;
            if (roi_mode == 0) begin                                   // best cell over all scales
                best_margin_q88 = -32769;
                for (pyr_i = 0; pyr_i < 11; pyr_i = pyr_i + 1)
                    if (pnet_pyr[pyr_i][127:112] != 16'd0 && $signed(pnet_pyr[pyr_i][79:64]) > best_margin_q88) begin
                        best_margin_q88 = $signed(pnet_pyr[pyr_i][79:64]);
                        best_scale = pnet_pyr[pyr_i][127:112];
                        best_gy    = pnet_pyr[pyr_i][111:96];
                        best_gx    = pnet_pyr[pyr_i][95:80];
                        gword      = pnet_pyr[pyr_i][79:0];
                    end
            end
            pyr_f = 64.0 / best_scale;
            best_face_prob = 1.0 / (1.0 + $exp(-($signed(gword[79:64]) / 256.0)));
            if (roi_mode == 1) begin                                   // offsets quoted in the task spec
                reg_dx1 = -0.016; reg_dy1 = -0.042; reg_dx2 = -0.083; reg_dy2 = 0.000;
            end else begin                                             // real Head-2 outputs
                reg_dx1 = $signed(gword[63:48]) / 256.0;
                reg_dy1 = $signed(gword[47:32]) / 256.0;
                reg_dx2 = $signed(gword[31:16]) / 256.0;
                reg_dy2 = $signed(gword[15:0])  / 256.0;
            end
            // cell -> frame coords (stride 2, 12x12 receptive field), MTCNN decode
            raw_x1 = $rtoi(best_gx * 2 * pyr_f);
            raw_y1 = $rtoi(best_gy * 2 * pyr_f);
            raw_x2 = $rtoi((best_gx * 2 + 12) * pyr_f);
            raw_y2 = $rtoi((best_gy * 2 + 12) * pyr_f);
            fx1 = (best_gx * 2      + reg_dx1 * 12.0) * pyr_f;   fy1 = (best_gy * 2      + reg_dy1 * 12.0) * pyr_f;
            fx2 = (best_gx * 2 + 12 + reg_dx2 * 12.0) * pyr_f;   fy2 = (best_gy * 2 + 12 + reg_dy2 * 12.0) * pyr_f;
            roi_x1 = $rtoi($floor(fx1));     roi_y1 = $rtoi($floor(fy1));
            roi_x2 = $rtoi($floor(fx2));     roi_y2 = $rtoi($floor(fy2));
            if (roi_mode == 2) begin
                roi_x1 = man_x; roi_y1 = man_y; roi_x2 = man_x + man_s; roi_y2 = man_y + man_s;
            end
            // make it square (MTCNN "rerec"), clamp into the 64x64 frame
            roi_w = roi_x2 - roi_x1;  roi_h = roi_y2 - roi_y1;
            side  = (roi_w > roi_h) ? roi_w : roi_h;
            if (side < 12) side = 12;
            if (side > 64) begin side = 64; roi_clamped = 1; end
            cx = (roi_x1 + roi_x2) / 2;  cy = (roi_y1 + roi_y2) / 2;
            roi_x1 = cx - side / 2;      roi_y1 = cy - side / 2;
            if (roi_x1 < 0)         begin roi_x1 = 0;         roi_clamped = 1; end
            if (roi_y1 < 0)         begin roi_y1 = 0;         roi_clamped = 1; end
            if (roi_x1 + side > 64) begin roi_x1 = 64 - side; roi_clamped = 1; end
            if (roi_y1 + side > 64) begin roi_y1 = 64 - side; roi_clamped = 1; end
            roi_x2 = roi_x1 + side - 1;  roi_y2 = roi_y1 + side - 1;
            roi_w  = side;               roi_h  = side;
        end
    endtask

    // ---- STAGE 2: crop (nearest-neighbour -> 28x28) + 0-LUT RGB->Gray ------
    //   gray_full = (77R + 150G + 29B) >> 8             (0..255, for PGM/HEX files)
    //   gray_hw   = (77(R>>1) + 150(G>>1) + 29(B>>1))>>8 (0..127, int8-scaled; this is what
    //               the 1x1 systolic conv produces from int8 RGB and what the Face-CNN
    //               was fed in input_image*.hex).  All math is 32-bit `integer`; the old
    //               8-bit expression truncated the sum and always returned 0.
    task extract_roi_and_gray;
        begin
            for (px_y = 0; px_y < 28; px_y = px_y + 1) begin
                for (px_x = 0; px_x < 28; px_x = px_x + 1) begin
                    r_idx = px_y * 28 + px_x;
                    src_x = roi_x1 + (px_x * roi_w + roi_w / 2) / 28;
                    src_y = roi_y1 + (px_y * roi_h + roi_h / 2) / 28;
                    if (src_x > 63) src_x = 63;
                    if (src_y > 63) src_y = 63;
                    src_idx = src_y * 64 + src_x;
                    r_val = frame_64x64[src_idx][31:24];
                    g_val = frame_64x64[src_idx][23:16];
                    b_val = frame_64x64[src_idx][15:8];
                    gray_full = (77 * r_val + 150 * g_val + 29 * b_val) >> 8;
                    gray_hw   = (77 * (r_val >> 1) + 150 * (g_val >> 1) + 29 * (b_val >> 1)) >> 8;
                    roi_rgb_28x28[r_idx]  = {r_val[7:0], g_val[7:0], b_val[7:0]};
                    roi_gray_28x28[r_idx] = gray_full[7:0];
                    roi_gray_hw[r_idx]    = gray_hw[7:0];
                end
            end
        end
    endtask

    task roi_save_files;
        begin
            $sformat(fname, "%0s/pnet_extracted_roi_rgb.hex", out_dir);
            file_rgb_hex = $fopen(fname, "w");
            if (file_rgb_hex == 0) $display("[ERROR] cannot open %0s", fname);
            else begin
                for (r_idx = 0; r_idx < 784; r_idx = r_idx + 1) $fdisplay(file_rgb_hex, "%06h", roi_rgb_28x28[r_idx]);
                $fclose(file_rgb_hex); $display("         [SAVED] %0s", fname);
            end
            $sformat(fname, "%0s/pnet_extracted_roi_gray.hex", out_dir);
            file_gray_hex = $fopen(fname, "w");
            if (file_gray_hex == 0) $display("[ERROR] cannot open %0s", fname);
            else begin
                for (r_idx = 0; r_idx < 784; r_idx = r_idx + 1) $fdisplay(file_gray_hex, "%02h", roi_gray_28x28[r_idx]);
                $fclose(file_gray_hex); $display("         [SAVED] %0s", fname);
            end
            $sformat(fname, "%0s/pnet_extracted_roi_gray_i8.hex", out_dir);   // exactly what is staged for the Face-CNN
            file_gray_i8 = $fopen(fname, "w");
            if (file_gray_i8 == 0) $display("[ERROR] cannot open %0s", fname);
            else begin
                for (r_idx = 0; r_idx < 784; r_idx = r_idx + 1) $fdisplay(file_gray_i8, "%02h", roi_gray_hw[r_idx]);
                $fclose(file_gray_i8); $display("         [SAVED] %0s  (int8-scaled, Face-CNN input)", fname);
            end
            $sformat(fname, "%0s/pnet_extracted_roi_rgb.ppm", out_dir);
            file_rgb_ppm = $fopen(fname, "w");
            if (file_rgb_ppm == 0) $display("[ERROR] cannot open %0s", fname);
            else begin
                $fdisplay(file_rgb_ppm, "P3");  $fdisplay(file_rgb_ppm, "28 28");  $fdisplay(file_rgb_ppm, "255");
                for (r_idx = 0; r_idx < 784; r_idx = r_idx + 1)
                    $fdisplay(file_rgb_ppm, "%0d %0d %0d", roi_rgb_28x28[r_idx][23:16],
                              roi_rgb_28x28[r_idx][15:8], roi_rgb_28x28[r_idx][7:0]);
                $fclose(file_rgb_ppm); $display("         [SAVED] %0s", fname);
            end
            $sformat(fname, "%0s/pnet_extracted_roi_gray.pgm", out_dir);
            file_gray_pgm = $fopen(fname, "w");
            if (file_gray_pgm == 0) $display("[ERROR] cannot open %0s", fname);
            else begin
                $fdisplay(file_gray_pgm, "P2");  $fdisplay(file_gray_pgm, "28 28");  $fdisplay(file_gray_pgm, "255");
                for (r_idx = 0; r_idx < 784; r_idx = r_idx + 1) $fdisplay(file_gray_pgm, "%0d", roi_gray_28x28[r_idx]);
                $fclose(file_gray_pgm); $display("         [SAVED] %0s", fname);
            end
        end
    endtask

    task roi_report;
        begin
            $display("--------------------------------------------------------------------------------");
            $display("  ROI mode                    : %0s", (roi_mode == 0) ? "0 = P-Net golden argmax over image pyramid" :
                                                              (roi_mode == 3) ? "3 = P-Net golden argmax, scale 1 only (+SINGLE_SCALE)" :
                                                              (roi_mode == 1) ? "1 = spec box: cell (4,14) + task-spec offsets" :
                                                                                "2 = manual box (+ROI_X/+ROI_Y/+ROI_S)");
            $display("  Cells with face prob > 0.5  : %0d / 729 at scale 1", n_face_cells);
            $display("  Winning pyramid scale       : %0dx%0d (window = %0.1f frame pixels)", best_scale, best_scale, 12.0 * pyr_f);
            $display("  Winning cell                : (Grid_Y=%0d, Grid_X=%0d)  margin=%0.3f  P(face)=%0.4f%%",
                     best_gy, best_gx, $signed(gword[79:64]) / 256.0, best_face_prob * 100.0);
            $display("  Head-2 offsets used         : dx1=%0.3f dy1=%0.3f dx2=%0.3f dy2=%0.3f", reg_dx1, reg_dy1, reg_dx2, reg_dy2);
            $display("  Raw window (frame coords)   : [%0d,%0d]-[%0d,%0d]", raw_x1, raw_y1, raw_x2, raw_y2);
            $display("  Final square crop (64x64)   : [X1=%0d Y1=%0d X2=%0d Y2=%0d] %0dx%0d%0s", roi_x1, roi_y1, roi_x2, roi_y2,
                     roi_w, roi_h, roi_clamped ? "  (CLAMPED to frame)" : "");
            if (n_face_cells > 600)
                $display("  [WARN] >82%% of cells fire: a 12x12 window on a frame that is ~all face is not discriminative; use an image pyramid.");
            if (roi_clamped)
                $display("  [WARN] decoded box was clamped to the 64x64 frame.");
            $display("--------------------------------------------------------------------------------");
        end
    endtask

    task ascii_preview;   // 28x28 gray as text, so the log shows what was cropped
        integer ay, ax, lv;
        reg [8*10-1:0] ramp;
        begin
            ramp = " .:-=+*#%@";
            for (ay = 0; ay < 28; ay = ay + 1) begin
                $write("    ");
                for (ax = 0; ax < 28; ax = ax + 1) begin
                    lv = (roi_gray_28x28[ay*28+ax] * 9) / 255;
                    $write("%c%c", ramp[8*(9-lv) +: 8], ramp[8*(9-lv) +: 8]);
                end
                $write("\n");
            end
        end
    endtask

    initial begin
        roi_init_all;                           // t = 0 : everything defined
        $display("********************************************************************************");
        $display("  PROTENS-V3.4M  P-NET ROI EXTRACTION TESTBENCH  (golden-driven, no RTL)");
        $display("********************************************************************************");
        reset = 1'b1; start = 1'b0;
        repeat (5) tick;
        reset = 1'b0;
        roi_load_stimulus;
        $display("[STEP 1] cascade.hex: px0=0x%08h px2048=0x%08h px4095=0x%08h", frame_64x64[0], frame_64x64[2048], frame_64x64[4095]);
        $display("[STEP 2] Scanning 27x27 grid, decoding Head-2 offsets ...");
        pnet_scan_and_decode;
        roi_report;
        $display("[STEP 3] Crop %0dx%0d -> 28x28, Gray = (77R+150G+29B)>>8", roi_w, roi_h);
        extract_roi_and_gray;
        ascii_preview;
        $display("[STEP 4] Saving files ...");
        roi_save_files;
        $display("  ROI export complete (%0d RGB words, %0d gray words).", 784, 784);
        repeat (10) tick;
        $finish;
    end
endmodule
