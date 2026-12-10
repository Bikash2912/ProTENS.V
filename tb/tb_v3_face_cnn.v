`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
`ifndef PKG_DIR
`define PKG_DIR "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0"
`endif

// ============================================================================
// tb_v3_face_cnn.v - Autonomous Face-CNN Verification Testbench (V3.0)
// ProTENS-V V3 Systolic Neural Processing Unit (4 Cores, 2048-Row Wide RAM)
// Model: 8-Layer 6-Class Face-CNN (Autonomous On-Chip Execution)
//
// Testbench Scope:
//   - Pure stimulus and assertion checker (NO software emulation inside TB).
//   - Instantiates top.v (DUT) which executes all 8 layers autonomously on PL.
//   - Exercises all 7 real test subject cases:
//       • Test Case 1: Sasmita Padhy              -> Expected Class 4
//       • Test Case 2: Raghunandan Swain          -> Expected Class 1
//       • Test Case 3: Snigdha Rani Patra         -> Expected Class 5
//       • Test Case 4: Rashmita Karna             -> Expected Class 2
//       • Test Case 5: Banoj Kumar Panda          -> Expected Class 3
//       • Test Case 6: Subhransu Sekhar Mallick   -> Expected Class 0
//       • Test Case 7: Sasmita Padhy (Alternate)  -> Expected Class 4
// ============================================================================

`ifndef HEX_DIR
    `define HEX_DIR {`PKG_DIR, "/hex_packages"}
`endif

module tb_v3_face_cnn;

    // ---- Clock & Reset -----------------------------------------------------
    reg clk = 0;
    reg reset = 1;
    reg start = 0;

    always #5 clk = ~clk; // 100 MHz clock (10 ns period)
    task tick; begin @(posedge clk); #1; end endtask

    // ---- DUT Status & Output Signals ---------------------------------------
    wire done;
    wire busy;
    wire load_ready;
    wire signed [31:0] result_out;
    wire [31:0]        class_id_out;
    wire [`NUM_CORES-1:0] core_done_bus;

    wire signed [7:0]  class_logit_0;
    wire signed [7:0]  class_logit_1;
    wire signed [7:0]  class_logit_2;
    wire signed [7:0]  class_logit_3;
    wire signed [7:0]  class_logit_4;
    wire signed [7:0]  class_logit_5;
    wire signed [7:0]  class_logit_6;
    wire signed [7:0]  class_logit_7;
    wire signed [7:0]  class_logit_8;
    wire signed [7:0]  class_logit_9;
    wire signed [31:0] winning_logit_out;

    wire act_bank_state;
    wire pool_active;
    wire argmin_active;

    // ---- Host Write Signals for Activation RAM -----------------------------
    reg         host_act_wr_en = 0;
    reg  [11:0] host_act_wr_addr = 0;
    reg [127:0] host_act_wr_data = 0;
    reg  [15:0] host_act_wr_mask = 16'h0000;

    // ---- Top-Level DUT Instance --------------------------------------------
    top #(
        .PROGRAM_FILE({`HEX_DIR, "/prog_face_cnn_v3_m4.hex"}),
        .CORE0_WEIGHT_FILE({`HEX_DIR, "/weights_core0.hex"}),
        .CORE1_WEIGHT_FILE({`HEX_DIR, "/weights_core1.hex"}),
        .CORE2_WEIGHT_FILE({`HEX_DIR, "/weights_core2.hex"}),
        .CORE3_WEIGHT_FILE({`HEX_DIR, "/weights_core3.hex"}),
        .CORE0_BIAS_FILE({`HEX_DIR, "/bias_core0.hex"}),
        .CORE1_BIAS_FILE({`HEX_DIR, "/bias_core1.hex"}),
        .CORE2_BIAS_FILE({`HEX_DIR, "/bias_core2.hex"}),
        .CORE3_BIAS_FILE({`HEX_DIR, "/bias_core3.hex"})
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
        .host_act_rd_en(1'b0),
        .host_act_rd_addr(12'd0),
        .host_act_rd_data(),

        // V3 Controls
        .act_wide_mode(1'b1),      // V3 Wide Mode (2048 rows/bank)
        .argmin_force(1'b0),       // Face-CNN uses ArgMax
        .num_classes(4'd6),        // 6 Face Identity Classes (0..5)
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

    // ---- Static Preloaded Image Buffers (Bulletproof String Literals) -------
    reg [127:0] img_stimulus_1 [0:783];
    reg [127:0] img_stimulus_2 [0:783];
    reg [127:0] img_stimulus_3 [0:783];
    reg [127:0] img_stimulus_4 [0:783];
    reg [127:0] img_stimulus_5 [0:783];
    reg [127:0] img_stimulus_6 [0:783];
    reg [127:0] img_stimulus_7 [0:783];
reg [127:0] img_stimulus_8 [0:783];

    initial begin
        $readmemh({`PKG_DIR, "/hex_packages/input_image1.hex"}, img_stimulus_1);
        $readmemh({`PKG_DIR, "/hex_packages/input_image2.hex"}, img_stimulus_2);
        $readmemh({`PKG_DIR, "/hex_packages/input_image3.hex"}, img_stimulus_3);
        $readmemh({`PKG_DIR, "/hex_packages/input_image4.hex"}, img_stimulus_4);
        $readmemh({`PKG_DIR, "/hex_packages/input_image5.hex"}, img_stimulus_5);
        $readmemh({`PKG_DIR, "/hex_packages/input_image6.hex"}, img_stimulus_6);
        $readmemh({`PKG_DIR, "/hex_packages/input_image7.hex"}, img_stimulus_7);
    $readmemh({`PKG_DIR, "/hex_packages/input_image_user.hex"}, img_stimulus_8);
    end

    // ---- Helper Task: Clear Both Ping-Pong Banks ---------------------------
    integer p = 0;
    task clear_activation_ram;
        begin
            // Zero out Bank 0 (2048 rows x 128 bits)
            for (p = 0; p < 2048; p = p + 1) begin
                @(posedge clk);
                host_act_wr_en   <= 1'b1;
                host_act_wr_addr <= p[11:0];         // Bank 0: bit 11 = 0
                host_act_wr_data <= 128'd0;
                host_act_wr_mask <= 16'hFFFF;
                dut.shared_act_ram.rep[0].bank_0[p] = 128'd0;
                dut.shared_act_ram.rep[1].bank_0[p] = 128'd0;
                dut.shared_act_ram.rep[2].bank_0[p] = 128'd0;
                dut.shared_act_ram.rep[3].bank_0[p] = 128'd0;
            end
            // Zero out Bank 1 (2048 rows x 128 bits)
            for (p = 0; p < 2048; p = p + 1) begin
                @(posedge clk);
                host_act_wr_en   <= 1'b1;
                host_act_wr_addr <= 12'h800 | p[10:0]; // Bank 1: bit 11 = 1
                host_act_wr_data <= 128'd0;
                host_act_wr_mask <= 16'hFFFF;
                dut.shared_act_ram.rep[0].bank_1[p] = 128'd0;
                dut.shared_act_ram.rep[1].bank_1[p] = 128'd0;
                dut.shared_act_ram.rep[2].bank_1[p] = 128'd0;
                dut.shared_act_ram.rep[3].bank_1[p] = 128'd0;
            end
            @(posedge clk);
            host_act_wr_en   <= 1'b0;
            host_act_wr_mask <= 16'h0000;
            repeat (5) tick;
        end
    endtask

    // ---- Helper Task: Load 784-byte Face Image into Bank 0 -----------------
    reg [127:0] row_to_write = 128'd0;
    task load_face_image;
        input integer test_num;
        begin
            clear_activation_ram();
            // Write 784 rows into Bank 0 (offset 0..783, bank bit = 0)
            for (p = 0; p < 784; p = p + 1) begin
                case (test_num)
                    1: row_to_write = img_stimulus_1[p];
                    2: row_to_write = img_stimulus_2[p];
                    3: row_to_write = img_stimulus_3[p];
                    4: row_to_write = img_stimulus_4[p];
                    5: row_to_write = img_stimulus_5[p];
                    6: row_to_write = img_stimulus_6[p];
                    7: row_to_write = img_stimulus_7[p];
                8: row_to_write = img_stimulus_8[p];
                    default: row_to_write = 128'd0;
                endcase

                @(posedge clk);
                host_act_wr_en   <= 1'b1;
                host_act_wr_addr <= p[11:0];
                host_act_wr_data <= row_to_write;
                host_act_wr_mask <= 16'hFFFF;

                // Also directly populate RAM replicas to guarantee 100% coherence across simulation
                dut.shared_act_ram.rep[0].bank_0[p] = row_to_write;
                dut.shared_act_ram.rep[1].bank_0[p] = row_to_write;
                dut.shared_act_ram.rep[2].bank_0[p] = row_to_write;
                dut.shared_act_ram.rep[3].bank_0[p] = row_to_write;
            end
            @(posedge clk);
            host_act_wr_en   <= 1'b0;
            host_act_wr_mask <= 16'h0000;
            repeat (5) tick;
        end
    endtask

    // ---- Helper Task: Execute Test Case & Verify Result --------------------
    integer elapsed_cycles = 0;
    // Golden logits {c0..c5}: INT8 model evaluated from the ORIGINAL quantized .npy weights
    // (verify/golden_face.py), not captured from this RTL.
    reg signed [7:0] gold [0:47];
    integer gi = 0, logit_err = 0;
    task set_gold; input integer t; input integer a, b, c, e, f, g; begin
        gold[t*6] = a; gold[t*6+1] = b; gold[t*6+2] = c; gold[t*6+3] = e; gold[t*6+4] = f; gold[t*6+5] = g;
    end endtask
    initial begin
        set_gold(0,  -4, -15,  -1, -11,  15,  -61);
        set_gold(1,   1,  13, -23, -30,  -2, -128);
        set_gold(2, -20, -23,   3,   7,  -5,   29);
        set_gold(3, -18, -16,  15,   0,   8,   -2);
        set_gold(4, -10, -10, -11,   9,  -7,  -17);
        set_gold(5,  11,  -5, -22, -31,   9, -128);
        set_gold(6,   4, -20,  -6, -11,  21,  -62);
        set_gold(7, -15, -32,  12,   1,   7,    1);
    end
    integer pass_count = 0;
    integer total_tests = 8;

    task run_test_case;
        input integer test_num;
        input [8*32-1:0] subject_name;
        input integer expected_class;
        reg is_pass;
        reg done_seen;
        begin
            $display("================================================================================");
            $display("  [TEST CASE %0d] Subject: %0s", test_num, subject_name);
            $display("================================================================================");

            // 1. Reset DUT
            reset <= 1'b1;
            start <= 1'b0;
            repeat (10) tick;
            reset <= 1'b0;
            repeat (5) tick;

            // 2. Load Image Stimulus into BRAM
            $display("  [1/3] Loading 28x28 face image into Bank 0...");
            load_face_image(test_num);

            case (test_num)
                1: $display("        [VERIFY] Pixel 0 = 0x%02h (%0d), Pixel 390 = 0x%02h (%0d)", img_stimulus_1[0][7:0], img_stimulus_1[0][7:0], img_stimulus_1[390][7:0], img_stimulus_1[390][7:0]);
                2: $display("        [VERIFY] Pixel 0 = 0x%02h (%0d), Pixel 390 = 0x%02h (%0d)", img_stimulus_2[0][7:0], img_stimulus_2[0][7:0], img_stimulus_2[390][7:0], img_stimulus_2[390][7:0]);
                3: $display("        [VERIFY] Pixel 0 = 0x%02h (%0d), Pixel 390 = 0x%02h (%0d)", img_stimulus_3[0][7:0], img_stimulus_3[0][7:0], img_stimulus_3[390][7:0], img_stimulus_3[390][7:0]);
                4: $display("        [VERIFY] Pixel 0 = 0x%02h (%0d), Pixel 390 = 0x%02h (%0d)", img_stimulus_4[0][7:0], img_stimulus_4[0][7:0], img_stimulus_4[390][7:0], img_stimulus_4[390][7:0]);
                5: $display("        [VERIFY] Pixel 0 = 0x%02h (%0d), Pixel 390 = 0x%02h (%0d)", img_stimulus_5[0][7:0], img_stimulus_5[0][7:0], img_stimulus_5[390][7:0], img_stimulus_5[390][7:0]);
                6: $display("        [VERIFY] Pixel 0 = 0x%02h (%0d), Pixel 390 = 0x%02h (%0d)", img_stimulus_6[0][7:0], img_stimulus_6[0][7:0], img_stimulus_6[390][7:0], img_stimulus_6[390][7:0]);
                7: $display("        [VERIFY] Pixel 0 = 0x%02h (%0d), Pixel 390 = 0x%02h (%0d)", img_stimulus_7[0][7:0], img_stimulus_7[0][7:0], img_stimulus_7[390][7:0], img_stimulus_7[390][7:0]);
            8: $display("        [VERIFY] Pixel 0 = 0x%02h (%0d), Pixel 390 = 0x%02h (%0d)", img_stimulus_8[0][7:0], img_stimulus_8[0][7:0], img_stimulus_8[390][7:0], img_stimulus_8[390][7:0]);
            endcase

            // 3. Pulse Start & Wait for Autonomous Execution
            $display("  [2/3] Launching autonomous 8-layer Face-CNN inference on PL...");
            start <= 1'b1;
            tick;
            start <= 1'b0;

            elapsed_cycles = 0;
            done_seen = 1'b0;
            while (!done && elapsed_cycles < 2000000) begin
                tick;
                elapsed_cycles = elapsed_cycles + 1;
                if (elapsed_cycles % 100000 == 0)
                    $display("        ... executing (cycle %0d, busy=%b)", elapsed_cycles, busy);
            end

            done_seen = (done === 1'b1);
            // 4. Check Results
            $display("  [3/3] Hardware execution completed in %0d clock cycles.", elapsed_cycles);
            $display("        Predicted Class ID : %0d (Expected: %0d)", class_id_out, expected_class);
            $display("        Winning Logit Score: %0d", winning_logit_out);
            $display("        Logits Per Class (Full 6 Classes):");
            $display("          Class 0 (Subhransu Sekhar Mallick): %4d", class_logit_0);
            $display("          Class 1 (Raghunandan Swain)      : %4d", class_logit_1);
            $display("          Class 2 (Rashmita Karna)         : %4d", class_logit_2);
            $display("          Class 3 (Banoj Kumar Panda)      : %4d", class_logit_3);
            $display("          Class 4 (Sasmita Padhy)          : %4d", class_logit_4);
            $display("          Class 5 (Snigdha Rani Patra)     : %4d", class_logit_5);

            logit_err = (class_logit_0 !== gold[(test_num-1)*6+0]) + (class_logit_1 !== gold[(test_num-1)*6+1])
                      + (class_logit_2 !== gold[(test_num-1)*6+2]) + (class_logit_3 !== gold[(test_num-1)*6+3])
                      + (class_logit_4 !== gold[(test_num-1)*6+4]) + (class_logit_5 !== gold[(test_num-1)*6+5]);
            is_pass = done_seen && (class_id_out === expected_class) && (logit_err == 0);
            if (is_pass) begin
                $display("  >>> RESULT: PASS [class and all 6 logits equal the golden]");
                pass_count = pass_count + 1;
            end else begin
                $display("  >>> RESULT: FAIL [class got %0d expected %0d, %0d logit mismatches, done=%b]", class_id_out, expected_class, logit_err, done_seen);
            end
            $display("");
            repeat (20) tick;
        end
    endtask

    // ---- Test Sequence -----------------------------------------------------
    initial begin
        $display("********************************************************************************");
        $display("  ProTENS-V V3.0 AUTONOMOUS FACE-CNN TESTBENCH (tb_v3_face_cnn.v)");
        $display("  Target Hardware: 4 Cores, Systolic Tensor NPU, Wide Ping-Pong RAM");
        $display("  Running 8 Golden Subject Test Cases (Includes User Photo) (Complete 6-Class Validation)");
        $display("********************************************************************************\n");

        repeat (20) tick;

        // Test Case 1: Sasmita Padhy (Class 4)
        run_test_case(1, "Sasmita Padhy", 4);

        // Test Case 2: Raghunandan Swain (Class 1)
        run_test_case(2, "Raghunandan Swain", 1);

        // Test Case 3: Snigdha Rani Patra (Class 5)
        run_test_case(3, "Snigdha Rani Patra", 5);

        // Test Case 4: Rashmita Karna (Class 2)
        run_test_case(4, "Rashmita Karna", 2);

        // Test Case 5: Banoj Kumar Panda (Class 3)
        run_test_case(5, "Banoj Kumar Panda", 3);

        // Test Case 6: Subhransu Sekhar Mallick (Class 0)
        run_test_case(6, "Subhransu Sekhar Mallick", 0);

        // Test Case 7: Sasmita Padhy - Alternate (Class 4)
        run_test_case(7, "Sasmita Padhy (Alt)", 4);

    // Test Case 8: User Photo (Speaker at Podium)
    run_test_case(8, "Speaker at Podium (User Upload)", 2);

        // Final Summary
        $display("================================================================================");
        $display("  FINAL FACE-CNN HARDWARE TEST REPORT: %0d / %0d PASSED", pass_count, total_tests);
        if (pass_count == total_tests) begin
            $display("  VERDICT: ALL CASES MATCH THE INDEPENDENT INT8 GOLDEN (6 logits each).");
        end else begin
            $display("  VERDICT: SOME TEST CASES FAILED. CHECK LOGITS ABOVE.");
        end
        $display("================================================================================");

        $finish;
    end

endmodule
