`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

// ==============================================================================
// Module: protensv_axi_wrapper
// Description: Native AXI4-Lite Slave wrapper for ProTENS-V V3.0 Accelerator
//
// V3 CHANGES (see PROTENSV_V3_IMPLEMENTATION_NOTES.md)
//   * AXI address bus widened 16 -> 17 bits (C_S_AXI_ADDR_WIDTH): the block
//     design address range for this IP must be set to 128K.
//   * NEW 0x1_0000 - 0x1_FFFF : full 64 KiB activation RAM, linear RAW rows
//     (row = addr[15:4] = {bank, offset[10:0]}; bank_0 = 0x1_0000, bank_1 = 0x1_8000).
//   * 0xC000 window kept as a V2-compatible 16 KiB alias: row r (0..1023) maps
//     to {bank = r[9], offset = r[8:0]}, so the V2.1 driver works unchanged.
//   * NEW 0x002C V3_MODE and 0x005C BANK_CTRL registers, VERSION = 0x00030000.
// Target: Xilinx Zynq-7000 (XC7Z020 on PYNQ-Z2)
//
// Memory Map:
// ------------------------------------------------------------------------------
// 0x0000: CTRL       [bit 0: start (self-clearing pulse), bit 1: soft reset]
// 0x0004: STATUS     [bit 0: done_latched, bit 1: busy, bit 2: done_live]
// 0x0008: CLASS_ID   [bit 31:0: predicted class (0-9)]
// 0x000C: CYCLES     [bit 31:0: execution cycle count]
// 0x0010: RESULT     [bit 31:0: signed winning logit score]
// 0x0014: CORE_DONE  [bit 3:0: per-core done flags]
// 0x0018: VERSION    [32'h00020000 -> ProTENS-V V2.0]
// 0x0020: DBG_CORE   [bit 1:0: core select for tile readback]
// 0x0024: DBG_ADDR   [bit 9:0: tile row read address]
// 0x0028: CORE_SEL   [bit 1:0: core target (0-3) for weight loading]
// 0x001C: CAPS       [read-only magic 32'hAC710003: 0xC000 V2 alias + 0x1_0000 64 KiB window]
// 0x002C: V3_MODE    [bit 0: act_wide_mode (0 = V2 9-bit offsets, 1 = V3 11-bit offsets)
//                     bit 1: argmin_force  (1 = comparator always in ArgMin)
//                     bits 7:4: num_classes scanned by the comparator (0 => 10)]
// 0x005C: BANK_CTRL  [W: bit 0 = force physical READ bank (idle only)
//                     R: bit 0 = bank_state (READ bank), bit 1 = pool_active, bit 2 = argmin_active]
//
// 0x0030: LOGIT_0    [bit 31:0: signed 32-bit score for Class 0]
// 0x0034: LOGIT_1    [bit 31:0: signed 32-bit score for Class 1]
// 0x0038: LOGIT_2    [bit 31:0: signed 32-bit score for Class 2]
// 0x003C: LOGIT_3    [bit 31:0: signed 32-bit score for Class 3]
// 0x0040: LOGIT_4    [bit 31:0: signed 32-bit score for Class 4]
// 0x0044: LOGIT_5    [bit 31:0: signed 32-bit score for Class 5]
// 0x0048: LOGIT_6    [bit 31:0: signed 32-bit score for Class 6]
// 0x004C: LOGIT_7    [bit 31:0: signed 32-bit score for Class 7]
// 0x0050: LOGIT_8    [bit 31:0: signed 32-bit score for Class 8]
// 0x0054: LOGIT_9    [bit 31:0: signed 32-bit score for Class 9]
//
// 0x1000 - 0x1FFF: INPUT ACTIVATION IMAGE WINDOW (196 rows x 16 bytes = 3,136 bytes)
//   Offset = (row_idx * 16) + (word_idx * 4)
//   Writing word 3 commits 128-bit row to shared_activation_ram and all 4 cores.
//
// 0x2000 - 0x200C: OUTPUT TILE READBACK (128-bit row selected by DBG_CORE / DBG_ADDR)
//   0x2000: Row [31:0]
//   0x2004: Row [63:32]
//   0x2008: Row [95:64]
//   0x200C: Row [127:96]
//
// 0x3000 - 0x3FFF: PROGRAM INSTRUCTION RAM WINDOW (Up to 1024 instructions x 4 bytes)
//   Offset = (instruction_idx * 4)
//   Each 32-bit write writes directly to shared_instruction_ram.
//
// 0x4000 - 0x7FFF: WEIGHT RAM WINDOW (Up to 1024 rows x 16 bytes = 16,384 bytes)
//   Writes target the core selected by REG_CORE_SEL (0x0028).
//   Offset = (row_idx * 16) + (word_idx * 4)
//   Writing word 3 commits the 128-bit row to the selected core's weight BRAM.
//
// 0xC000 - 0xFFFF: FULL ACTIVATION RAM WINDOW (1024 rows x 16 bytes = 16 KB)  [V2.1 face-CNN]
//   Offset = (row_idx * 16) + (word_idx * 4),  row_idx = addr[13:4] = 0..1023
//     rows    0..511  = Bank A (layer INPUT bank at kernel start)
//     rows  512..1023 = Bank B (layer OUTPUT bank)
//   WRITE: words 0..2 are staged, writing word 3 commits the 128-bit row to ALL 4 BRAM replicas
//          (host_act_wr_* port; byte mask = all 16 lanes).  Does NOT touch the core tile buffers.
//   READ : any word of the row.  The 128-bit row is fetched from replica 0 (all replicas are
//          coherent) with one extra wait state, then returned 32 bits at a time.
//   Use ONLY while the accelerator is idle (STATUS.busy == 0).  This is the path that lets the
//   ARM host stream 784-row images in and read Bank B tiles back (no simulation back-door).
//
// 0x1_0000 - 0x1_FFFF: V3 FULL 64 KiB ACTIVATION RAM WINDOW (4096 rows x 16 bytes)
//   Offset = (raw_row * 16) + (word_idx * 4); raw_row[11] = physical bank.
//   Same staging / commit / 2-cycle read protocol as the 0xC000 window. Idle only.
//
// 0x8000 - 0x8FFF: BIAS RAM WINDOW (1KB per core: 0x8000 Core 0, 0x8400 Core 1, 0x8800 Core 2, 0x8C00 Core 3)
//   Offset = (core_id * 0x400) + (quarter_idx * 16) + (word_idx * 4)
//   Writing word 3 commits the 128-bit beat into the core's 512-bit bias RAM quarter.
// ==============================================================================

module protensv_axi_wrapper #(
    parameter C_S_AXI_ADDR_WIDTH = 17,           // V3: 128 KiB aperture
    parameter PROGRAM_FILE      = "",
    parameter INPUT_FILE        = "",
    parameter CORE0_WEIGHT_FILE = "",
    parameter CORE1_WEIGHT_FILE = "",
    parameter CORE2_WEIGHT_FILE = "",
    parameter CORE3_WEIGHT_FILE = "",
    parameter CORE0_BIAS_FILE   = "",
    parameter CORE1_BIAS_FILE   = "",
    parameter CORE2_BIAS_FILE   = "",
    parameter CORE3_BIAS_FILE   = ""
)(
    // AXI4-Lite Clock and Active-Low Reset
    input  wire        s_axi_aclk,
    input  wire        s_axi_aresetn,

    // AXI4-Lite Write Address Channel
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] s_axi_awaddr,
    input  wire [2:0]  s_axi_awprot,
    input  wire        s_axi_awvalid,
    output reg         s_axi_awready,

    // AXI4-Lite Write Data Channel
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output reg         s_axi_wready,

    // AXI4-Lite Write Response Channel
    output reg  [1:0]  s_axi_bresp,
    output reg         s_axi_bvalid,
    input  wire        s_axi_bready,

    // AXI4-Lite Read Address Channel
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] s_axi_araddr,
    input  wire [2:0]  s_axi_arprot,
    input  wire        s_axi_arvalid,
    output reg         s_axi_arready,

    // AXI4-Lite Read Data Channel
    output reg  [31:0] s_axi_rdata,
    output reg  [1:0]  s_axi_rresp,
    output reg         s_axi_rvalid,
    input  wire        s_axi_rready,

    // Interrupt line to Zynq PS
    output wire        interrupt
);

    // --------------------------------------------------------------------------
    // Accelerator Interconnect Signals
    // --------------------------------------------------------------------------
    wire        acc_clk = s_axi_aclk;
    reg         soft_reset;
    wire        acc_reset = (!s_axi_aresetn) || soft_reset;

    reg         acc_start;
    wire        acc_done;
    wire        acc_busy;
    wire signed [31:0] acc_result_out;
    wire [31:0] acc_class_id_out;
    wire [3:0]  acc_core_done_bus;

    // GAP 4 Logits and Winning Score
    wire signed [7:0]  class_logit_0, class_logit_1, class_logit_2, class_logit_3;
    wire signed [7:0]  class_logit_4, class_logit_5, class_logit_6, class_logit_7;
    wire signed [7:0]  class_logit_8, class_logit_9;
    wire signed [31:0] winning_logit_out;

    // Instruction loading signals
    reg                           prog_wr_en;
    reg  [`PROGRAM_ADDR_W-1:0]    prog_wr_addr;
    reg  [`INSTR_W-1:0]           prog_wr_data;

    // Direct Host Activation loading signals (for shared_activation_ram)
    reg                           host_act_wr_en;
    reg  [`ACT_ADDR_W-1:0]        host_act_wr_addr;   // V3: RAW {bank, offset}
    reg  [127:0]                  host_act_wr_data;
    reg  [15:0]                   host_act_wr_mask;

    // Direct Host Activation readback (shared_activation_ram replica 0, idle only)
    reg                           host_act_rd_en;
    reg  [`ACT_ADDR_W-1:0]        host_act_rd_addr;   // V3: RAW {bank, offset}
    wire [127:0]                  host_act_rd_data;
    reg                           rd_pend;            // 1 = waiting for BRAM data of an ACT-window read

    // Stretched soft reset (the TB holds reset 10 cycles between layers; a 1-cycle pulse is
    // too short to be safe for every sub-block, so CTRL[1] now holds reset for 8 clocks)
    reg  [3:0]                    soft_reset_cnt;

    // Weight and Tile loading signals (data_loader in cores)
    reg         load_valid;
    reg  [1:0]  load_target;
    reg  [1:0]  load_core_sel;
    reg         load_broadcast;
    reg  [`TILE_ADDR_W-1:0] load_addr;
    reg  [127:0] load_data;
    reg  [15:0] load_lane_en;
    wire        load_ready;

    // Runtime Bias loading signals
    reg         bias_we_0, bias_we_1, bias_we_2, bias_we_3;
    reg  [`TILE_ADDR_W-1:0] bias_wr_addr_0, bias_wr_addr_1, bias_wr_addr_2, bias_wr_addr_3;
    reg  [127:0] bias_wdata_0, bias_wdata_1, bias_wdata_2, bias_wdata_3;

    // Core target selection for weights
    reg  [1:0]  weight_core_sel_reg;

    // Staging buffers for 128-bit beats (Input, Weight, Bias)
    reg  [95:0] row_staging_buf;
    reg  [95:0] weight_staging_buf;
    reg  [95:0] bias_staging_buf;

    // Tile readback debug signals
    reg  [1:0]  dbg_core_sel_reg;
    reg  [`TILE_ADDR_W-1:0] host_rd_addr_reg;
    reg         host_rd_en_reg;
    wire [127:0] dbg_tile_row;

    // Cycle counter & latched status
    reg [31:0]  cycle_count;
    reg         acc_running;
    reg         done_latched;
    reg         acc_done_d;
    reg         status_clear_done;

    assign interrupt = done_latched;

    // V3 mode / bank control
    reg         act_wide_mode_reg;
    reg         argmin_force_reg;
    reg  [3:0]  num_classes_reg;
    reg         host_bank_we;
    reg         host_bank_val;
    wire        act_bank_state;
    wire        pool_active;
    wire        argmin_active;

    // V2 0xC000 alias: 10-bit legacy row -> RAW {bank = r[9], offset = r[8:0]}
    function [`ACT_ADDR_W-1:0] legacy_act_row;
        input [9:0] r;
        begin
            legacy_act_row = {r[9], {(`ACT_OFF_W-9){1'b0}}, r[8:0]};
        end
    endfunction

    // --------------------------------------------------------------------------
    // ProTENS-V Top Instance
    // --------------------------------------------------------------------------
    top #(
        .PROGRAM_FILE(PROGRAM_FILE),
        .INPUT_FILE(INPUT_FILE),
        .CORE0_WEIGHT_FILE(CORE0_WEIGHT_FILE),
        .CORE1_WEIGHT_FILE(CORE1_WEIGHT_FILE),
        .CORE2_WEIGHT_FILE(CORE2_WEIGHT_FILE),
        .CORE3_WEIGHT_FILE(CORE3_WEIGHT_FILE),
        .CORE0_BIAS_FILE(CORE0_BIAS_FILE),
        .CORE1_BIAS_FILE(CORE1_BIAS_FILE),
        .CORE2_BIAS_FILE(CORE2_BIAS_FILE),
        .CORE3_BIAS_FILE(CORE3_BIAS_FILE)
    ) dut (
        .clk(acc_clk),
        .reset(acc_reset),
        .start(acc_start),
        .done(acc_done),
        .busy(acc_busy),
        
        .prog_wr_en(prog_wr_en),
        .prog_wr_addr(prog_wr_addr),
        .prog_wr_data(prog_wr_data),

        .load_valid(load_valid),
        .load_core_sel(load_core_sel),
        .load_broadcast(load_broadcast),
        .load_target(load_target),
        .load_addr(load_addr),
        .load_data(load_data),
        .load_lane_en(load_lane_en),
        .load_ready(load_ready),

        .host_rd_en(host_rd_en_reg),
        .host_rd_addr(host_rd_addr_reg),

        .bias_we_0(bias_we_0), .bias_wr_addr_0(bias_wr_addr_0), .bias_wdata_0(bias_wdata_0),
        .bias_we_1(bias_we_1), .bias_wr_addr_1(bias_wr_addr_1), .bias_wdata_1(bias_wdata_1),
        .bias_we_2(bias_we_2), .bias_wr_addr_2(bias_wr_addr_2), .bias_wdata_2(bias_wdata_2),
        .bias_we_3(bias_we_3), .bias_wr_addr_3(bias_wr_addr_3), .bias_wdata_3(bias_wdata_3),

        .host_act_wr_en(host_act_wr_en),
        .host_act_wr_addr(host_act_wr_addr),
        .host_act_wr_data(host_act_wr_data),
        .host_act_wr_mask(host_act_wr_mask),

        .host_act_rd_en(host_act_rd_en),
        .host_act_rd_addr(host_act_rd_addr),
        .host_act_rd_data(host_act_rd_data),

        .act_wide_mode(act_wide_mode_reg),
        .argmin_force(argmin_force_reg),
        .num_classes(num_classes_reg),
        .host_bank_we(host_bank_we),
        .host_bank_val(host_bank_val),
        .act_bank_state(act_bank_state),
        .pool_active(pool_active),
        .argmin_active(argmin_active),

        .result_out(acc_result_out),
        .class_id_out(acc_class_id_out),
        .core_done_bus(acc_core_done_bus),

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

        .dbg_core_sel(dbg_core_sel_reg),
        .dbg_thread_id_bus(),
        .dbg_tile_row(dbg_tile_row)
    );

    // --------------------------------------------------------------------------
    // Cycle Counter & Execution State Tracker
    // --------------------------------------------------------------------------
    always @(posedge s_axi_aclk or negedge s_axi_aresetn) begin
        if (!s_axi_aresetn) begin
            acc_done_d   <= 1'b0;
            cycle_count  <= 32'd0;
            acc_running  <= 1'b0;
            done_latched <= 1'b0;
        end else begin
            acc_done_d <= acc_done;

            if (acc_start) begin
                cycle_count  <= 32'd0;
                acc_running  <= 1'b1;
                done_latched <= 1'b0;
            end else if (status_clear_done) begin
                done_latched <= 1'b0;
            end else if (acc_done && !acc_done_d) begin
                acc_running  <= 1'b0;
                done_latched <= 1'b1;
            end else if (acc_running) begin
                cycle_count <= cycle_count + 1'b1;
            end
        end
    end

    // --------------------------------------------------------------------------
    // AXI4-Lite Write Transaction Handling
    // --------------------------------------------------------------------------
    reg [C_S_AXI_ADDR_WIDTH-1:0] axi_awaddr_reg;
    reg        aw_en;

    always @(posedge s_axi_aclk or negedge s_axi_aresetn) begin
        if (!s_axi_aresetn) begin
            s_axi_awready       <= 1'b0;
            s_axi_wready        <= 1'b0;
            s_axi_bvalid        <= 1'b0;
            s_axi_bresp         <= 2'b00;
            aw_en               <= 1'b1;
            axi_awaddr_reg      <= {C_S_AXI_ADDR_WIDTH{1'b0}};
            act_wide_mode_reg   <= 1'b0;
            argmin_force_reg    <= 1'b0;
            num_classes_reg     <= 4'd0;
            host_bank_we        <= 1'b0;
            host_bank_val       <= 1'b0;
            
            acc_start           <= 1'b0;
            soft_reset          <= 1'b0;
            load_valid          <= 1'b0;
            load_target         <= 2'd0;
            load_core_sel       <= 2'd0;
            load_broadcast      <= 1'b0;
            load_addr           <= 0;
            load_data           <= 128'd0;
            load_lane_en        <= 16'd0;

            prog_wr_en          <= 1'b0;
            prog_wr_addr        <= 0;
            prog_wr_data        <= 32'd0;

            host_act_wr_en      <= 1'b0;
            host_act_wr_addr    <= 0;
            host_act_wr_data    <= 128'd0;
            host_act_wr_mask    <= 16'd0;
            soft_reset_cnt      <= 4'd0;

            bias_we_0           <= 1'b0;
            bias_wr_addr_0      <= 0;
            bias_wdata_0        <= 128'd0;
            bias_we_1           <= 1'b0;
            bias_wr_addr_1      <= 0;
            bias_wdata_1        <= 128'd0;
            bias_we_2           <= 1'b0;
            bias_wr_addr_2      <= 0;
            bias_wdata_2        <= 128'd0;
            bias_we_3           <= 1'b0;
            bias_wr_addr_3      <= 0;
            bias_wdata_3        <= 128'd0;

            weight_core_sel_reg <= 2'd0;
            row_staging_buf     <= 96'd0;
            weight_staging_buf  <= 96'd0;
            bias_staging_buf    <= 96'd0;

            dbg_core_sel_reg    <= 2'd0;
            host_rd_addr_reg    <= 0;
            host_rd_en_reg      <= 1'b0;
            status_clear_done   <= 1'b0;
        end else begin
            // Single-cycle pulses default low
            acc_start         <= 1'b0;
            soft_reset        <= (soft_reset_cnt != 4'd0);
            if (soft_reset_cnt != 4'd0) soft_reset_cnt <= soft_reset_cnt - 4'd1;
            load_valid        <= 1'b0;
            prog_wr_en        <= 1'b0;
            host_act_wr_en    <= 1'b0;
            bias_we_0         <= 1'b0;
            bias_we_1         <= 1'b0;
            bias_we_2         <= 1'b0;
            bias_we_3         <= 1'b0;
            status_clear_done <= 1'b0;
            host_bank_we      <= 1'b0;

            // AWREADY handshake
            if (~s_axi_awready && s_axi_awvalid && s_axi_wvalid && aw_en) begin
                s_axi_awready  <= 1'b1;
                axi_awaddr_reg <= s_axi_awaddr;
                aw_en          <= 1'b0;
            end else begin
                s_axi_awready  <= 1'b0;
            end

            // WREADY handshake
            if (~s_axi_wready && s_axi_wvalid && s_axi_awvalid && aw_en) begin
                s_axi_wready <= 1'b1;
            end else begin
                s_axi_wready <= 1'b0;
            end

            // Write Execution on concurrent AWREADY & WREADY
            if (s_axi_awready && s_axi_wready) begin
                s_axi_bvalid <= 1'b1;
                s_axi_bresp  <= 2'b00; // OKAY

                // 0. V3 full 64 KiB activation RAM window (0x1_0000 - 0x1_FFFF)
                //    Bits [15:4] = RAW row {bank, offset}, bits [3:2] = word index.
                if (axi_awaddr_reg[16]) begin
                    case (axi_awaddr_reg[3:2])
                        2'd0: row_staging_buf[31:0]  <= s_axi_wdata;
                        2'd1: row_staging_buf[63:32] <= s_axi_wdata;
                        2'd2: row_staging_buf[95:64] <= s_axi_wdata;
                        2'd3: begin
                            host_act_wr_data <= {s_axi_wdata, row_staging_buf[95:0]};
                            host_act_wr_addr <= axi_awaddr_reg[15:4];
                            host_act_wr_mask <= 16'hFFFF;
                            host_act_wr_en   <= 1'b1;
                        end
                    endcase
                end

                // 1. Control & Configuration Registers (0x0000 - 0x00FF)
                else if (axi_awaddr_reg[15:8] == 8'h00) begin
                    case (axi_awaddr_reg[7:0])
                        8'h00: begin // CTRL
                            if (s_axi_wdata[0]) acc_start  <= 1'b1;
                            if (s_axi_wdata[1]) begin
                                soft_reset     <= 1'b1;
                                soft_reset_cnt <= 4'd8;   // hold reset for 8 more clocks
                            end
                        end
                        8'h04: begin // STATUS (clear done_latched on write-1)
                            if (s_axi_wdata[0]) status_clear_done <= 1'b1;
                        end
                        8'h20: dbg_core_sel_reg    <= s_axi_wdata[1:0];
                        8'h24: begin
                            host_rd_addr_reg <= s_axi_wdata[`TILE_ADDR_W-1:0];
                            host_rd_en_reg   <= 1'b1;
                        end
                        8'h28: weight_core_sel_reg <= s_axi_wdata[1:0]; // Select core for weights window
                        8'h2C: begin // V3_MODE
                            act_wide_mode_reg <= s_axi_wdata[0];
                            argmin_force_reg  <= s_axi_wdata[1];
                            num_classes_reg   <= s_axi_wdata[7:4];
                        end
                        8'h5C: begin // BANK_CTRL (host override of the ping-pong bank, idle only)
                            host_bank_we  <= 1'b1;
                            host_bank_val <= s_axi_wdata[0];
                        end
                        default: ;
                    endcase
                end

                // 2. Input Image BRAM Window (0x1000 - 0x1FFF)
                // 196 rows x 16 bytes = 3,136 bytes
                // Bits [11:4] = row index (0..255), bits [3:2] = word index (0..3)
                else if (axi_awaddr_reg[15:12] == 4'h1) begin
                    case (axi_awaddr_reg[3:2])
                        2'd0: row_staging_buf[31:0]  <= s_axi_wdata;
                        2'd1: row_staging_buf[63:32] <= s_axi_wdata;
                        2'd2: row_staging_buf[95:64] <= s_axi_wdata;
                        2'd3: begin
                            // Write directly to shared_activation_ram
                            host_act_wr_data <= {s_axi_wdata, row_staging_buf[95:0]};
                            host_act_wr_addr <= {{(`ACT_ADDR_W-8){1'b0}}, axi_awaddr_reg[11:4]};   // bank_0 rows 0..255
                            host_act_wr_mask <= 16'hFFFF;
                            host_act_wr_en   <= 1'b1;

                            // Also write to cores' local tilebufs (Target 0 = INPUT)
                            load_data      <= {s_axi_wdata, row_staging_buf[95:0]};
                            load_addr      <= {2'b00, axi_awaddr_reg[11:4]};
                            load_lane_en   <= 16'hFFFF;
                            load_target    <= 2'd0;
                            load_broadcast <= 1'b1;
                            load_valid     <= 1'b1;
                        end
                    endcase
                end

                // 2b. FULL Activation RAM window (0xC000 - 0xFFFF): 1024 rows x 16 bytes.
                // Bits [13:4] = row index (0..1023), bits [3:2] = word index (0..3).
                // Commit on word 3 into ALL replicas through the host_act_wr_* port only.
                else if (axi_awaddr_reg[15:14] == 2'b11) begin
                    case (axi_awaddr_reg[3:2])
                        2'd0: row_staging_buf[31:0]  <= s_axi_wdata;
                        2'd1: row_staging_buf[63:32] <= s_axi_wdata;
                        2'd2: row_staging_buf[95:64] <= s_axi_wdata;
                        2'd3: begin
                            host_act_wr_data <= {s_axi_wdata, row_staging_buf[95:0]};
                            host_act_wr_addr <= legacy_act_row(axi_awaddr_reg[13:4]);   // V2 alias
                            host_act_wr_mask <= 16'hFFFF;
                            host_act_wr_en   <= 1'b1;
                        end
                    endcase
                end

                // 3. Program Instruction RAM Window (0x3000 - 0x3FFF)
                // Offset bits [11:2] = instruction address (0..1023)
                else if (axi_awaddr_reg[15:12] == 4'h3) begin
                    prog_wr_en   <= 1'b1;
                    prog_wr_addr <= axi_awaddr_reg[11:2];
                    prog_wr_data <= s_axi_wdata;
                end

                // 4. Weight RAM Window (0x4000 - 0x7FFF)
                // Offset bits [13:4] = row address (0..1023), bits [3:2] = word index (0..3)
                // Targets the core selected by weight_core_sel_reg
                else if (axi_awaddr_reg[15:14] == 2'b01) begin // 0x4000..0x7FFF
                    case (axi_awaddr_reg[3:2])
                        2'd0: weight_staging_buf[31:0]  <= s_axi_wdata;
                        2'd1: weight_staging_buf[63:32] <= s_axi_wdata;
                        2'd2: weight_staging_buf[95:64] <= s_axi_wdata;
                        2'd3: begin
                            load_data      <= {s_axi_wdata, weight_staging_buf[95:0]};
                            load_addr      <= axi_awaddr_reg[13:4];
                            load_lane_en   <= 16'hFFFF;
                            load_target    <= 2'd1; // Target 1 = WEIGHT
                            load_core_sel  <= weight_core_sel_reg;
                            load_broadcast <= 1'b0;
                            load_valid     <= 1'b1;
                        end
                    endcase
                end

                // 5. Bias RAM Window (0x8000 - 0x8FFF)
                // 1KB per core: bits [11:10] = Core ID (0..3)
                // Bits [9:4] = quarter address ({row[3:0], quarter[1:0]})
                // Bits [3:2] = word index (0..3)
                else if (axi_awaddr_reg[15:12] == 4'h8) begin
                    case (axi_awaddr_reg[3:2])
                        2'd0: bias_staging_buf[31:0]  <= s_axi_wdata;
                        2'd1: bias_staging_buf[63:32] <= s_axi_wdata;
                        2'd2: bias_staging_buf[95:64] <= s_axi_wdata;
                        2'd3: begin
                            case (axi_awaddr_reg[11:10])
                                2'd0: begin
                                    bias_we_0      <= 1'b1;
                                    bias_wr_addr_0 <= axi_awaddr_reg[9:4];
                                    bias_wdata_0   <= {s_axi_wdata, bias_staging_buf[95:0]};
                                end
                                2'd1: begin
                                    bias_we_1      <= 1'b1;
                                    bias_wr_addr_1 <= axi_awaddr_reg[9:4];
                                    bias_wdata_1   <= {s_axi_wdata, bias_staging_buf[95:0]};
                                end
                                2'd2: begin
                                    bias_we_2      <= 1'b1;
                                    bias_wr_addr_2 <= axi_awaddr_reg[9:4];
                                    bias_wdata_2   <= {s_axi_wdata, bias_staging_buf[95:0]};
                                end
                                2'd3: begin
                                    bias_we_3      <= 1'b1;
                                    bias_wr_addr_3 <= axi_awaddr_reg[9:4];
                                    bias_wdata_3   <= {s_axi_wdata, bias_staging_buf[95:0]};
                                end
                            endcase
                        end
                    endcase
                end
            end else if (s_axi_bvalid && s_axi_bready) begin
                s_axi_bvalid <= 1'b0;
                aw_en        <= 1'b1;
            end
        end
    end

    // --------------------------------------------------------------------------
    // AXI4-Lite Read Transaction Handling
    // --------------------------------------------------------------------------
    reg [C_S_AXI_ADDR_WIDTH-1:0] axi_araddr_reg;

    // activation-RAM read windows: V3 64 KiB (bit 16) or V2 0xC000 alias
    wire ar_is_act  = s_axi_araddr[16]   || (s_axi_araddr[15:14]   == 2'b11);
    wire reg_is_act = axi_araddr_reg[16] || (axi_araddr_reg[15:14] == 2'b11);

    always @(posedge s_axi_aclk or negedge s_axi_aresetn) begin
        if (!s_axi_aresetn) begin
            s_axi_arready  <= 1'b0;
            s_axi_rvalid   <= 1'b0;
            s_axi_rresp    <= 2'b00;
            s_axi_rdata    <= 32'd0;
            axi_araddr_reg <= {C_S_AXI_ADDR_WIDTH{1'b0}};
            host_act_rd_en   <= 1'b0;
            host_act_rd_addr <= 0;
            rd_pend          <= 1'b0;
        end else begin
            // ARREADY Handshake
            if (~s_axi_arready && s_axi_arvalid) begin
                s_axi_arready  <= 1'b1;
                axi_araddr_reg <= s_axi_araddr;
                // Full-RAM window read: present the row address to BRAM now so the data is
                // registered by the time (two clocks later) the response word is selected.
                if (ar_is_act) begin
                    host_act_rd_en   <= 1'b1;
                    host_act_rd_addr <= s_axi_araddr[16] ? s_axi_araddr[15:4]
                                                         : legacy_act_row(s_axi_araddr[13:4]);
                end
            end else begin
                s_axi_arready  <= 1'b0;
            end

            // RVALID & RDATA generation
            if (rd_pend) begin
                // Stage 2 of an ACT-window read: BRAM output register now holds the row.
                rd_pend      <= 1'b0;
                s_axi_rvalid <= 1'b1;
                s_axi_rresp  <= 2'b00; // OKAY
                case (axi_araddr_reg[3:2])
                    2'd0: s_axi_rdata <= host_act_rd_data[31:0];
                    2'd1: s_axi_rdata <= host_act_rd_data[63:32];
                    2'd2: s_axi_rdata <= host_act_rd_data[95:64];
                    2'd3: s_axi_rdata <= host_act_rd_data[127:96];
                endcase
            end else if (s_axi_arready && ~s_axi_rvalid && reg_is_act) begin
                // Stage 1: BRAM sampled host_act_rd_addr on this edge; release the address mux
                // (core 0 gets its own read address back) and wait one more clock for the data.
                rd_pend        <= 1'b1;
                host_act_rd_en <= 1'b0;
            end else if (s_axi_arready && ~s_axi_rvalid) begin
                s_axi_rvalid <= 1'b1;
                s_axi_rresp  <= 2'b00; // OKAY

                // Control / Status / Result / GAP 4 Logits Registers (0x0000 - 0x00FF)
                if (axi_araddr_reg[15:8] == 8'h00) begin
                    case (axi_araddr_reg[7:0])
                        8'h00: s_axi_rdata <= {30'd0, soft_reset, acc_start};
                        8'h04: s_axi_rdata <= {29'd0, acc_done, acc_busy, done_latched};
                        8'h08: s_axi_rdata <= acc_class_id_out;
                        8'h0C: s_axi_rdata <= cycle_count;
                        8'h10: s_axi_rdata <= winning_logit_out; // True winning signed logit
                        8'h14: s_axi_rdata <= {28'd0, acc_core_done_bus};
                        8'h18: s_axi_rdata <= 32'h00030000; // Version 3.0.0
                        8'h1C: s_axi_rdata <= 32'hAC710003; // CAPS: 0xC000 V2 alias + 0x1_0000 64 KiB window
                        8'h20: s_axi_rdata <= {30'd0, dbg_core_sel_reg};
                        8'h24: s_axi_rdata <= {22'd0, host_rd_addr_reg};
                        8'h28: s_axi_rdata <= {30'd0, weight_core_sel_reg};
                        8'h2C: s_axi_rdata <= {24'd0, num_classes_reg, 2'd0, argmin_force_reg, act_wide_mode_reg};
                        8'h5C: s_axi_rdata <= {29'd0, argmin_active, pool_active, act_bank_state};

                        // Individual Class Logits (Sign-extended 32-bit INT8 scores)
                        8'h30: s_axi_rdata <= {{24{class_logit_0[7]}}, class_logit_0};
                        8'h34: s_axi_rdata <= {{24{class_logit_1[7]}}, class_logit_1};
                        8'h38: s_axi_rdata <= {{24{class_logit_2[7]}}, class_logit_2};
                        8'h3C: s_axi_rdata <= {{24{class_logit_3[7]}}, class_logit_3};
                        8'h40: s_axi_rdata <= {{24{class_logit_4[7]}}, class_logit_4};
                        8'h44: s_axi_rdata <= {{24{class_logit_5[7]}}, class_logit_5};
                        8'h48: s_axi_rdata <= {{24{class_logit_6[7]}}, class_logit_6};
                        8'h4C: s_axi_rdata <= {{24{class_logit_7[7]}}, class_logit_7};
                        8'h50: s_axi_rdata <= {{24{class_logit_8[7]}}, class_logit_8};
                        8'h54: s_axi_rdata <= {{24{class_logit_9[7]}}, class_logit_9};

                        default: s_axi_rdata <= 32'hDEADBEEF;
                    endcase
                end

                // Tile Readback Window (0x2000 - 0x203F)
                // Read 128-bit debug tile row selected by DBG_CORE / DBG_ADDR
                else if (axi_araddr_reg[15:8] == 8'h20) begin
                    case (axi_araddr_reg[3:2])
                        2'd0: s_axi_rdata <= dbg_tile_row[31:0];
                        2'd1: s_axi_rdata <= dbg_tile_row[63:32];
                        2'd2: s_axi_rdata <= dbg_tile_row[95:64];
                        2'd3: s_axi_rdata <= dbg_tile_row[127:96];
                    endcase
                end

                else begin
                    s_axi_rdata <= 32'd0;
                end
            end else if (s_axi_rvalid && s_axi_rready) begin
                s_axi_rvalid <= 1'b0;
            end
        end
    end

endmodule
