`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

// ============================================================================
// shared_activation_ram.v  -  ProTENS-V V3
// 64 KiB Double-Buffered Ping-Pong Activation RAM (+ streaming MaxPool tap)
// ============================================================================
//
// PHYSICAL ORGANISATION
//   Two independent 32 KiB banks, bank_0 and bank_1, each 2048 rows x 128 bit.
//   As in V2, every bank is replicated once per core (4 coherent replicas) so
//   that four cores can read four different rows in the same cycle through
//   their own read port, while all writes are broadcast to every replica.
//   Each bank replica is a true-dual-port BRAM:
//     Port A : synchronous read  (core i read / host read on replica 0)
//     Port B : byte-masked write + residual read-back (single address bus)
//   BRAM cost: 4 replicas x 2 banks x 8 RAMB36 = 64 RAMB36 (of 140 on XC7Z020).
//
// HARDWARE PING-PONG BANK SELECTOR
//   bank_toggle_reg selects the role of each bank:
//       bank_toggle_reg == 0 : bank_0 = READ (layer input),  bank_1 = WRITE (output)
//       bank_toggle_reg == 1 : bank_1 = READ (layer input),  bank_0 = WRITE (output)
//   - cleared by bank_reset (kernel start) so every run begins reading bank_0
//   - flipped by layer_toggle, a 1-cycle pulse raised by core 0 when the LAST
//     drain of a layer (SYS_DRAIN with SYSDRAIN_TOGGLE_FLAG) has retired.
//     The pulse is issued in the cycle that write lands, so the flip takes
//     effect on the next cycle exactly like V2's per-core bank_sel.
//   Cores therefore present LOGICAL row offsets only (ACT_OFF_W bits):
//     act_rd_addr_i  : offset inside the current READ  bank
//     act_wr_addr_i  : offset inside the current WRITE bank
//   and a whole multi-layer model runs back-to-back on chip, with no host
//   transfer between layers.
//   The host uses RAW addresses (ACT_ADDR_W bits, MSB = physical bank) and
//   can read bank_state to find the bank holding the final layer output.
//
// STREAMING MAXPOOL (POOL mode, configured by OP_POOL_CONFIG via core 0)
//   When pool_en is set, every merged core write (one full 128-bit pixel per
//   cycle, all four cores in lockstep) is pushed through streaming_line_buffer
//   -> hardware_maxpool2d instead of being written.  On odd (x,y) the pooled
//   pixel is written in the SAME cycle to the write bank at
//   pool_base + (y/2)*(W/2) + x/2.  The un-pooled map is never stored, so
//   pooling adds no cycles and no host round-trip.
// ============================================================================

module shared_activation_ram #(
    parameter OFF_W      = `ACT_OFF_W,            // 11: 2048 rows per bank
    parameter LANES      = `WARP_SIZE,
    parameter DATA_W     = `DATA_W,
    parameter ROW_W      = LANES * DATA_W,
    parameter POOL_MAX_W = `POOL_MAX_W,
    parameter INPUT_FILE = ""                     // preloads bank_0 (simulation / BRAM init)
)(
    input  wire                   clk,
    input  wire                   reset,

    // ---- Ping-pong control ----
    input  wire                   bank_reset,     // kernel start: bank_0 becomes the READ bank
    input  wire                   layer_toggle,   // end of layer: swap READ / WRITE banks
    input  wire                   host_bank_we,   // host override (idle only)
    input  wire                   host_bank_val,
    output reg                    bank_state,     // = bank_toggle_reg (physical READ bank)

    // ---- Streaming MaxPool configuration (from core 0's OP_POOL_CONFIG) ----
    input  wire                   pool_cfg_we,
    input  wire                   pool_cfg_en,
    input  wire [`POOL_W_BITS-1:0] pool_cfg_w,
    input  wire [OFF_W-1:0]       pool_cfg_base,
    input  wire                   pool_cfg_mode,   // V3: 0 = 2x2, 1 = 3x3 (MTCNN)
    output wire                   pool_active,

    // ---- Streaming Global Average Pool configuration (OP_GAP_CONFIG via core 0) ----
    input  wire                   gap_cfg_we,
    input  wire [`GAP_CFG_W-1:0]  gap_cfg_bus,     // {en, n[9:0], m0[15:0], base[10:0]}

    // ---- Core 0 Activation Port (logical offsets) ----
    input  wire [OFF_W-1:0]       act_rd_addr_0,
    output wire [ROW_W-1:0]       act_rd_data_0,
    input  wire                   act_wr_en_0,
    input  wire [OFF_W-1:0]       act_wr_addr_0,
    input  wire [ROW_W-1:0]       act_wr_data_0,
    input  wire [LANES-1:0]       act_wr_mask_0,
    output wire [ROW_W-1:0]       act_wr_rdata_0,

    // ---- Core 1 Activation Port ----
    input  wire [OFF_W-1:0]       act_rd_addr_1,
    output wire [ROW_W-1:0]       act_rd_data_1,
    input  wire                   act_wr_en_1,
    input  wire [OFF_W-1:0]       act_wr_addr_1,
    input  wire [ROW_W-1:0]       act_wr_data_1,
    input  wire [LANES-1:0]       act_wr_mask_1,
    output wire [ROW_W-1:0]       act_wr_rdata_1,

    // ---- Core 2 Activation Port ----
    input  wire [OFF_W-1:0]       act_rd_addr_2,
    output wire [ROW_W-1:0]       act_rd_data_2,
    input  wire                   act_wr_en_2,
    input  wire [OFF_W-1:0]       act_wr_addr_2,
    input  wire [ROW_W-1:0]       act_wr_data_2,
    input  wire [LANES-1:0]       act_wr_mask_2,
    output wire [ROW_W-1:0]       act_wr_rdata_2,

    // ---- Core 3 Activation Port ----
    input  wire [OFF_W-1:0]       act_rd_addr_3,
    output wire [ROW_W-1:0]       act_rd_data_3,
    input  wire                   act_wr_en_3,
    input  wire [OFF_W-1:0]       act_wr_addr_3,
    input  wire [ROW_W-1:0]       act_wr_data_3,
    input  wire [LANES-1:0]       act_wr_mask_3,
    output wire [ROW_W-1:0]       act_wr_rdata_3,

    // ---- Host Direct Port (RAW addresses: {bank, offset}) ----
    input  wire                   host_wr_en,
    input  wire [OFF_W:0]         host_wr_addr,
    input  wire [ROW_W-1:0]       host_wr_data,
    input  wire [LANES-1:0]       host_wr_mask,
    input  wire                   host_rd_en,     // overrides core 0's read port for 1 cycle
    input  wire [OFF_W:0]         host_rd_addr,
    output wire [ROW_W-1:0]       host_rd_data    // valid 1 clock after host_rd_en
);

    localparam BANK_ROWS = (1 << OFF_W);
    localparam NREP      = 4;

    // ========================================================================
    // Ping-pong bank toggle register
    // ========================================================================
    always @(posedge clk or posedge reset) begin
        if (reset)              bank_state <= 1'b0;
        else if (bank_reset)    bank_state <= 1'b0;
        else if (layer_toggle)  bank_state <= ~bank_state;
        else if (host_bank_we)  bank_state <= host_bank_val;
    end

    wire rd_bank = bank_state;      // READ  (input)  bank of the current layer
    wire wr_bank = ~bank_state;     // WRITE (output) bank of the current layer

    // ========================================================================
    // Merge the four cores' byte-lane writes (cores drain in lockstep)
    // ========================================================================
    wire [ROW_W-1:0] core_wr_data;
    wire [LANES-1:0] core_wr_mask;
    wire             core_wr_en = act_wr_en_0 | act_wr_en_1 | act_wr_en_2 | act_wr_en_3;
    wire [OFF_W-1:0] core_wr_addr = act_wr_en_0 ? act_wr_addr_0 :
                                    act_wr_en_1 ? act_wr_addr_1 :
                                    act_wr_en_2 ? act_wr_addr_2 : act_wr_addr_3;

    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : gen_lane_mux
            assign core_wr_data[g*DATA_W +: DATA_W] =
                (act_wr_en_0 && act_wr_mask_0[g]) ? act_wr_data_0[g*DATA_W +: DATA_W] :
                (act_wr_en_1 && act_wr_mask_1[g]) ? act_wr_data_1[g*DATA_W +: DATA_W] :
                (act_wr_en_2 && act_wr_mask_2[g]) ? act_wr_data_2[g*DATA_W +: DATA_W] :
                (act_wr_en_3 && act_wr_mask_3[g]) ? act_wr_data_3[g*DATA_W +: DATA_W] : {DATA_W{1'b0}};
            assign core_wr_mask[g] =
                (act_wr_en_0 && act_wr_mask_0[g]) | (act_wr_en_1 && act_wr_mask_1[g]) |
                (act_wr_en_2 && act_wr_mask_2[g]) | (act_wr_en_3 && act_wr_mask_3[g]);
        end
    endgenerate

    // ========================================================================
    // Streaming MaxPool on the write path
    // ========================================================================
    reg              pool_en_reg;
    reg              pool_mode_reg;
    reg [OFF_W-1:0]  pool_base_reg;
    assign pool_active = pool_en_reg;

    always @(posedge clk or posedge reset) begin
        if (reset) begin
            pool_en_reg   <= 1'b0;
            pool_mode_reg <= 1'b0;
            pool_base_reg <= {OFF_W{1'b0}};
        end else if (bank_reset) begin
            pool_en_reg   <= 1'b0;          // every run starts with pooling off
            pool_mode_reg <= 1'b0;
        end else if (pool_cfg_we) begin
            pool_en_reg   <= pool_cfg_en;
            pool_mode_reg <= pool_cfg_mode;
            pool_base_reg <= pool_cfg_base;
        end
    end

    wire                    lb_valid = pool_en_reg & core_wr_en & ~host_wr_en;
    wire [ROW_W-1:0]        lb_y0, lb_y1, lb_y2, lb_y0_d, lb_y1_d, lb_y2_d;
    wire [`POOL_W_BITS-1:0] lb_x, lb_y, lb_w;

    streaming_line_buffer #(
        .DATA_W(ROW_W), .MAX_W(POOL_MAX_W), .CNT_W(`POOL_W_BITS)
    ) line_buf (
        .clk(clk), .reset(reset),
        .clear(pool_cfg_we), .cfg_w(pool_cfg_w),
        .in_valid(lb_valid), .in_px(core_wr_data),
        .tap_y0(lb_y0), .tap_y1(lb_y1), .tap_y2(lb_y2),
        .tap_y0_d(lb_y0_d), .tap_y1_d(lb_y1_d), .tap_y2_d(lb_y2_d),
        .tap_x(lb_x), .tap_y(lb_y), .w_eff(lb_w)
    );

    wire             pool_emit;
    wire [OFF_W-1:0] pool_addr;
    wire [ROW_W-1:0] pool_data;

    hardware_maxpool2d #(
        .LANES(LANES), .DATA_W(DATA_W), .CNT_W(`POOL_W_BITS), .OFF_W(OFF_W)
    ) maxpool (
        .clk(clk), .reset(reset), .mode_3x3(pool_mode_reg),
        .in_valid(lb_valid), .x(lb_x), .y(lb_y), .w(lb_w), .cfg_base(pool_base_reg),
        .p00(lb_y1_d), .p01(lb_y1), .p10(lb_y0_d), .p11(lb_y0),
        .p20(lb_y2_d), .p21(lb_y2),
        .pool_emit(pool_emit), .pool_addr(pool_addr), .pool_data(pool_data)
    );

    // ========================================================================
    // Streaming Global Average Pool on the write path (V3 Phase 4)
    // ========================================================================
    reg              gap_en_reg;
    reg [9:0]        gap_n_reg;
    reg [15:0]       gap_m0_reg;
    reg [OFF_W-1:0]  gap_base_reg;
    always @(posedge clk or posedge reset) begin
        if (reset) begin
            gap_en_reg <= 1'b0; gap_n_reg <= 10'd2; gap_m0_reg <= 16'd0; gap_base_reg <= {OFF_W{1'b0}};
        end else if (bank_reset) begin
            gap_en_reg <= 1'b0;             // every run starts with GAP off
        end else if (gap_cfg_we) begin
            {gap_en_reg, gap_n_reg, gap_m0_reg, gap_base_reg} <= gap_cfg_bus;
        end
    end
    // FIX: when MaxPool is also enabled, GAP consumes the POOLED stream
    // (conv -> maxpool -> GAP in one pass), so no separate pass-through layer
    // is needed to feed GAP. With pool off, GAP still sees raw core drains.
    wire             gap_src_valid = pool_en_reg ? pool_emit : core_wr_en;
    wire [ROW_W-1:0] gap_src_px    = pool_en_reg ? pool_data : core_wr_data;
    wire             gap_valid = gap_en_reg & gap_src_valid & ~host_wr_en;
    wire             gap_emit;
    wire [OFF_W-1:0] gap_addr;
    wire [ROW_W-1:0] gap_data;
    hardware_gap #(.LANES(LANES), .DATA_W(DATA_W), .OFF_W(OFF_W)) gap_unit (
        .clk(clk), .reset(reset), .clear(gap_cfg_we),
        .cfg_n(gap_n_reg), .cfg_m0(gap_m0_reg), .cfg_base(gap_base_reg),
        .in_valid(gap_valid), .in_px(gap_src_px),
        .gap_emit(gap_emit), .gap_addr(gap_addr), .gap_data(gap_data)
    );

    // ========================================================================
    // Final write-port source: host > pooled pixel > raw core drain
    // ========================================================================
    wire             fin_wr_en   = host_wr_en ? 1'b1 :
                                   gap_en_reg  ? gap_emit :
                                   pool_en_reg ? pool_emit : core_wr_en;
    wire [OFF_W-1:0] fin_wr_addr = host_wr_en ? host_wr_addr[OFF_W-1:0] :
                                   gap_en_reg  ? gap_addr :
                                   pool_en_reg ? pool_addr : core_wr_addr;
    wire             fin_wr_bank = host_wr_en ? host_wr_addr[OFF_W] : wr_bank;
    wire [ROW_W-1:0] fin_wr_data = host_wr_en ? host_wr_data :
                                   gap_en_reg  ? gap_data :
                                   pool_en_reg ? pool_data : core_wr_data;
    wire [LANES-1:0] fin_wr_mask = host_wr_en ? host_wr_mask :
                                   (gap_en_reg | pool_en_reg) ? {LANES{1'b1}} : core_wr_mask;

    // ========================================================================
    // Bank replicas (one pair of 32 KiB banks per core read port)
    // ========================================================================
    wire [NREP*OFF_W-1:0] rd_addr_bus = {act_rd_addr_3, act_rd_addr_2, act_rd_addr_1, act_rd_addr_0};
    wire [NREP*OFF_W-1:0] wr_addr_bus = {act_wr_addr_3, act_wr_addr_2, act_wr_addr_1, act_wr_addr_0};
    wire [NREP*ROW_W-1:0] rd_data_bus;
    wire [NREP*ROW_W-1:0] wr_rdata_bus;

    genvar r;
    generate
        for (r = 0; r < NREP; r = r + 1) begin : rep
            (* ram_style = "block" *) reg [ROW_W-1:0] bank_0 [0:BANK_ROWS-1];
            (* ram_style = "block" *) reg [ROW_W-1:0] bank_1 [0:BANK_ROWS-1];

            reg [ROW_W-1:0] q0_a, q1_a, q0_b, q1_b;
            reg             a_sel_q, b_sel_q;
            integer         b0, b1, ii;

            // Port A: replica 0 is borrowed by the host for one cycle per read
            wire             host_here = (r == 0) && host_rd_en;
            wire [OFF_W-1:0] pa_addr   = host_here ? host_rd_addr[OFF_W-1:0] : rd_addr_bus[r*OFF_W +: OFF_W];
            wire             pa_bank   = host_here ? host_rd_addr[OFF_W]     : rd_bank;

            // Port B: single address bus - write address while writing,
            // otherwise this core's residual read-back address (write bank)
            wire [OFF_W-1:0] pb_addr   = fin_wr_en ? fin_wr_addr : wr_addr_bus[r*OFF_W +: OFF_W];

            initial begin
                for (ii = 0; ii < BANK_ROWS; ii = ii + 1) begin
                    bank_0[ii] = {ROW_W{1'b0}};
                    bank_1[ii] = {ROW_W{1'b0}};
                end
                if (INPUT_FILE != "") $readmemh(INPUT_FILE, bank_0);
            end

            // ---- bank_0 (true dual port) ----
            always @(posedge clk) begin
                q0_a <= bank_0[pa_addr];
                if (fin_wr_en && (fin_wr_bank == 1'b0)) begin
                    for (b0 = 0; b0 < LANES; b0 = b0 + 1)
                        if (fin_wr_mask[b0])
                            bank_0[pb_addr][b0*DATA_W +: DATA_W] <= fin_wr_data[b0*DATA_W +: DATA_W];
                end
                q0_b <= bank_0[pb_addr];
            end

            // ---- bank_1 (true dual port) ----
            always @(posedge clk) begin
                q1_a <= bank_1[pa_addr];
                if (fin_wr_en && (fin_wr_bank == 1'b1)) begin
                    for (b1 = 0; b1 < LANES; b1 = b1 + 1)
                        if (fin_wr_mask[b1])
                            bank_1[pb_addr][b1*DATA_W +: DATA_W] <= fin_wr_data[b1*DATA_W +: DATA_W];
                end
                q1_b <= bank_1[pb_addr];
            end

            // bank selects registered alongside the synchronous read data
            always @(posedge clk) begin
                a_sel_q <= pa_bank;
                b_sel_q <= wr_bank;
            end

            assign rd_data_bus [r*ROW_W +: ROW_W] = a_sel_q ? q1_a : q0_a;
            assign wr_rdata_bus[r*ROW_W +: ROW_W] = b_sel_q ? q1_b : q0_b;
        end
    endgenerate

    assign act_rd_data_0  = rd_data_bus [0*ROW_W +: ROW_W];
    assign act_rd_data_1  = rd_data_bus [1*ROW_W +: ROW_W];
    assign act_rd_data_2  = rd_data_bus [2*ROW_W +: ROW_W];
    assign act_rd_data_3  = rd_data_bus [3*ROW_W +: ROW_W];
    assign act_wr_rdata_0 = wr_rdata_bus[0*ROW_W +: ROW_W];
    assign act_wr_rdata_1 = wr_rdata_bus[1*ROW_W +: ROW_W];
    assign act_wr_rdata_2 = wr_rdata_bus[2*ROW_W +: ROW_W];
    assign act_wr_rdata_3 = wr_rdata_bus[3*ROW_W +: ROW_W];
    assign host_rd_data   = act_rd_data_0;

endmodule
