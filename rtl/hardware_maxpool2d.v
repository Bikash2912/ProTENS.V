`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

// ============================================================================
// hardware_maxpool2d.v  -  ProTENS-V V3 (Updated: 2x2 & 3x3 MaxPool Support)
// ============================================================================
// Universal 2x2 / 3x3 with stride-2 MaxPool on the streaming activation path.
//
// Connected to the taps of streaming_line_buffer.
// When mode_3x3 == 0 (default):
//     Computes max( P(y-1,x-1), P(y-1,x), P(y,x-1), P(y,x) )
//     Fires on odd x and odd y (2x2 non-overlapping stride 2).
// When mode_3x3 == 1 (MTCNN mode):
//     Computes max over 3x3 spatial window (9 taps)
//     Fires on even x >= 2 and even y >= 2 (stride 2).
//
// Purely combinational evaluation: zero added latency cycles.
// ============================================================================

module hardware_maxpool2d #(
    parameter LANES  = `WARP_SIZE,      // parallel channels (INT8 lanes)
    parameter DATA_W = `DATA_W,         // 8-bit signed activations
    parameter CNT_W  = `POOL_W_BITS,
    parameter OFF_W  = `ACT_OFF_W
)(
    input  wire                     clk,
    input  wire                     reset,
    input  wire                     mode_3x3,   // 0 = 2x2 (stride 2), 1 = 3x3 (stride 2)
    input  wire                     in_valid,
    input  wire [CNT_W-1:0]         x,          // coordinates of the incoming pixel
    input  wire [CNT_W-1:0]         y,
    input  wire [CNT_W-1:0]         w,          // row width in use
    input  wire [OFF_W-1:0]         cfg_base,   // pooled-map base offset

    input  wire [LANES*DATA_W-1:0]  p00,        // P(y-1, x-1) [tap_y1_d]
    input  wire [LANES*DATA_W-1:0]  p01,        // P(y-1, x  ) [tap_y1]
    input  wire [LANES*DATA_W-1:0]  p10,        // P(y  , x-1) [tap_y0_d]
    input  wire [LANES*DATA_W-1:0]  p11,        // P(y  , x  ) [tap_y0]
    input  wire [LANES*DATA_W-1:0]  p20,        // P(y-2, x-1) [tap_y2_d]
    input  wire [LANES*DATA_W-1:0]  p21,        // P(y-2, x  ) [tap_y2]

    output wire                     pool_emit,  // a pooled pixel is ready this cycle
    output wire [OFF_W-1:0]         pool_addr,
    output wire [LANES*DATA_W-1:0]  pool_data
);

    // Second horizontal delay to capture column x-2 for 3x3 pooling
    reg [LANES*DATA_W-1:0] p00_d, p10_d, p20_d;
    always @(posedge clk or posedge reset) begin
        if (reset) begin
            p00_d <= {LANES*DATA_W{1'b0}};
            p10_d <= {LANES*DATA_W{1'b0}};
            p20_d <= {LANES*DATA_W{1'b0}};
        end else if (in_valid) begin
            p00_d <= p00;
            p10_d <= p10;
            p20_d <= p20;
        end
    end

    // ---- comparator tree: 2x2 and 3x3 per lane ----------------------------
    wire [LANES*DATA_W-1:0] pool_data_2x2;
    wire [LANES*DATA_W-1:0] pool_data_3x3;

    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : gen_lane
            // 2x2 window taps: (y-1, x-1), (y-1, x), (y, x-1), (y, x)
            wire signed [DATA_W-1:0] a = p00[g*DATA_W +: DATA_W];
            wire signed [DATA_W-1:0] b = p01[g*DATA_W +: DATA_W];
            wire signed [DATA_W-1:0] c = p10[g*DATA_W +: DATA_W];
            wire signed [DATA_W-1:0] d = p11[g*DATA_W +: DATA_W];
            wire signed [DATA_W-1:0] m_top = (a > b) ? a : b;
            wire signed [DATA_W-1:0] m_bot = (c > d) ? c : d;
            assign pool_data_2x2[g*DATA_W +: DATA_W] = (m_top > m_bot) ? m_top : m_bot;

            // 3x3 window taps:
            // Row y-2: p20_d (x-2), p20 (x-1), p21 (x)
            // Row y-1: p00_d (x-2), p00 (x-1), p01 (x)
            // Row y:   p10_d (x-2), p10 (x-1), p11 (x)
            wire signed [DATA_W-1:0] r2_0 = p20_d[g*DATA_W +: DATA_W];
            wire signed [DATA_W-1:0] r2_1 = p20[g*DATA_W +: DATA_W];
            wire signed [DATA_W-1:0] r2_2 = p21[g*DATA_W +: DATA_W];
            wire signed [DATA_W-1:0] r1_0 = p00_d[g*DATA_W +: DATA_W];
            wire signed [DATA_W-1:0] r1_1 = a;
            wire signed [DATA_W-1:0] r1_2 = b;
            wire signed [DATA_W-1:0] r0_0 = p10_d[g*DATA_W +: DATA_W];
            wire signed [DATA_W-1:0] r0_1 = c;
            wire signed [DATA_W-1:0] r0_2 = d;

            wire signed [DATA_W-1:0] m_r2_ab = (r2_0 > r2_1) ? r2_0 : r2_1;
            wire signed [DATA_W-1:0] m_r2    = (m_r2_ab > r2_2) ? m_r2_ab : r2_2;

            wire signed [DATA_W-1:0] m_r1_ab = (r1_0 > r1_1) ? r1_0 : r1_1;
            wire signed [DATA_W-1:0] m_r1    = (m_r1_ab > r1_2) ? m_r1_ab : r1_2;

            wire signed [DATA_W-1:0] m_r0_ab = (r0_0 > r0_1) ? r0_0 : r0_1;
            wire signed [DATA_W-1:0] m_r0    = (m_r0_ab > r0_2) ? m_r0_ab : r0_2;

            wire signed [DATA_W-1:0] m_r01   = (m_r0 > m_r1) ? m_r0 : m_r1;
            assign pool_data_3x3[g*DATA_W +: DATA_W] = (m_r01 > m_r2) ? m_r01 : m_r2;
        end
    endgenerate

    assign pool_data = mode_3x3 ? pool_data_3x3 : pool_data_2x2;

    // ---- Window control & Address Calculation ------------------------------
    // 2x2 mode: fires on odd x / odd y
    wire pool_emit_2x2 = in_valid && x[0] && y[0];
    wire [CNT_W-1:0] half_w = w >> 1;
    wire [CNT_W-1:0] oy_2x2 = y >> 1;
    wire [CNT_W-1:0] ox_2x2 = x >> 1;
    wire [2*CNT_W-1:0] row_base_2x2 = oy_2x2 * half_w;
    wire [OFF_W+1:0] addr_2x2 = {2'b00, cfg_base} + row_base_2x2 + ox_2x2;

    // 3x3 mode with stride 2 (e.g. MTCNN R-Net/O-Net):
    // Window (0..2), (2..4), ... bottom-right corner at x=2, 4, 6... (even x, even y >= 2)
    wire pool_emit_3x3 = in_valid && (x >= 2) && (y >= 2) && (!x[0]) && (!y[0]);
    wire [CNT_W-1:0] out_w_3x3 = (w >= 3) ? (((w - 3) >> 1) + 1'b1) : {CNT_W{1'b0}};
    wire [CNT_W-1:0] oy_3x3 = (y - 2) >> 1;
    wire [CNT_W-1:0] ox_3x3 = (x - 2) >> 1;
    wire [2*CNT_W-1:0] row_base_3x3 = oy_3x3 * out_w_3x3;
    wire [OFF_W+1:0] addr_3x3 = {2'b00, cfg_base} + row_base_3x3 + ox_3x3;

    assign pool_emit = mode_3x3 ? pool_emit_3x3 : pool_emit_2x2;
    wire [OFF_W+1:0] addr_selected = mode_3x3 ? addr_3x3 : addr_2x2;
    assign pool_addr = addr_selected[OFF_W-1:0];

endmodule
