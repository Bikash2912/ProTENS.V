`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

// ============================================================================
// streaming_line_buffer.v  -  ProTENS-V V3 (NEW)
// ============================================================================
// Two-line FIFO for raster-order pixel streams.  Each "pixel" is one full
// 128-bit activation row (16 INT8 channels, channel c in byte c).
//
// As pixel P(y,x) arrives (in_valid), the following taps are available
// COMBINATIONALLY in the same cycle (zero added latency):
//
//     tap_y0   = P(y  , x  )   (the incoming pixel itself)
//     tap_y1   = P(y-1, x  )   (line FIFO 1)
//     tap_y2   = P(y-2, x  )   (line FIFO 2)
//     tap_y0_d = P(y  , x-1)   (1-pixel horizontal delay)
//     tap_y1_d = P(y-1, x-1)
//     tap_y2_d = P(y-2, x-1)
//     tap_x / tap_y = coordinates (x, y) of the incoming pixel
//
// 2x2 windows use {y0,y0_d,y1,y1_d}; 3x3 windows additionally need a second
// horizontal delay, which the consumer can add (the 3 vertical taps are here).
//
// The two FIFOs are length-W circular buffers indexed by x (functionally a
// W-deep shift register: line1[x] always holds row y-1, line2[x] row y-2),
// which maps to distributed LUT-RAM instead of W*128 shift flip-flops.
// W is programmable at run time (cfg_w) up to the MAX_W parameter.
//
// Taps that reach above row 0 or left of column 0 hold stale data; the
// consumer gates on tap_x / tap_y (hardware_maxpool2d only fires on odd x
// and odd y, where all four 2x2 taps are valid).
// ============================================================================

module streaming_line_buffer #(
    parameter DATA_W = `WARP_SIZE * `DATA_W,   // 128-bit pixel (16 x INT8)
    parameter MAX_W  = `POOL_MAX_W,            // FIFO depth (max row width)
    parameter CNT_W  = `POOL_W_BITS            // x / y / W counter width
)(
    input  wire              clk,
    input  wire              reset,

    // configuration (clear also restarts the raster at (0,0))
    input  wire              clear,
    input  wire [CNT_W-1:0]  cfg_w,            // row width W (0 or > MAX_W => MAX_W)

    // pixel stream
    input  wire              in_valid,
    input  wire [DATA_W-1:0] in_px,

    // taps (combinational w.r.t. in_px; valid while in_valid is high)
    output wire [DATA_W-1:0] tap_y0,
    output wire [DATA_W-1:0] tap_y1,
    output wire [DATA_W-1:0] tap_y2,
    output reg  [DATA_W-1:0] tap_y0_d,
    output reg  [DATA_W-1:0] tap_y1_d,
    output reg  [DATA_W-1:0] tap_y2_d,
    output reg  [CNT_W-1:0]  tap_x,
    output reg  [CNT_W-1:0]  tap_y,
    output wire [CNT_W-1:0]  w_eff             // width actually in use
);

    (* ram_style = "distributed" *) reg [DATA_W-1:0] line1 [0:MAX_W-1];
    (* ram_style = "distributed" *) reg [DATA_W-1:0] line2 [0:MAX_W-1];

    localparam [CNT_W-1:0] MAX_W_C = MAX_W;

    reg [CNT_W-1:0] w_reg;
    assign w_eff = w_reg;

    // runtime width, clamped to the physical FIFO depth
    wire [CNT_W-1:0] w_clamped = ((cfg_w == {CNT_W{1'b0}}) || (cfg_w > MAX_W_C)) ?
                                 MAX_W_C : cfg_w;

    assign tap_y0 = in_px;
    assign tap_y1 = line1[tap_x];
    assign tap_y2 = line2[tap_x];

    integer i;
    initial begin
        for (i = 0; i < MAX_W; i = i + 1) begin
            line1[i] = {DATA_W{1'b0}};
            line2[i] = {DATA_W{1'b0}};
        end
    end

    // FIFO storage (no reset on LUT-RAM)
    always @(posedge clk) begin
        if (in_valid && !clear) begin
            line2[tap_x] <= line1[tap_x];
            line1[tap_x] <= in_px;
        end
    end

    // coordinates and horizontal delay taps
    always @(posedge clk or posedge reset) begin
        if (reset) begin
            w_reg    <= MAX_W_C;
            tap_x    <= {CNT_W{1'b0}};
            tap_y    <= {CNT_W{1'b0}};
            tap_y0_d <= {DATA_W{1'b0}};
            tap_y1_d <= {DATA_W{1'b0}};
            tap_y2_d <= {DATA_W{1'b0}};
        end else if (clear) begin
            w_reg    <= w_clamped;
            tap_x    <= {CNT_W{1'b0}};
            tap_y    <= {CNT_W{1'b0}};
        end else if (in_valid) begin
            tap_y0_d <= tap_y0;
            tap_y1_d <= tap_y1;
            tap_y2_d <= tap_y2;
            if (tap_x == w_reg - 1'b1) begin
                tap_x <= {CNT_W{1'b0}};
                tap_y <= tap_y + 1'b1;
            end else begin
                tap_x <= tap_x + 1'b1;
            end
        end
    end

endmodule
