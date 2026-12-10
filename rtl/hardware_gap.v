`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

// ============================================================================
// hardware_gap.v  -  ProTENS-V V3 (Phase 4)
// Streaming Global Average Pooling on the activation-RAM write path.
//
// Every merged 128-bit pixel row drained by the four lockstep cores is added
// lane-wise (16 signed INT8 lanes -> 18-bit signed accumulators).  After N
// pixels the average is produced in the SAME cycle as the last pixel:
//
//     out = sat_int8( (sum * M0 + 2^15) >>> 16 ),   M0 = round(65536 / N)
//
// (M0 is unsigned 16 bit, so N >= 2; N <= 1023.)  The result is written as ONE
// 128-bit row at cfg_base in the WRITE bank; the raw pixel rows are not stored.
// The accumulators clear on every configuration strobe and after each emit, so
// consecutive channel groups / images can reuse it.  No CORDIC, no divider, no
// model-specific logic.  Cost: 16 x (18x16) multipliers (DSP48) + 16 x 18 FFs.
// ============================================================================
module hardware_gap #(
    parameter LANES  = `WARP_SIZE,
    parameter DATA_W = `DATA_W,
    parameter OFF_W  = `ACT_OFF_W,
    parameter ACC_W  = 18
)(
    input  wire                      clk,
    input  wire                      reset,
    input  wire                      clear,        // config strobe: zero accumulators / counter
    input  wire [9:0]                cfg_n,        // pixels per average
    input  wire [15:0]               cfg_m0,
    input  wire [OFF_W-1:0]          cfg_base,
    input  wire                      in_valid,
    input  wire [LANES*DATA_W-1:0]   in_px,
    output wire                      gap_emit,
    output wire [OFF_W-1:0]          gap_addr,
    output wire [LANES*DATA_W-1:0]   gap_data
);
    reg signed [ACC_W-1:0] acc [0:LANES-1];
    reg [9:0] cnt;
    wire last = (cnt == cfg_n - 10'd1);
    assign gap_emit = in_valid & last;
    assign gap_addr = cfg_base;

    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : lane
            wire signed [ACC_W-1:0] total = acc[g] + $signed(in_px[g*DATA_W +: DATA_W]);
            wire signed [ACC_W+16:0] prod = total * $signed({1'b0, cfg_m0}) + 35'sd32768;
            wire signed [ACC_W+16:0] sh   = prod >>> 16;
            assign gap_data[g*DATA_W +: DATA_W] = (sh >  35'sd127) ? 8'sd127 :
                                                  (sh < -35'sd128) ? -8'sd128 : sh[DATA_W-1:0];
            always @(posedge clk or posedge reset) begin
                if (reset)              acc[g] <= {ACC_W{1'b0}};
                else if (clear)         acc[g] <= {ACC_W{1'b0}};
                else if (in_valid)      acc[g] <= last ? {ACC_W{1'b0}} : total;
            end
        end
    endgenerate

    always @(posedge clk or posedge reset) begin
        if (reset)            cnt <= 10'd0;
        else if (clear)       cnt <= 10'd0;
        else if (in_valid)    cnt <= last ? 10'd0 : cnt + 10'd1;
    end
endmodule
