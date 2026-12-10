`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
// Generic per-warp lane validity/activity mask. Replaces ACCTIVE_MASK.v
// (typo fixed, PSO-specific comments removed). Gates which of the
// WARP_SIZE (16) logical lanes participate in a given MAC/ALU op — used for
// SIMT divergence, tile boundary/padding handling (e.g. a partial CNN tile
// smaller than 4x4), and invalid-element suppression. No automatic
// sparsity detection in Phase 1: a future sparsity checker can drive
// mask_in through the same port.
module active_mask #(
    parameter WARPS = `WARPS_PER_CORE,
    parameter WARP_ID_W = `WARP_ID_W,
    parameter WIDTH = `WARP_SIZE
)(
    input  wire                    clk,
    input  wire                    reset,
    input  wire [WARP_ID_W-1:0]    warp_id,
    input  wire                    mask_write_enable,
    input  wire [WIDTH-1:0]        mask_in,
    output wire [WIDTH-1:0]        active_mask_out
);

reg [WIDTH-1:0] mask_table [0:WARPS-1];
integer i;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        for (i = 0; i < WARPS; i = i + 1)
            mask_table[i] <= {WIDTH{1'b1}};
    end else if (mask_write_enable) begin
        mask_table[warp_id] <= mask_in;
    end
end

assign active_mask_out = mask_table[warp_id];

endmodule
