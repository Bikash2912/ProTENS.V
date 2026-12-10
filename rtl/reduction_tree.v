`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
// ---------------------------------------------------------------------------
// reduction_tree: SEQUENTIAL reduction, one lane per cycle.
// The original evaluated all 16 lanes in one cycle (a chain of 16 x 32-bit
// compare + mux + add), ~2,700 LUTs per core. Results are the same:
//   SUM = sum of valid lanes; MIN/MAX = extreme of valid lanes, ties keep the
//   lowest lane; best_index = 0 if no lane is valid or op is SUM.
// Protocol: pulse start, then assert step for LANES cycles while the caller
// presents lane `lane_idx`. `last` marks the final lane; result is valid after
// that edge.
// ---------------------------------------------------------------------------
module reduction_tree #(
    parameter LANES = `WARP_SIZE,
    parameter DATA_W = 32
)(
    input  wire                         clk,
    input  wire                         reset,
    input  wire                         start,
    input  wire                         step,
    input  wire [1:0]                   op_sel,
    input  wire                         lane_valid_bit,
    input  wire signed [DATA_W-1:0]     lane_value,
    output reg  [$clog2(LANES)-1:0]     lane_idx,
    output wire                         last,
    output reg  signed [DATA_W-1:0]     result,
    output reg  [$clog2(LANES)-1:0]     best_index
);
localparam SUM = 2'b00, MIN = 2'b01, MAX = 2'b10;

assign last = (lane_idx == LANES-1);
wire better = (op_sel == MAX) ? (lane_value > result) :
              (op_sel == MIN) ? (lane_value < result) : 1'b0;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        result <= {DATA_W{1'b0}}; best_index <= 0; lane_idx <= 0;
    end else if (start) begin
        result     <= (op_sel == SUM) ? {DATA_W{1'b0}} :
                      (op_sel == MAX) ? {1'b1,{(DATA_W-1){1'b0}}} : {1'b0,{(DATA_W-1){1'b1}}};
        best_index <= 0;
        lane_idx   <= 0;
    end else if (step) begin
        lane_idx <= lane_idx + 1'b1;
        if (lane_valid_bit) begin
            if (op_sel == SUM)  result <= result + lane_value;
            else if (better) begin result <= lane_value; best_index <= lane_idx; end
        end
    end
end
endmodule
