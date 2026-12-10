`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
module precision_control (
    input  wire       clk,
    input  wire       reset,
    input  wire        set_en,      // pulse: latch new mode
    input  wire [1:0]  mode_in,     // `PREC_INT8 / `PREC_INT4
    output reg  [1:0]  mode_out
);

always @(posedge clk or posedge reset) begin
    if (reset)
        mode_out <= `PREC_INT8;      // deterministic known default
    else if (set_en)
        mode_out <= mode_in;
end

endmodule
