`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

module dispatcher (
    input  wire                       clk,
    input  wire                       reset,
    input  wire                       core_enable,
    output reg  [`NUM_CORES-1:0]      block_valid,
    output reg  [`NUM_CORES*4-1:0]    block_id
);

integer i;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        block_valid <= {`NUM_CORES{1'b0}};
        block_id    <= {(`NUM_CORES*4){1'b0}};
    end else begin
        if (core_enable) begin
            block_valid <= {`NUM_CORES{1'b1}};
            for (i = 0; i < `NUM_CORES; i = i + 1)
                block_id[i*4 +: 4] <= i[3:0];
        end else begin
            block_valid <= {`NUM_CORES{1'b0}};
        end
    end
end

endmodule
