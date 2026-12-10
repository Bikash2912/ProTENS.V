`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
module kernel_loader (
    input  wire                        clk,
    input  wire                        reset,
    input  wire                        start_kernel,
    input  wire [`PROGRAM_ADDR_W-1:0]  start_pc_in,
    output reg                         kernel_active,
    output reg  [`PROGRAM_ADDR_W-1:0]  kernel_start_pc,
    output reg                         kernel_load_en
);

reg start_d;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        kernel_active   <= 0;
        kernel_start_pc <= 0;
        kernel_load_en  <= 0;
        start_d         <= 0;
    end else begin
        start_d        <= start_kernel;
        kernel_load_en <= start_kernel & ~start_d;
        if (start_kernel) begin
            kernel_active   <= 1;
            kernel_start_pc <= start_pc_in;
        end
    end
end

endmodule
