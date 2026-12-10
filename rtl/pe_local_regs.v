`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

module pe_local_regs #(
    parameter DEPTH = `PE_REG_DEPTH,
    parameter WIDTH = `PE_REG_W,
    parameter ADDR_W = `PE_REG_ADDR_W
)(
    input  wire                  clk,

    input  wire [ADDR_W-1:0]     read_addr_a,
    input  wire [ADDR_W-1:0]     read_addr_b,
    output wire [WIDTH-1:0]      read_data_a,
    output wire [WIDTH-1:0]      read_data_b,

    input  wire [ADDR_W-1:0]     write_addr,
    input  wire [WIDTH-1:0]      write_data,
    input  wire                  write_enable
);

/* synthesis syn_ramstyle = "lsram" */
reg [WIDTH-1:0] registers [0:DEPTH-1];

integer idx;
initial begin
    for (idx = 0; idx < DEPTH; idx = idx + 1)
        registers[idx] = {WIDTH{1'b0}};
end

assign read_data_a = registers[read_addr_a];
assign read_data_b = registers[read_addr_b];

always @(posedge clk) begin
    if (write_enable)
        registers[write_addr] <= write_data;
end

endmodule
