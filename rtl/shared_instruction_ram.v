`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
module shared_instruction_ram #(
    parameter DEPTH     = `PROGRAM_MEM_DEPTH,
    parameter ADDR_W    = `PROGRAM_ADDR_W,
    parameter NUM_RD    = `NUM_CORES,
    // One line per instruction, 8 hex digits. "" leaves the memory zeroed.
    parameter INIT_FILE = ""
)(
    input  wire                          clk,
    input  wire                          wr_en,
    input  wire [ADDR_W-1:0]             wr_addr,
    input  wire [`INSTR_W-1:0]           wr_data,

    input  wire [NUM_RD*ADDR_W-1:0]      rd_addr,
    output reg  [NUM_RD*`INSTR_W-1:0]    rd_data
);

(* ram_style = "block" *) reg [`INSTR_W-1:0] mem [0:DEPTH-1];
integer i;

initial begin
    for (i = 0; i < DEPTH; i = i + 1) mem[i] = {`INSTR_W{1'b0}};
    if (INIT_FILE != "") $readmemh(INIT_FILE, mem);
end

always @(posedge clk) begin
    if (wr_en) mem[wr_addr] <= wr_data;
end

genvar g;
generate
    for (g = 0; g < NUM_RD; g = g + 1) begin : rd_ports
        always @(posedge clk)
            rd_data[g*`INSTR_W +: `INSTR_W] <= mem[rd_addr[g*ADDR_W +: ADDR_W]];
    end
endgenerate

endmodule
