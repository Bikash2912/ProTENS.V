`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
module instruction_buffer (
    input  wire clk,
    input  wire reset,
    input  wire decode_valid,
    input  wire [`OPCODE_W-1:0]     opcode,
    input  wire [`REG_ADDR_W-1:0]   dest_reg,
    input  wire [`REG_ADDR_W-1:0]   src_reg_a,
    input  wire [`REG_ADDR_W-1:0]   src_reg_b,
    input  wire [4:0]               shamt,
    input  wire                     shift_dir,
    input  wire signed [`IMM_W-1:0] imm,
    input  wire start_execution,
    input  wire exec_ready,
    input  wire flush,

    output wire [`OPCODE_W-1:0]     buf_opcode,
    output wire [`REG_ADDR_W-1:0]   buf_dest,
    output wire [`REG_ADDR_W-1:0]   buf_srcA,
    output wire [`REG_ADDR_W-1:0]   buf_srcB,
    output wire [4:0]               buf_shamt,
    output wire                     buf_shift_dir,
    output wire signed [`IMM_W-1:0] buf_imm,
    output wire buffer_valid,
    output wire buffer_full,
    output wire [2:0] buffer_count
);

localparam DEPTH = 4;

reg [`OPCODE_W-1:0]     opcode_buf [0:DEPTH-1];
reg [`REG_ADDR_W-1:0]   dest_buf   [0:DEPTH-1];
reg [`REG_ADDR_W-1:0]   srcA_buf   [0:DEPTH-1];
reg [`REG_ADDR_W-1:0]   srcB_buf   [0:DEPTH-1];
reg [4:0]               shamt_buf  [0:DEPTH-1];
reg                     dir_buf    [0:DEPTH-1];
reg signed [`IMM_W-1:0] imm_buf    [0:DEPTH-1];

reg [1:0] head, tail;
reg [2:0] count;
wire push_en = decode_valid && !buffer_full;
wire pop_en  = start_execution && buffer_valid;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        head <= 0; tail <= 0; count <= 0;
    end else if (flush) begin
        head <= 0; tail <= 0; count <= 0;
    end else begin
        if (push_en) begin
            opcode_buf[tail] <= opcode;
            dest_buf[tail]   <= dest_reg;
            srcA_buf[tail]   <= src_reg_a;
            srcB_buf[tail]   <= src_reg_b;
            shamt_buf[tail]  <= shamt;
            dir_buf[tail]    <= shift_dir;
            imm_buf[tail]    <= imm;
            tail <= tail + 1'b1;
        end
        if (pop_en) head <= head + 1'b1;
        count <= count + push_en - pop_en;
    end
end

assign buf_opcode    = buffer_valid ? opcode_buf[head] : {`OPCODE_W{1'b0}};
assign buf_dest      = buffer_valid ? dest_buf[head]   : {`REG_ADDR_W{1'b0}};
assign buf_srcA      = buffer_valid ? srcA_buf[head]   : {`REG_ADDR_W{1'b0}};
assign buf_srcB      = buffer_valid ? srcB_buf[head]   : {`REG_ADDR_W{1'b0}};
assign buf_shamt     = buffer_valid ? shamt_buf[head]  : 5'd0;
assign buf_shift_dir = buffer_valid ? dir_buf[head]    : 1'b0;
assign buf_imm       = buffer_valid ? imm_buf[head]    : {`IMM_W{1'b0}};

assign buffer_count = count;
assign buffer_valid = (count > 0);
assign buffer_full  = (count == DEPTH);

endmodule
