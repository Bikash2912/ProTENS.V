`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

//   [31:26] opcode
//   [25:22] rd            (R-type dest / I-type dest)
//   [21:18] rs1           (R-type src A / I-type base / B-type cond src)
//   [17:14] rs2           (R-type src B / B-type src B)
//   [13:9]  shamt         (SHIFT amount)
//   [8]     shift_dir     (SHIFT direction)
//   [17:0]  imm (signed)  (I-type immediate / B-type target-offset /
//                          S-type & P-type payload — full instr[17:0])
module decoder (
    input  wire [`INSTR_W-1:0]        instruction,
    input  wire                       fetch_valid,

    output wire [`OPCODE_W-1:0]       opcode,
    output wire [`REG_ADDR_W-1:0]     rd,
    output wire [`REG_ADDR_W-1:0]     rs1,
    output wire [`REG_ADDR_W-1:0]     rs2,
    output wire [4:0]                 shamt,
    output wire                       shift_dir,
    output wire signed [`IMM_W-1:0]   imm,
    output wire                       decode_valid,
    output wire                       reads_rs1,
    output wire                       reads_rs2,
    output wire                       writes_rd,
    output wire                       reads_rd
);

assign opcode       = instruction[31:26];
assign rd           = instruction[25:22];
assign rs1          = instruction[21:18];
assign rs2          = instruction[17:14];
assign shamt        = instruction[13:9];
assign shift_dir    = instruction[8];
assign imm          = instruction[17:0];
assign decode_valid = fetch_valid;

assign reads_rs1 = (opcode == `OP_MOV) || (opcode == `OP_ADD) || (opcode == `OP_SUB) ||
                   (opcode == `OP_MUL) || (opcode == `OP_MAC) || (opcode == `OP_CMP) ||
                   (opcode == `OP_MIN) || (opcode == `OP_MAX) || (opcode == `OP_AND) ||
                   (opcode == `OP_OR)  || (opcode == `OP_XOR) || (opcode == `OP_SHIFT) ||
                   (opcode == `OP_NEG) || (opcode == `OP_ABS) || (opcode == `OP_LOOP) ||
                   (opcode == `OP_REDUCE_SUM) || (opcode == `OP_REDUCE_MIN) || (opcode == `OP_REDUCE_MAX) ||
                   (opcode == `OP_ARGMAX) || (opcode == `OP_ARGMIN) || (opcode == `OP_AGU_CONFIG) || (opcode == `OP_AGU_CFG2);

assign reads_rs2 = (opcode == `OP_ADD) || (opcode == `OP_SUB) || (opcode == `OP_MUL) ||
                   (opcode == `OP_MAC) || (opcode == `OP_CMP) || (opcode == `OP_MIN) ||
                   (opcode == `OP_MAX) || (opcode == `OP_AND) || (opcode == `OP_OR)  ||
                   (opcode == `OP_XOR) || (opcode == `OP_AGU_CONFIG);

assign writes_rd = (opcode == `OP_LOAD) || (opcode == `OP_LOAD_OUT) || (opcode == `OP_MOVI) ||
                   (opcode == `OP_MOV)  || (opcode == `OP_ADD) || (opcode == `OP_SUB) ||
                   (opcode == `OP_MUL)  || (opcode == `OP_MAC) || (opcode == `OP_CMP) ||
                   (opcode == `OP_MIN)  || (opcode == `OP_MAX) || (opcode == `OP_AND) ||
                   (opcode == `OP_OR)   || (opcode == `OP_XOR) || (opcode == `OP_SHIFT) ||
                   (opcode == `OP_ZERO) || (opcode == `OP_NEG) || (opcode == `OP_ABS) ||
                   (opcode == `OP_REDUCE_SUM) || (opcode == `OP_REDUCE_MIN) || (opcode == `OP_REDUCE_MAX) ||
                   (opcode == `OP_ARGMAX) || (opcode == `OP_ARGMIN);

assign reads_rd = (opcode == `OP_STORE);


endmodule
