`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
// ---------------------------------------------------------------------------
// simt_alu: one aux-ALU datapath.
//
// This is the exact ALU logic that used to be duplicated inside every one
// of the 64 systolic_pe instances (ADD/SUB/MUL/CMP/MIN/MAX/AND/OR/XOR/SHIFT/
// PASS/ZERO/NEG/ABS), pulled out unchanged into its own module so a small
// number of instances can be time-shared across lanes (see
// simt_alu_cluster.v) instead of being replicated once per PE. Same 2-stage
// pipeline (stage-1 operand capture -> combinational compute -> stage-2
// registered result), same widths, same encoding -- nothing about the
// computation itself changed.
// ---------------------------------------------------------------------------
module simt_alu (
    input  wire                    clk,
    input  wire                    reset,

    input  wire                    valid,       // capture new operands this cycle
    input  wire [3:0]              pe_op,
    input  wire signed [31:0]      op_a,
    input  wire signed [31:0]      op_b,
    input  wire [4:0]              shamt,
    input  wire                    shift_dir,

    output reg  signed [31:0]      alu_result,
    output reg                     cmp_eq,
    output reg                     cmp_lt,
    output reg                     cmp_gt
);

reg [3:0]         s1_op;
reg signed [31:0] s1_opA, s1_opB;
reg [4:0]         s1_shamt;
reg               s1_shift_dir;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        s1_op        <= 4'd0;
        s1_opA       <= 32'sd0;
        s1_opB       <= 32'sd0;
        s1_shamt     <= 5'd0;
        s1_shift_dir <= 1'b0;
    end else if (valid) begin
        s1_op        <= pe_op;
        s1_opA       <= op_a;
        s1_opB       <= op_b;
        s1_shamt     <= shamt;
        s1_shift_dir <= shift_dir;
    end
end

reg signed [31:0] alu_comb;
reg                eq_comb, lt_comb, gt_comb;

// MICROCHIP POLARFIRE OPTIMIZATION (95T-fit)
// This 16x16 multiply is now time-shared across 4 lanes per unit (see
// simt_alu_cluster), so the device only needs NUM_UNITS copies of it
// instead of one per PE -- pin each one to a physical Math block, same as
// the original per-PE version. Same signed 16x16 -> 32-bit multiply, same
// result, only the implementation resource and the sharing changes.
/* synthesis syn_dspstyle = "math" */
wire signed [31:0] mul16_comb = $signed(s1_opA[15:0]) * $signed(s1_opB[15:0]);

always @(*) begin
    eq_comb = (s1_opA == s1_opB);
    lt_comb = (s1_opA <  s1_opB);
    gt_comb = ~lt_comb & ~eq_comb;

    case (s1_op)
        `PEOP_ADD:   alu_comb = s1_opA + s1_opB;
        `PEOP_SUB:   alu_comb = s1_opA - s1_opB;
        `PEOP_MUL:   alu_comb = mul16_comb;
        `PEOP_CMP:   alu_comb = {31'b0, eq_comb};
        `PEOP_MIN:   alu_comb = lt_comb ? s1_opA : s1_opB;
        `PEOP_MAX:   alu_comb = gt_comb ? s1_opA : s1_opB;
        `PEOP_AND:   alu_comb = s1_opA & s1_opB;
        `PEOP_OR:    alu_comb = s1_opA | s1_opB;
        `PEOP_XOR:   alu_comb = s1_opA ^ s1_opB;
        `PEOP_SHIFT: alu_comb = s1_shift_dir ? (s1_opA >>> s1_shamt) : (s1_opA <<< s1_shamt);
        `PEOP_PASS:  alu_comb = s1_opA;
        `PEOP_ZERO:  alu_comb = 32'sd0;
        `PEOP_NEG:   alu_comb = -s1_opA;
        `PEOP_ABS:   alu_comb = s1_opA[31] ? (-s1_opA) : s1_opA;
        default:     alu_comb = 32'sd0;
    endcase
end

always @(posedge clk or posedge reset) begin
    if (reset) begin
        alu_result <= 32'sd0;
        cmp_eq     <= 1'b0;
        cmp_lt     <= 1'b0;
        cmp_gt     <= 1'b0;
    end else begin
        alu_result <= alu_comb;
        cmp_eq     <= eq_comb;
        cmp_lt     <= lt_comb;
        cmp_gt     <= gt_comb;
    end
end

endmodule
