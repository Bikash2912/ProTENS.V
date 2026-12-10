`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
// ---------------------------------------------------------------------------
// simt_alu_cluster: NUM_UNITS physical simt_alu instances shared across all
// LANES logical SIMT lanes (LANES/NUM_UNITS lanes served per unit).
//
// This replaces the "one ALU per PE" arrangement (LANES ALUs, all lanes
// computed in the same cycle) with "NUM_UNITS ALUs total" (LANES/NUM_UNITS
// groups, one group computed per round). systolic_core_execute drives
// `round` from 0 to (LANES/NUM_UNITS - 1) and holds it stable for the
// duration of each group's 2-cycle simt_alu pipeline latency; this module
// only does the wiring/muxing to route the right operands to each unit for
// the current round and latch each unit's result into its lane's slot in
// the LANES-wide output buses. The computation itself (in simt_alu) is
// unchanged, so results are numerically identical to the fully-parallel
// version -- an aux-ALU instruction now costs more cycles to issue across
// all lanes, nothing else changes.
//
// With LANES=16 and NUM_UNITS=4, this is the "4 lanes in parallel" middle
// ground: 4 physical ALUs instead of 16, each serving 4 lanes over 4
// rounds, instead of the fully serial 1-ALU/16-round extreme.
// ---------------------------------------------------------------------------
module simt_alu_cluster #(
    parameter LANES     = `WARP_SIZE,
    parameter NUM_UNITS = 4
)(
    input  wire                          clk,
    input  wire                          reset,

    // Which group of NUM_UNITS lanes is being presented to the units this
    // cycle: lane = round*NUM_UNITS + u for unit u. Must be held stable by
    // the caller for the full simt_alu pipeline latency (2 cycles) before
    // advancing, so that unit u's result lands at the right lane slot.
    input  wire [$clog2(LANES/NUM_UNITS)-1:0] round,
    // One-cycle strobe: latch this round's settled results into their lane
    // slots on this edge. Must be asserted exactly once per round, on the
    // cycle after the unit's pipeline has actually settled for that round
    // (see systolic_core_execute's ST_ALU_CAPTURE), and `round` must still
    // hold that round's value on the same edge -- advance `round` on the
    // same edge as (or after) the capture, not before.
    input  wire                          capture,

    input  wire [3:0]                    pe_op,      // broadcast op, same for every lane
    input  wire [4:0]                    shamt,
    input  wire                          shift_dir,
    input  wire [LANES-1:0]              active_mask,

    // MOVI: operand A is the broadcast immediate (muxed after lane selection)
    input  wire                          imm_sel,
    input  wire signed [31:0]            imm_val,

    input  wire signed [LANES*32-1:0]    op_a_bus,
    input  wire signed [LANES*32-1:0]    op_b_bus,

    output wire signed [LANES*32-1:0]    alu_result_bus,
    output wire [LANES-1:0]              cmp_eq_bus,
    output wire [LANES-1:0]              cmp_lt_bus,
    output wire [LANES-1:0]              cmp_gt_bus
);

localparam integer LANE_IDX_W = $clog2(LANES);

wire signed [NUM_UNITS*32-1:0] unit_result_flat;
wire [NUM_UNITS-1:0]           unit_eq_flat, unit_lt_flat, unit_gt_flat;

genvar u;
generate
    for (u = 0; u < NUM_UNITS; u = u + 1) begin : alu_unit
        wire [LANE_IDX_W-1:0] lane_sel = round * NUM_UNITS + u;

        simt_alu alu_i (
            .clk(clk), .reset(reset),
            .valid(active_mask[lane_sel]),
            .pe_op(pe_op),
            .op_a(imm_sel ? imm_val : $signed(op_a_bus[lane_sel*32 +: 32])),
            .op_b(op_b_bus[lane_sel*32 +: 32]),
            .shamt(shamt), .shift_dir(shift_dir),
            .alu_result(unit_result_flat[u*32 +: 32]),
            .cmp_eq(unit_eq_flat[u]), .cmp_lt(unit_lt_flat[u]), .cmp_gt(unit_gt_flat[u])
        );
    end
endgenerate

// Latch each unit's output into this round's lane slots only when the
// caller strobes `capture` (see ST_ALU_CAPTURE), i.e. only on the one
// cycle each round where unit_result_flat is actually the settled result
// for the operands that were presented during that round -- not every
// cycle, since a still-in-flight round's output is transient garbage that
// must never land in a lane's slot.
reg signed [31:0] result_reg [0:LANES-1];
reg [LANES-1:0]   eq_reg, lt_reg, gt_reg;

integer k;
always @(posedge clk or posedge reset) begin
    if (reset) begin
        for (k = 0; k < LANES; k = k + 1) result_reg[k] <= 32'sd0;
        eq_reg <= {LANES{1'b0}};
        lt_reg <= {LANES{1'b0}};
        gt_reg <= {LANES{1'b0}};
    end else if (capture) begin
        for (k = 0; k < NUM_UNITS; k = k + 1) begin
            result_reg[round*NUM_UNITS + k] <= unit_result_flat[k*32 +: 32];
            eq_reg[round*NUM_UNITS + k]     <= unit_eq_flat[k];
            lt_reg[round*NUM_UNITS + k]     <= unit_lt_flat[k];
            gt_reg[round*NUM_UNITS + k]     <= unit_gt_flat[k];
        end
    end
end

genvar g;
generate
    for (g = 0; g < LANES; g = g + 1) begin : outbus
        assign alu_result_bus[g*32 +: 32] = result_reg[g];
    end
endgenerate
assign cmp_eq_bus = eq_reg;
assign cmp_lt_bus = lt_reg;
assign cmp_gt_bus = gt_reg;

endmodule
