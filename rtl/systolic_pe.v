`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
// ---------------------------------------------------------------------------
// systolic_pe: matrix-multiply datapath ONLY.
//
// The per-PE aux SIMT ALU (ADD/SUB/MUL/CMP/MIN/MAX/AND/OR/XOR/SHIFT/PASS/
// ZERO/NEG/ABS) that used to live in this module has been factored out into
// simt_alu.v / simt_alu_cluster.v and is now shared 4 ways across the 16
// lanes of a core (see systolic_core_execute) instead of being replicated
// once per PE (64 copies device-wide). That is a resource/timing tradeoff
// only: SIMT aux-op instructions now take more cycles to issue across all
// lanes. Every signal in this module -- the systolic multiply-accumulate
// path, the west/south shift-out registers, saturation -- is untouched and
// bit-for-bit identical to before, including the DSP-mapping pragma fix.
// ---------------------------------------------------------------------------
module systolic_pe #(
    parameter ACC_W  = `ACC_W,
    parameter DATA_W = `DATA_W
)(
    input  wire                    clk,
    input  wire                    reset,
    input  wire [1:0]              precision_mode,
    input  wire                    valid,
    input  wire                    clear_acc,
    input  wire                    mac_en,
    input  wire signed [ACC_W-1:0]  bias_val,      // v2: full 32-bit bias (was INT8)
    input  wire [DATA_W-1:0]       in_a,
    input  wire [DATA_W-1:0]       in_b,
    output reg  [DATA_W-1:0]       out_a,
    output reg  [DATA_W-1:0]       out_b,
    input  wire                    shift_en,
    (* use_dsp = "yes" *) output reg  signed [ACC_W-1:0] acc,
    output wire [DATA_W-1:0]       sat_out
);

wire signed [DATA_W-1:0] a_ext = in_a;
wire signed [DATA_W-1:0] b_ext = in_b;

// MICROCHIP POLARFIRE OPTIMIZATION
// Force the primary Matrix Multiplier to use the physical DSP Math Blocks
// XILINX: multiplier (MREG) + accumulator (PREG, bias loaded through the C port)
// map onto ONE DSP48E1. This needs a synchronous reset on s1_mult / acc.
wire signed [2*DATA_W-1:0] mult_comb = a_ext * b_ext;

reg signed [2*DATA_W-1:0] s1_mult;   // no use_dsp here: it would split mult and acc into 2 DSPs
reg                       s1_mac_en;

always @(posedge clk) begin
    if (reset) begin
        s1_mult   <= {2*DATA_W{1'b0}};
        s1_mac_en <= 1'b0;
    end else begin
        s1_mult   <= mult_comb;
        s1_mac_en <= mac_en & valid;
    end
end

always @(posedge clk) begin
    if (reset)             acc <= {ACC_W{1'b0}};
    else if (clear_acc)    acc <= bias_val;   // v2: SYS_CLEAR pre-loads the 32-bit bias (0 extra cycles)
    else if (s1_mac_en)    acc <= acc + {{(ACC_W-2*DATA_W){s1_mult[2*DATA_W-1]}}, s1_mult};
end

always @(posedge clk or posedge reset) begin
    if (reset) begin
        out_a <= {DATA_W{1'b0}};
        out_b <= {DATA_W{1'b0}};
    end else if (shift_en) begin
        out_a <= in_a;
        out_b <= in_b;
    end
end

function automatic signed [DATA_W-1:0] saturate;
    input signed [ACC_W-1:0] value;
    input [1:0]              mode;
    reg signed [ACC_W-1:0]   vmax, vmin;
    begin
        vmax =  127;
        vmin = -128;
        if (value > vmax)      saturate = vmax[DATA_W-1:0];
        else if (value < vmin) saturate = vmin[DATA_W-1:0];
        else                   saturate = value[DATA_W-1:0];
    end
endfunction

assign sat_out = saturate(acc, precision_mode);

endmodule
