`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

// ============================================================================
// global_argmax.v  -  ProTENS-V V3 Global ArgMax / ArgMin comparator
// ============================================================================
// Scans the published per-class scores of the 4 cores (class i lives in
// core (i % 4), lane (i / 4)) and reports the winning class and its score.
//
// V3 additions
//   is_argmin_mode : 0 = ArgMax (ARG_MODE_MAX) - classification, largest logit
//                    1 = ArgMin (ARG_MODE_MIN) - smallest distance / cost for
//                        k-NN, k-Means and PSO (fitness minimisation)
//   num_classes    : how many class slots take part (1..10, 0 => 10).
//                    In ArgMin mode this matters: an unused slot drained as 0
//                    would otherwise beat every positive distance.
//
// Ties keep the LOWER index in both modes (strict compare), matching
// numpy.argmax / numpy.argmin.  With is_argmin_mode = 0 and num_classes = 0
// the behaviour is bit-identical to V2.1.
// ============================================================================

module global_argmax (
    input  wire [127:0]          row0,
    input  wire [127:0]          row1,
    input  wire [127:0]          row2,
    input  wire [127:0]          row3,
    input  wire                  is_argmin_mode,   // V3
    input  wire [3:0]            num_classes,      // V3 (0 => 10)
    output wire signed [7:0]     logit_0,
    output wire signed [7:0]     logit_1,
    output wire signed [7:0]     logit_2,
    output wire signed [7:0]     logit_3,
    output wire signed [7:0]     logit_4,
    output wire signed [7:0]     logit_5,
    output wire signed [7:0]     logit_6,
    output wire signed [7:0]     logit_7,
    output wire signed [7:0]     logit_8,
    output wire signed [7:0]     logit_9,
    output reg  signed [31:0]    winning_logit,
    output reg         [31:0]    final_class
);
    // Explicit continuous assignment for each of the 10 class logits:
    // Core (i % 4), Lane (i / 4)
    assign logit_0 = $signed(row0[0*8 +: 8]);   // Core 0, Lane 0
    assign logit_1 = $signed(row1[0*8 +: 8]);   // Core 1, Lane 0
    assign logit_2 = $signed(row2[0*8 +: 8]);   // Core 2, Lane 0
    assign logit_3 = $signed(row3[0*8 +: 8]);   // Core 3, Lane 0
    assign logit_4 = $signed(row0[1*8 +: 8]);   // Core 0, Lane 1
    assign logit_5 = $signed(row1[1*8 +: 8]);   // Core 1, Lane 1
    assign logit_6 = $signed(row2[1*8 +: 8]);   // Core 2, Lane 1
    assign logit_7 = $signed(row3[1*8 +: 8]);   // Core 3, Lane 1
    assign logit_8 = $signed(row0[2*8 +: 8]);   // Core 0, Lane 2
    assign logit_9 = $signed(row1[2*8 +: 8]);   // Core 1, Lane 2

    wire [3:0] n_cls = ((num_classes == 4'd0) || (num_classes > 4'd10)) ? 4'd10 : num_classes;

    integer i;
    reg signed [7:0] logit_i;
    reg signed [7:0] best_val;
    reg [31:0]       best_idx;
    reg              better;

    always @(*) begin
        // identity element: -128 for max, +127 for min
        best_val = is_argmin_mode ? 8'sd127 : -8'sd128;
        best_idx = 0;
        logit_i  = 8'sd0;
        better   = 1'b0;

        for (i = 0; i < 10; i = i + 1) begin
            case (i % 4)
                0: logit_i = $signed(row0[(i/4)*8 +: 8]);
                1: logit_i = $signed(row1[(i/4)*8 +: 8]);
                2: logit_i = $signed(row2[(i/4)*8 +: 8]);
                default: logit_i = $signed(row3[(i/4)*8 +: 8]);
            endcase

            // single shared comparator with a mode-dependent direction;
            // strict compare keeps the lower index on ties (np.argmax / np.argmin)
            better = is_argmin_mode ? (logit_i < best_val) : (logit_i > best_val);

            if ((i < n_cls) && better) begin
                best_val = logit_i;
                best_idx = i;
            end
        end
        final_class   = best_idx;
        winning_logit = {{24{best_val[7]}}, best_val};
    end
endmodule
