`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
// ---------------------------------------------------------------------------
// The aux-ALU ports/bus that used to pass straight through this module into
// every systolic_pe (pe_op, op_a_bus/op_b_bus, shamt/shift_dir,
// alu_result_bus, cmp_*_bus) have moved out to simt_alu_cluster, which
// systolic_core_execute now instantiates directly alongside this array. The
// systolic matrix-multiply datapath below (the entire point of this module)
// is untouched.
// ---------------------------------------------------------------------------
module systolic_array_4x4 #(
    parameter ROWS  = `ARRAY_ROWS,
    parameter COLS  = `ARRAY_COLS,
    parameter DATA_W = `DATA_W,
    parameter ACC_W  = `ACC_W
)(
    input  wire                       clk,
    input  wire                       reset,

    input  wire [1:0]                 precision_mode,
    input  wire [ROWS*COLS-1:0]       active_mask,        // 1 bit per PE

    input  wire                       clear_all,
    input  wire                       shift_en,
    input  wire                       mac_en,

    // west-edge activation feed, one value per row
    input  wire [ROWS*DATA_W-1:0]     act_feed_west,
    // north-edge weight feed, one value per col
    input  wire [COLS*DATA_W-1:0]     wgt_feed_north,
    // bias feed, one 32-bit value per PE (row-major flat), pre-loaded on clear_all
    input  wire [ROWS*COLS*ACC_W-1:0]  bias_feed,

    // output-stationary accumulator readback (row-major flattened)
    output wire signed [ROWS*COLS*ACC_W-1:0] acc_bus,
    output wire [ROWS*COLS*DATA_W-1:0]       sat_out_bus
);

// Internal interconnect: (ROWS+1) x (COLS+1) grid of activation/weight wires
wire [DATA_W-1:0] a_wire_flat [0:ROWS*(COLS+1)-1];
wire [DATA_W-1:0] b_wire_flat [0:(ROWS+1)*COLS-1];

genvar r, c;
generate
    for (r = 0; r < ROWS; r = r + 1) begin : west_edge
        assign a_wire_flat[r*(COLS+1)] = act_feed_west[r*DATA_W +: DATA_W];
    end
    for (c = 0; c < COLS; c = c + 1) begin : north_edge
        assign b_wire_flat[c] = wgt_feed_north[c*DATA_W +: DATA_W];
    end

    for (r = 0; r < ROWS; r = r + 1) begin : grow
        for (c = 0; c < COLS; c = c + 1) begin : gcol
            localparam integer IDX = r*COLS + c;
            localparam integer A_IDX = r*(COLS+1) + c;
            localparam integer B_IDX = r*COLS + c;
            localparam integer A_NEXT = r*(COLS+1) + (c+1);
            localparam integer B_NEXT = (r+1)*COLS + c;

            wire [DATA_W-1:0] out_a_w, out_b_w;

            systolic_pe #(.ACC_W(ACC_W), .DATA_W(DATA_W)) pe_inst (
                .clk(clk), .reset(reset),
                .precision_mode(precision_mode),
                .valid(active_mask[IDX]),
                .clear_acc(clear_all),
                .mac_en(mac_en),
                .bias_val(bias_feed[IDX*ACC_W +: ACC_W]),

                .in_a(a_wire_flat[A_IDX]),
                .in_b(b_wire_flat[B_IDX]),
                .out_a(out_a_w),
                .out_b(out_b_w),
                .shift_en(shift_en),

                .acc(acc_bus[IDX*ACC_W +: ACC_W]),
                .sat_out(sat_out_bus[IDX*DATA_W +: DATA_W])
            );

            assign a_wire_flat[A_NEXT] = out_a_w;
            assign b_wire_flat[B_NEXT] = out_b_w;
        end
    end
endgenerate

endmodule
