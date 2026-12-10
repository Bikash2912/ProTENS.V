`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

module data_loader #(
    parameter ADDR_W = `TILE_ADDR_W,
    parameter LANES  = `WARP_SIZE,
    parameter DATA_W = `DATA_W
)(
    input  wire                    clk,
    input  wire                    reset,

    // streaming load interface (host / JTAG / AXI-lite bridge / testbench)
    input  wire                    load_valid,
    input  wire [1:0]              load_target,   // 0 = input tile, 1 = weight tile
    input  wire [ADDR_W-1:0]       load_addr,
    input  wire [LANES*DATA_W-1:0] load_data,
    input  wire [LANES-1:0]        load_lane_en,
    output wire                    load_ready,

    // registered tile-buffer write ports
    output reg                     wr_active,     // 1 --- override the core FSM
    output reg  [ADDR_W-1:0]       in_addr,
    output reg  [LANES*DATA_W-1:0] in_wdata,
    output reg  [LANES-1:0]        in_we,
    output reg  [ADDR_W-1:0]       wgt_addr,
    output reg  [LANES*DATA_W-1:0] wgt_wdata,
    output reg  [LANES-1:0]        wgt_we
);

localparam TGT_INPUT  = 2'd0;
localparam TGT_WEIGHT = 2'd1;

// Single-cycle accept: the tile-buffer write ports are themselves
// single-cycle, so there is nothing to back-pressure against.
assign load_ready = 1'b1;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        wr_active <= 1'b0;
        in_addr   <= {ADDR_W{1'b0}};
        in_wdata  <= {LANES*DATA_W{1'b0}};
        in_we     <= {LANES{1'b0}};
        wgt_addr  <= {ADDR_W{1'b0}};
        wgt_wdata <= {LANES*DATA_W{1'b0}};
        wgt_we    <= {LANES{1'b0}};
    end else begin
        wr_active <= load_valid;

        in_addr   <= load_addr;
        in_wdata  <= load_data;
        in_we     <= (load_valid && load_target == TGT_INPUT)  ? load_lane_en : {LANES{1'b0}};

        wgt_addr  <= load_addr;
        wgt_wdata <= load_data;
        wgt_we    <= (load_valid && load_target == TGT_WEIGHT) ? load_lane_en : {LANES{1'b0}};
    end
end

endmodule
