`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
module issue_unit (
    input  wire                   clk,
    input  wire                   reset,
    input  wire [`WARP_ID_W-1:0]  selected_warp,
    input  wire                   warp_valid,
    input  wire                   pipeline_stall,
    output reg  [`WARP_ID_W-1:0]  issue_warp,
    output reg                    issue_valid
);

always @(posedge clk or posedge reset) begin
    if (reset) begin
        issue_warp  <= 0;
        issue_valid <= 0;
    end else begin
        if (warp_valid && !pipeline_stall) begin
            issue_warp  <= selected_warp;
            issue_valid <= 1;
        end else begin
            issue_valid <= 0;
        end
    end
end

endmodule
