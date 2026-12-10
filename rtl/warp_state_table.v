`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
module warp_state_table (
    input  wire                  clk,
    input  wire                  reset,
    input  wire [`WARP_ID_W-1:0] warp_id,
    input  wire                  write_enable,
    input  wire [1:0]            status_in,
    output wire [1:0]            status_out
);

reg [1:0] warp_state [0:`WARPS_PER_CORE-1];
integer i;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        for (i = 0; i < `WARPS_PER_CORE; i = i + 1)
            warp_state[i] <= `WARP_WAITING;
    end else if (write_enable) begin
        warp_state[warp_id] <= status_in;
    end
end

assign status_out = warp_state[warp_id];

endmodule
