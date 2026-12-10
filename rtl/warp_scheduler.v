`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
module warp_scheduler (
    input  wire                              clk,
    input  wire                              reset,
    input  wire [`WARPS_PER_CORE*2-1:0]      warp_status_bus,
    output reg  [`WARP_ID_W-1:0]             selected_warp,
    output reg                               warp_valid,
    output reg                               core_stall
);

integer   i;
reg       found_ready;
reg [`WARP_ID_W-1:0] candidate;
reg [1:0] warp_state;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        selected_warp <= 0;
        warp_valid    <= 0;
        core_stall    <= 0;
    end else begin
        found_ready = 0;
        for (i = 0; i < `WARPS_PER_CORE; i = i + 1) begin
            candidate  = i[`WARP_ID_W-1:0];
            warp_state = warp_status_bus[i*2 +: 2];
            if (!found_ready && warp_state == `WARP_READY) begin
                selected_warp <= candidate;
                warp_valid    <= 1;
                found_ready   = 1;
            end
        end
        if (!found_ready) begin
            warp_valid <= 0;
            core_stall <= 1;
        end else begin
            core_stall <= 0;
        end
    end
end

endmodule
