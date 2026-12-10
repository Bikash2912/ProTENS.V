`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

// Generic per-warp architectural Program Counter. Adapted for 2 resident
// warps/core (was 4) and PROGRAM_ADDR_W-wide addressing (was fixed 8-bit).
// Behavior (load/increment) preserved from the tested original.
module warp_pc (
    input  wire                     clk,
    input  wire                     reset,
    input  wire [`WARP_ID_W-1:0]    warp_id,
    input  wire [`PROGRAM_ADDR_W-1:0] start_pc,
    input  wire                     load_en,
    input  wire                     pc_inc,
    output wire [`PROGRAM_ADDR_W-1:0] pc_value
);

reg [`PROGRAM_ADDR_W-1:0] pc_array [0:`WARPS_PER_CORE-1];
integer i;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        for (i = 0; i < `WARPS_PER_CORE; i = i + 1)
            pc_array[i] <= 0;
    end else begin
        if (load_en)
            pc_array[warp_id] <= start_pc;
        else if (pc_inc)
            pc_array[warp_id] <= pc_array[warp_id] + 1'b1;
    end
end

assign pc_value = pc_array[warp_id];

endmodule
