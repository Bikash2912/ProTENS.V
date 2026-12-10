`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

// thread_id = warp_id * WARP_SIZE + lane_id
//   warp 0 lane 0  -> thread 0
//   warp 0 lane 15 -> thread 15
//   warp 1 lane 0  -> thread 16
module thread_id_generator (
    input  wire [`WARP_ID_W-1:0] warp_id,
    input  wire [3:0]            lane_id,   // 0..WARP_SIZE-1 (16 lanes)
    output wire [7:0]            thread_id
);

assign thread_id = {3'b0, warp_id, lane_id};

endmodule
