`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

// ============================================================================
// fetch_unit -- request/response instruction fetch for a REGISTERED-read ROM.
//
//   cycle t   : fetch_en=1  -> rom_addr = pc_value            (request)
//   cycle t+1 : ROM output  = mem[pc_value(t)]                 (req_d = 1)
//   cycle t+2 : instruction = that word, fetch_valid = 1       (decode)
//
// The response is captured exactly one cycle after its request *regardless of
// whether fetching is enabled in that cycle*. (The previous version only latched
// while the pipeline happened to be un-stalled, so an executor start between
// request and latch silently dropped the fetched word, and after a branch/loop
// redirect the first word latched was the stale one for the old pc.)
// A flush discards anything in flight.
// ============================================================================
module fetch_unit (
    input  wire                        clk,
    input  wire                        reset,
    input  wire [`WARP_ID_W-1:0]       issue_warp,      // unused (single fetch stream); kept for interface stability
    input  wire                        issue_valid,     // fetch enable (request this cycle)
    input  wire [`PROGRAM_ADDR_W-1:0]  pc_value,
    input  wire [`INSTR_W-1:0]         instruction_mem_data,
    input  wire                        flush,
    output wire [`PROGRAM_ADDR_W-1:0]  rom_addr,
    output reg  [`INSTR_W-1:0]         instruction,
    output reg                         fetch_valid,
    output wire                        inflight         // a request was issued last cycle (response arrives now)
);

reg req_d;
assign inflight = req_d;

assign rom_addr = issue_valid ? pc_value : {`PROGRAM_ADDR_W{1'b0}};

always @(posedge clk or posedge reset) begin
    if (reset) begin
        instruction <= {`INSTR_W{1'b0}};
        fetch_valid <= 1'b0;
        req_d       <= 1'b0;
    end else if (flush) begin
        instruction <= {`INSTR_W{1'b0}};
        fetch_valid <= 1'b0;
        req_d       <= 1'b0;          // drop the in-flight (stale) response
    end else begin
        req_d       <= issue_valid;
        fetch_valid <= req_d;
        if (req_d) instruction <= instruction_mem_data;
    end
end

endmodule
