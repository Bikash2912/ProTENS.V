`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
module scoreboard (
    input wire                       clk,
    input wire                       reset,
    input wire [`WARP_ID_W-1:0]      warp_id,             // warp being ISSUED
    input wire [`WARP_ID_W-1:0]      writeback_warp_id,    // warp that just COMPLETED
    input wire [`OPCODE_W-1:0]       opcode,
    input wire [`PE_REG_ADDR_W-1:0]  src_reg_a,
    input wire [`PE_REG_ADDR_W-1:0]  src_reg_b,
    input wire [`PE_REG_ADDR_W-1:0]  dest_reg,             // issue-time destination
    input wire [`PE_REG_ADDR_W-1:0]  writeback_dest_reg,   // latched completing dest
    input wire                       issue_valid,
    input wire                       writeback_valid,
    output wire                      stall_issue
);

reg [`PE_REG_DEPTH-1:0] busy [0:`WARPS_PER_CORE-1];
integer i;

wire [`PE_REG_DEPTH-1:0] busy_cur = busy[warp_id];

wire wb_clears_a = writeback_valid
                   && (writeback_warp_id == warp_id)
                   && (writeback_dest_reg == src_reg_a);
wire wb_clears_b = writeback_valid
                   && (writeback_warp_id == warp_id)
                   && (writeback_dest_reg == src_reg_b);
wire wb_clears_d = writeback_valid
                   && (writeback_warp_id == warp_id)
                   && (writeback_dest_reg == dest_reg);

wire reads_rs1 = (opcode == `OP_MOV) || (opcode == `OP_ADD) || (opcode == `OP_SUB) ||
                 (opcode == `OP_MUL) || (opcode == `OP_MAC) || (opcode == `OP_CMP) ||
                 (opcode == `OP_MIN) || (opcode == `OP_MAX) || (opcode == `OP_AND) ||
                 (opcode == `OP_OR)  || (opcode == `OP_XOR) || (opcode == `OP_SHIFT) ||
                 (opcode == `OP_NEG) || (opcode == `OP_ABS) || (opcode == `OP_LOOP) ||
                 (opcode == `OP_REDUCE_SUM) || (opcode == `OP_REDUCE_MIN) || (opcode == `OP_REDUCE_MAX) ||
                 (opcode == `OP_ARGMAX) || (opcode == `OP_ARGMIN) || (opcode == `OP_AGU_CONFIG) || (opcode == `OP_AGU_CFG2);

wire reads_rs2 = (opcode == `OP_ADD) || (opcode == `OP_SUB) || (opcode == `OP_MUL) ||
                 (opcode == `OP_MAC) || (opcode == `OP_CMP) || (opcode == `OP_MIN) ||
                 (opcode == `OP_MAX) || (opcode == `OP_AND) || (opcode == `OP_OR)  ||
                 (opcode == `OP_XOR) || (opcode == `OP_AGU_CONFIG);

wire reads_rd  = (opcode == `OP_STORE);

wire writes_rd = (opcode == `OP_LOAD) || (opcode == `OP_LOAD_OUT) || (opcode == `OP_MOVI) ||
                 (opcode == `OP_MOV)  || (opcode == `OP_ADD) || (opcode == `OP_SUB) ||
                 (opcode == `OP_MUL)  || (opcode == `OP_MAC) || (opcode == `OP_CMP) ||
                 (opcode == `OP_MIN)  || (opcode == `OP_MAX) || (opcode == `OP_AND) ||
                 (opcode == `OP_OR)   || (opcode == `OP_XOR) || (opcode == `OP_SHIFT) ||
                 (opcode == `OP_ZERO) || (opcode == `OP_NEG) || (opcode == `OP_ABS) ||
                 (opcode == `OP_REDUCE_SUM) || (opcode == `OP_REDUCE_MIN) || (opcode == `OP_REDUCE_MAX) ||
                 (opcode == `OP_ARGMAX) || (opcode == `OP_ARGMIN);

wire src_a_busy = reads_rs1 && busy_cur[src_reg_a] && !wb_clears_a;
wire src_b_busy = reads_rs2 && busy_cur[src_reg_b] && !wb_clears_b;
wire dest_busy  = reads_rd  && busy_cur[dest_reg]  && !wb_clears_d;

assign stall_issue = src_a_busy | src_b_busy | dest_busy;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        for (i = 0; i < `WARPS_PER_CORE; i = i + 1)
            busy[i] <= {`PE_REG_DEPTH{1'b0}};
    end else begin
        if (issue_valid && !stall_issue && writes_rd)
            busy[warp_id][dest_reg] <= 1'b1;
        if (writeback_valid)
            busy[writeback_warp_id][writeback_dest_reg] <= 1'b0;
    end
end

endmodule
