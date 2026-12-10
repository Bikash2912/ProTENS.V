`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

module core_top #(
    parameter LANES     = `WARP_SIZE,
    parameter DATA_W    = `DATA_W,
    parameter IN_DEPTH  = `TILE_IN_DEPTH,
    parameter WGT_DEPTH = `TILE_WGT_DEPTH,
    parameter OUT_DEPTH = `TILE_OUT_DEPTH,


    parameter INPUT_FILE  = "",
    parameter WEIGHT_FILE = "",
    parameter BIAS_FILE   = "",
    parameter CORE_ID     = 0,
    parameter USE_SHARED_ACT = 0,

    parameter [`WARPS_PER_CORE-1:0] WARP_ENABLE = 1'b1
)(
    input  wire clk,
    input  wire reset,
    input  wire start_kernel,

    input  wire [`PROGRAM_ADDR_W-1:0] start_pc,

    input  wire [`INSTR_W-1:0]        instruction_mem_data,
    output wire [`PROGRAM_ADDR_W-1:0] rom_addr_out,

    input  wire                       load_valid,
    input  wire [1:0]                 load_target,
    input  wire [`TILE_ADDR_W-1:0]    load_addr,
    input  wire [LANES*DATA_W-1:0]    load_data,
    input  wire [LANES-1:0]           load_lane_en,
    output wire                       load_ready,

    // Runtime bias write port (programmable without re-synthesis)
    input  wire                       host_rd_en,
    input  wire [`TILE_ADDR_W-1:0]    host_rd_addr,
    input  wire                       bias_we,
    input  wire [`TILE_ADDR_W-1:0]    bias_wr_addr,
    input  wire [LANES*DATA_W-1:0]    bias_wdata,

    output wire [LANES*8-1:0]         dbg_thread_id_bus,  // {warp_id, lane_id} per lane
    output wire [LANES*DATA_W-1:0]    dbg_tile_row,       // last result-tile row read

    output wire core_done,
    output wire core_active,                // 1 while this core has a program in flight
    output wire signed [31:0] core_result,  // generic export (REDUCE result of last op)
    output wire [LANES*DATA_W-1:0] core_result_row, // full per-class logits row (Gap 2):
                                                     // last SYS_DRAIN row with the
                                                     // SYSDRAIN_PUBLISH_FLAG set

    // External Shared Activation RAM Interface (V3: logical bank offsets)
    output wire [`ACT_OFF_W-1:0]      act_rd_addr,
    input  wire [LANES*DATA_W-1:0]    act_rd_data,
    output wire                       act_wr_en,
    output wire [`ACT_OFF_W-1:0]      act_wr_addr,
    output wire [LANES*DATA_W-1:0]    act_wr_data,
    output wire [LANES-1:0]           act_wr_mask,
    input  wire [LANES*DATA_W-1:0]    act_wr_rdata,

    // V3 control / status
    input  wire                       act_wide_mode,
    output wire                       bank_toggle_req,
    output wire                       final_argmin_flag,
    output wire                       pool_cfg_we,
    output wire                       pool_cfg_en,
    output wire [`POOL_W_BITS-1:0]    pool_cfg_w,
    output wire [`ACT_OFF_W-1:0]      pool_cfg_base,
    output wire                       pool_cfg_mode,
    output wire                       gap_cfg_we,
    output wire [`GAP_CFG_W-1:0]      gap_cfg_bus
);

wire        exec_busy, exec_done;
wire        exec_busy_int, exec_done_int;   // declared up front: using these in
                                            // the port map before declaring them
                                            // created an implicit 1-bit net that
                                            // some tools flag as a redeclaration
wire [`OPCODE_W-1:0]      buf_opcode;
wire [`REG_ADDR_W-1:0]    buf_dest, buf_srcA, buf_srcB;
wire [4:0]                buf_shamt;
wire                      buf_shift_dir;
wire signed [`IMM_W-1:0]  buf_imm;
wire        issue_valid, buffer_full, buffer_valid;
wire [`WARP_ID_W-1:0] issue_warp;
wire        scoreboard_stall, core_stall;
wire        flag_any_eq, flag_all_eq, exec_loop_taken;
reg         exec_is_loop;
reg [`PROGRAM_ADDR_W-1:0] exec_branch_target;

wire pipeline_stall = exec_busy | core_stall | scoreboard_stall | buffer_full;
wire exec_stall     = exec_busy | core_stall | scoreboard_stall;

wire        kernel_active, kernel_load_en;
wire [`PROGRAM_ADDR_W-1:0] kernel_start_pc;

reg [31:0] iteration_count;
reg exec_done_d;
reg [`WARP_ID_W-1:0] exec_warp_id;
reg exec_ready_reg, start_pulse;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        exec_warp_id <= 0;
        exec_is_loop <= 1'b0;
        exec_branch_target <= 0;
    end
    else if (start_pulse) begin
        exec_warp_id <= issue_warp;
        exec_is_loop <= (buf_opcode == `OP_LOOP);
        exec_branch_target <= buf_imm[`PROGRAM_ADDR_W-1:0];
    end
end

reg [`PE_REG_ADDR_W-1:0] exec_dest_reg;
always @(posedge clk or posedge reset) begin
    if (reset)            exec_dest_reg <= 0;
    else if (start_pulse) exec_dest_reg <= buf_dest[`PE_REG_ADDR_W-1:0];
end

always @(posedge clk or posedge reset) begin
    if (reset) exec_done_d <= 0;
    else       exec_done_d <= exec_done;
end

always @(posedge clk or posedge reset) begin
    if (reset)             iteration_count <= 0;
    else if (kernel_load_en) iteration_count <= 0;   // fresh run
    else if (exec_done_d)  iteration_count <= iteration_count + 1'b1;
end

// core_done: HALT executed, or a generous iteration ceiling as a safety net
// against a runaway/incorrect program during bring-up. Real programs end with
// HALT.
//
// core_running is what makes a SECOND run possible. Previously core_done went
// high at the first HALT and stayed high forever, so the device FSM saw
// "already finished" the instant it was restarted and skipped straight to
// DONE without the cores executing anything. core_running is raised the
// moment this core accepts a new program and lowered when that program ends,
// and core_done is only meaningful when it is low. device_control waits for
// core_active before it starts watching core_done.
reg halt_seen;
reg watchdog_fault;
reg core_running;
localparam [31:0] MAX_ITERATIONS = 32'd1000000;
wire watchdog_triggered = (iteration_count >= MAX_ITERATIONS);
wire core_kernel_done = halt_seen | watchdog_triggered;

always @(posedge clk or posedge reset) begin
    if (reset)                    core_running <= 1'b0;
    else if (kernel_load_en)      core_running <= 1'b1;
    else if (core_kernel_done)    core_running <= 1'b0;
end

always @(posedge clk or posedge reset) begin
    if (reset) watchdog_fault <= 1'b0;
    else if (kernel_load_en) watchdog_fault <= 1'b0;
    else if (watchdog_triggered && !halt_seen) watchdog_fault <= 1'b1;
end

// synthesis translate_off
always @(posedge clk) if (watchdog_fault) $display("WARNING: Core watchdog triggered — program did not HALT within %0d iterations", MAX_ITERATIONS);
// synthesis translate_on

assign core_active = core_running;
assign core_done   = core_kernel_done & ~core_running;

kernel_loader loader (
    .clk(clk), .reset(reset),
    .start_kernel(start_kernel),
    .start_pc_in(start_pc),
    .kernel_active(kernel_active),
    .kernel_start_pc(kernel_start_pc),
    .kernel_load_en(kernel_load_en)
);

// Branch/jump PC redirect (resolved here; systolic_core_execute only
// reports flags for CMP-derived conditions)
reg                         branch_redirect;
reg [`WARP_ID_W-1:0]        branch_warp;
reg [`PROGRAM_ADDR_W-1:0]   branch_target;

wire [`PROGRAM_ADDR_W-1:0] pc_value;
wire [`WARP_ID_W-1:0]      selected_warp;
wire       pc_inc;

wire pc_load_en = kernel_load_en | branch_redirect;
wire [`WARP_ID_W-1:0] pc_warp_id = branch_redirect ? branch_warp : issue_warp;
wire [`PROGRAM_ADDR_W-1:0] pc_start_val = branch_redirect ? branch_target : kernel_start_pc;

warp_pc warp_pc_unit (
    .clk(clk), .reset(reset),
    .warp_id(pc_warp_id),
    .load_en(pc_load_en),
    .start_pc(pc_start_val),
    .pc_inc(pc_inc),
    .pc_value(pc_value)
);

scoreboard scoreboard_unit (
    .clk(clk), .reset(reset),
    .issue_valid(issue_valid & buffer_valid),
    .writeback_valid(exec_done),
    .opcode(buf_opcode),
    .dest_reg(buf_dest[`PE_REG_ADDR_W-1:0]),
    .writeback_dest_reg(exec_dest_reg),
    .src_reg_a(buf_srcA[`PE_REG_ADDR_W-1:0]),
    .src_reg_b(buf_srcB[`PE_REG_ADDR_W-1:0]),
    .writeback_warp_id(exec_warp_id),
    .warp_id(issue_warp),
    .stall_issue(scoreboard_stall)
);

wire [`WARPS_PER_CORE*2-1:0] warp_status_bus;
wire [1:0] warp_status_arr [0:`WARPS_PER_CORE-1];
reg  [`WARPS_PER_CORE-1:0]   warp_write_enable_arr;
reg  [1:0]                   warp_status_in_arr [0:`WARPS_PER_CORE-1];

genvar w;
generate
    for (w = 0; w < `WARPS_PER_CORE; w = w + 1) begin : warp_tables
        warp_state_table wst (
            .clk(clk), .reset(reset),
            .warp_id(w[`WARP_ID_W-1:0]),
            .write_enable(warp_write_enable_arr[w]),
            .status_in(warp_status_in_arr[w]),
            .status_out(warp_status_arr[w])
        );
    end
    for (w = 0; w < `WARPS_PER_CORE; w = w + 1) begin : warp_status_pack
        assign warp_status_bus[w*2 +: 2] = warp_status_arr[w];
    end
endgenerate

integer k;
always @(posedge clk or posedge reset) begin
    if (reset) begin
        for (k = 0; k < `WARPS_PER_CORE; k = k + 1) begin
            warp_write_enable_arr[k] <= 0;
            warp_status_in_arr[k]    <= `WARP_WAITING;
        end
    end else begin
        for (k = 0; k < `WARPS_PER_CORE; k = k + 1)
            warp_write_enable_arr[k] <= 0;

        if (kernel_load_en) begin
            for (k = 0; k < `WARPS_PER_CORE; k = k + 1) begin
                warp_write_enable_arr[k] <= 1;
                warp_status_in_arr[k]    <= WARP_ENABLE[k] ? `WARP_READY : `WARP_DONE;
            end
        end

        if (issue_valid & buffer_valid) begin
            warp_write_enable_arr[issue_warp] <= 1;
            warp_status_in_arr[issue_warp]    <= `WARP_RUNNING;
        end
        if (exec_done) begin
            warp_write_enable_arr[exec_warp_id] <= 1;
            warp_status_in_arr[exec_warp_id]    <= `WARP_READY;
        end
    end
end

wire warp_valid;

warp_scheduler scheduler (
    .clk(clk), .reset(reset),
    .warp_status_bus(warp_status_bus),
    .selected_warp(selected_warp),
    .warp_valid(warp_valid),
    .core_stall(core_stall)
);

issue_unit issue_stage (
    .clk(clk), .reset(reset),
    .selected_warp(selected_warp),
    .warp_valid(warp_valid),
    .issue_warp(issue_warp),
    .issue_valid(issue_valid),
    .pipeline_stall(pipeline_stall)
);

wire [`INSTR_W-1:0] instruction;
wire        fetch_valid;
wire        fetch_inflight;
wire [2:0]  buffer_count;
// Front-end flush: a taken branch/loop redirect, or a new kernel starting (drop any stale
// fetch/buffer contents left over from the previous run).
wire        front_flush = branch_redirect | kernel_load_en;
wire        front_redirect_next;   // a redirect (taken LOOP/BRANCH, JUMP) will assert branch_redirect next cycle
wire        halt_next;             // HALT is being dispatched this cycle
// Fetch runs ahead of execution, throttled only by instruction-buffer space (buffered +
// in-flight words). It no longer depends on the executor being idle.
wire        fetch_space = ({1'b0,buffer_count} + {3'b0,fetch_inflight} + {3'b0,fetch_valid}) < 4'd4;
wire        fetch_en    = core_running & fetch_space & ~halt_seen & ~front_flush;   // core_running works for both a pulsed and a held start_kernel
wire [`PROGRAM_ADDR_W-1:0] rom_addr;
assign rom_addr_out = rom_addr;

fetch_unit fetch (
    .clk(clk), .reset(reset),
    .issue_warp(issue_warp),
    .issue_valid(fetch_en),
    .pc_value(pc_value),
    .instruction_mem_data(instruction_mem_data),
    .rom_addr(rom_addr),
    .instruction(instruction),
    .fetch_valid(fetch_valid),
    .inflight(fetch_inflight),
    .flush(front_flush)
);

wire [`OPCODE_W-1:0]     opcode;
wire [`REG_ADDR_W-1:0]   dest, srcA, srcB;
wire [4:0]                shamt;
wire                      shift_dir;
wire signed [`IMM_W-1:0]  immediate;
wire                      decode_valid;

decoder decode (
    .instruction(instruction),
    .fetch_valid(fetch_valid),
    .opcode(opcode), .rd(dest), .rs1(srcA), .rs2(srcB),
    .shamt(shamt), .shift_dir(shift_dir), .imm(immediate),
    .decode_valid(decode_valid)
);

always @(posedge clk or posedge reset) begin
    if (reset) exec_ready_reg <= 1;
    else begin
        if (start_pulse)    exec_ready_reg <= 0;
        else if (exec_done) exec_ready_reg <= 1;
    end
end
wire exec_ready = exec_ready_reg;

// Dispatch: exactly ONE single-cycle pulse per instruction, launched only when the
// buffer holds an instruction and the executor is idle. (The old logic launched on every
// idle cycle -- including with an empty buffer -- and could raise two consecutive pulses,
// each of which popped a buffer entry although the executor accepts only one; it only
// worked because fetch also pushed every instruction twice.)
// No launch while a redirect/HALT is resolving: the buffer still holds wrong-path words.
always @(posedge clk or posedge reset) begin
    if (reset) start_pulse <= 0;
    else if (branch_redirect | front_redirect_next | halt_next | halt_seen) start_pulse <= 0;
    else start_pulse <= core_running & buffer_valid & exec_ready & ~exec_busy & ~start_pulse;
end

instruction_buffer instr_buf (
    .clk(clk), .reset(reset),
    .decode_valid(decode_valid),
    .exec_ready(exec_ready),
    .opcode(opcode), .dest_reg(dest),
    .src_reg_a(srcA), .src_reg_b(srcB),
    .shamt(shamt), .shift_dir(shift_dir), .imm(immediate),
    .start_execution(start_pulse),
    .buf_opcode(buf_opcode), .buf_dest(buf_dest),
    .buf_srcA(buf_srcA), .buf_srcB(buf_srcB),
    .buf_shamt(buf_shamt), .buf_shift_dir(buf_shift_dir), .buf_imm(buf_imm),
    .buffer_valid(buffer_valid),
    .buffer_full(buffer_full),
    .buffer_count(buffer_count),
    .flush(front_flush)
);

// Control-flow instructions (BRANCH/JUMP/LOOP/HALT) are intercepted here,
// not dispatched into systolic_core_execute.
wire is_ctrl_flow = (buf_opcode == `OP_BRANCH) || (buf_opcode == `OP_JUMP) ||
                     (buf_opcode == `OP_HALT);
wire exec_start_pulse = start_pulse & ~is_ctrl_flow;
wire ctrl_start_pulse = start_pulse &  is_ctrl_flow;
reg ctrl_done_d;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        branch_redirect <= 0;
        branch_warp     <= 0;
        branch_target   <= 0;
        halt_seen       <= 0;
        ctrl_done_d     <= 0;
    end else begin
        branch_redirect <= 0;
        ctrl_done_d     <= 0;
 
        if (kernel_load_en) halt_seen <= 1'b0;
        if (ctrl_start_pulse) begin
            ctrl_done_d <= 1'b1; // 1-cycle "done" for control-flow ops
            case (buf_opcode)
                `OP_JUMP: begin
                    branch_redirect <= 1'b1;
                    branch_warp     <= issue_warp;
                    branch_target   <= buf_imm[`PROGRAM_ADDR_W-1:0];
                end
                `OP_BRANCH: begin
                    if (flag_any_eq) begin
                        branch_redirect <= 1'b1;
                        branch_warp     <= issue_warp;
                        branch_target   <= buf_imm[`PROGRAM_ADDR_W-1:0];
                    end
                end
                `OP_HALT: halt_seen <= 1'b1;
                default: ;
            endcase
        end
        // LOOP is executed by the core executor so it can decrement the
        // designated scalar register. Redirect only after its completion.
        if (exec_done && exec_is_loop && exec_loop_taken) begin
            branch_redirect <= 1'b1;
            branch_warp <= exec_warp_id;
            branch_target <= exec_branch_target;
        end
    end
end

wire ctrl_flow_done = ctrl_done_d;

systolic_core_execute #(
    .LANES(LANES), .DATA_W(DATA_W),
    .IN_DEPTH(IN_DEPTH), .WGT_DEPTH(WGT_DEPTH), .OUT_DEPTH(OUT_DEPTH),
    .INPUT_FILE(INPUT_FILE), .WEIGHT_FILE(WEIGHT_FILE), .BIAS_FILE(BIAS_FILE),
    .CORE_ID(CORE_ID), .USE_SHARED_ACT(USE_SHARED_ACT)
) core_exec (
    .clk(clk), .reset(reset),
    .start(exec_start_pulse),
    .bank_reset(kernel_load_en),   // v2: every new run starts reading Bank A
    .opcode(buf_opcode),
    .rd(buf_dest), .rs1(buf_srcA), .rs2(buf_srcB),
    .imm(buf_imm), .shamt(buf_shamt), .shift_dir(buf_shift_dir),
    .warp_id(exec_warp_id),
    .busy(exec_busy_int),
    .done(exec_done_int),
    .flag_any_eq(flag_any_eq), .flag_all_eq(flag_all_eq), .loop_taken(exec_loop_taken),
    .reduce_result(core_result),
    .load_valid(load_valid), .load_target(load_target),
    .load_addr(load_addr), .load_data(load_data), .load_lane_en(load_lane_en),
    .load_ready(load_ready),
    // Runtime bias write port
    .bias_we(bias_we), .bias_wr_addr(bias_wr_addr), .bias_wdata(bias_wdata),
    .dbg_tile_row(dbg_tile_row),
    .host_rd_en(host_rd_en), .host_rd_addr(host_rd_addr),
    .final_result_row(core_result_row),
    .act_rd_addr(act_rd_addr),
    .act_rd_data(act_rd_data),
    .act_wr_en(act_wr_en),
    .act_wr_addr(act_wr_addr),
    .act_wr_data(act_wr_data),
    .act_wr_mask(act_wr_mask),
    .act_wr_rdata(act_wr_rdata),
    .act_wide_mode(act_wide_mode),
    .bank_toggle_req(bank_toggle_req),
    .final_argmin_flag(final_argmin_flag),
    .pool_cfg_we(pool_cfg_we), .pool_cfg_en(pool_cfg_en),
    .pool_cfg_w(pool_cfg_w), .pool_cfg_base(pool_cfg_base),
    .pool_cfg_mode(pool_cfg_mode),
    .gap_cfg_we(gap_cfg_we), .gap_cfg_bus(gap_cfg_bus)
);

// thread_id_generator — previously dangling glue with no consumer, which
// synthesis would have stripped. It now has a real job: one instance per
// physical lane produces that lane's {warp_id, lane_id} thread id for the
// warp currently occupying the executor, packed into a debug bus. Probe
// dbg_thread_id_bus with an ILA during board bring-up to see which warp owns
// the array at any moment, or hang a trace FIFO off it.
genvar tl;
generate
    for (tl = 0; tl < LANES; tl = tl + 1) begin : thread_ids
        thread_id_generator tid (
            .warp_id(exec_warp_id),
            .lane_id(tl[3:0]),
            .thread_id(dbg_thread_id_bus[tl*8 +: 8])
        );
    end
endgenerate

assign exec_busy = exec_busy_int;
assign exec_done = exec_done_int | ctrl_flow_done;

assign pc_inc = fetch_en;   // pc advances exactly once per issued fetch request


// No new instruction may launch in the cycle a redirect or HALT is resolving: the buffer
// still holds the (wrong-path) fall-through instructions until the flush lands.
assign halt_next = ctrl_start_pulse & (buf_opcode == `OP_HALT);
assign front_redirect_next =
      (ctrl_start_pulse & ((buf_opcode == `OP_JUMP) | ((buf_opcode == `OP_BRANCH) & flag_any_eq)))
    | (exec_done & exec_is_loop & exec_loop_taken);

endmodule
