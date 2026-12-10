`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

module top #(
    // ---- program image -----------------------------------------------------
    // One line per instruction, 8 hex digits. Holds up to MODEL_SLOTS programs
    // back to back; slot n starts at instruction n*PROG_SLOT_SIZE.
    parameter PROGRAM_FILE = "",

    // ---- per-core tile contents -------------------------------------------
    // One line per 16-byte row, 32 hex digits, lane 0 in the LOW byte.
    parameter INPUT_FILE        = "",
    parameter CORE0_WEIGHT_FILE = "",
    parameter CORE1_WEIGHT_FILE = "",
    parameter CORE2_WEIGHT_FILE = "",
    parameter CORE3_WEIGHT_FILE = "",
    parameter CORE0_BIAS_FILE   = "",
    parameter CORE1_BIAS_FILE   = "",
    parameter CORE2_BIAS_FILE   = "",
    parameter CORE3_BIAS_FILE   = "",

    parameter IN_DEPTH  = `TILE_IN_DEPTH,
    parameter WGT_DEPTH = `TILE_WGT_DEPTH,
    parameter OUT_DEPTH = `TILE_OUT_DEPTH,

 
    parameter [`WARPS_PER_CORE-1:0] WARP_ENABLE = 1'b1
)(
    input  wire clk,
    input  wire reset,

    input  wire start,
    output wire done,
    output wire busy,

    // which resident model to run (program slot select) - REMOVED for single-model pipeline
    // input  wire [1:0] model_sel,

    input  wire                          prog_wr_en,
    input  wire [`PROGRAM_ADDR_W-1:0]    prog_wr_addr,
    input  wire [`INSTR_W-1:0]           prog_wr_data,

    input  wire                          load_valid,
    input  wire [1:0]                    load_core_sel,
    input  wire                          load_broadcast,
    input  wire [1:0]                    load_target,    // 0 = input, 1 = weight
    input  wire [`TILE_ADDR_W-1:0]       load_addr,
    input  wire [`WARP_SIZE*`DATA_W-1:0] load_data,
    input  wire [`WARP_SIZE-1:0]         load_lane_en,
    output wire                          load_ready,

    // Per-core runtime bias write ports (flat names - Verilog-2001 compatible)
    // Host readback of the output tile (idle only); data returns on dbg_tile_row
    input  wire                          host_rd_en,
    input  wire [`TILE_ADDR_W-1:0]       host_rd_addr,

    input  wire                          bias_we_0,
    input  wire [`TILE_ADDR_W-1:0]       bias_wr_addr_0,
    input  wire [`WARP_SIZE*`DATA_W-1:0] bias_wdata_0,
    input  wire                          bias_we_1,
    input  wire [`TILE_ADDR_W-1:0]       bias_wr_addr_1,
    input  wire [`WARP_SIZE*`DATA_W-1:0] bias_wdata_1,
    input  wire                          bias_we_2,
    input  wire [`TILE_ADDR_W-1:0]       bias_wr_addr_2,
    input  wire [`WARP_SIZE*`DATA_W-1:0] bias_wdata_2,
    input  wire                          bias_we_3,
    input  wire [`TILE_ADDR_W-1:0]       bias_wr_addr_3,
    input  wire [`WARP_SIZE*`DATA_W-1:0] bias_wdata_3,

    // Host Direct Activation RAM Write Port (V3: RAW 12-bit row = {bank, offset})
    input  wire                          host_act_wr_en,
    input  wire [`ACT_ADDR_W-1:0]        host_act_wr_addr,
    input  wire [`WARP_SIZE*`DATA_W-1:0] host_act_wr_data,
    input  wire [`WARP_SIZE-1:0]         host_act_wr_mask,

    // Host Direct Activation RAM Read Port (replica 0 read port, IDLE ONLY).
    // While host_act_rd_en is high, host_act_rd_addr overrides core 0's activation read
    // address; the 128-bit row appears on host_act_rd_data ONE clock later (sync BRAM read).
    // The wrapper only raises host_act_rd_en for a single cycle per AXI read, and the driver
    // only reads between layers, so core 0 never sees a corrupted address while running.
    input  wire                          host_act_rd_en,
    input  wire [`ACT_ADDR_W-1:0]        host_act_rd_addr,
    output wire [`WARP_SIZE*`DATA_W-1:0] host_act_rd_data,

    // ---- V3 mode flags / status ---------------------------------------------
    input  wire                          act_wide_mode,   // 0 = V2 9-bit offsets, 1 = V3 11-bit
    input  wire                          argmin_force,    // host-forced ArgMin (OR'd with microcode flag)
    input  wire [3:0]                    num_classes,     // classes scanned by the comparator (0 => 10)
    input  wire                          host_bank_we,    // host override of the ping-pong bank (idle only)
    input  wire                          host_bank_val,
    output wire                          act_bank_state,  // physical READ bank (final output is in the other)
    output wire                          pool_active,
    output wire                          argmin_active,   // comparator currently in ArgMin mode

    // ---- results and debug -------------------------------------------------
    output wire signed [31:0]            result_out,     // legacy scalar REDUCE export (kept, additive)
    output wire [31:0]                   class_id_out,   // Gap 3: hardware classification decision
    output wire [`NUM_CORES-1:0]         core_done_bus,

    // GAP 4: Individual Class Logits (Signed 8-bit scores for Digits 0 to 9)
    output wire signed [7:0]             class_logit_0,
    output wire signed [7:0]             class_logit_1,
    output wire signed [7:0]             class_logit_2,
    output wire signed [7:0]             class_logit_3,
    output wire signed [7:0]             class_logit_4,
    output wire signed [7:0]             class_logit_5,
    output wire signed [7:0]             class_logit_6,
    output wire signed [7:0]             class_logit_7,
    output wire signed [7:0]             class_logit_8,
    output wire signed [7:0]             class_logit_9,
    output wire signed [31:0]            winning_logit_out,

    input  wire [1:0]                    dbg_core_sel,
    output wire [`WARP_SIZE*8-1:0]       dbg_thread_id_bus,
    output wire [`WARP_SIZE*`DATA_W-1:0] dbg_tile_row
);

localparam NUM_CORES = `NUM_CORES;
localparam LANES     = `WARP_SIZE;
localparam DATA_W    = `DATA_W;
localparam ROW_W     = LANES * DATA_W;

wire core_enable;
wire [NUM_CORES-1:0]   core_active_bus;
wire [NUM_CORES-1:0]   block_valid;
wire [NUM_CORES*4-1:0] block_id;

device_control devctl (
    .clk(clk), .reset(reset),
    .start_kernel(start),
    .core_done(core_done_bus),
    .core_active(core_active_bus),
    .core_enable(core_enable),
    .accel_busy(busy),
    .kernel_done(done)
);

dispatcher disp (
    .clk(clk), .reset(reset),
    .core_enable(core_enable),
    .block_valid(block_valid),
    .block_id(block_id)
);

wire [`PROGRAM_ADDR_W-1:0] slot_base_pc = 0;

wire [NUM_CORES*`PROGRAM_ADDR_W-1:0] rom_rd_addr;
wire [NUM_CORES*`INSTR_W-1:0]        rom_rd_data;

shared_instruction_ram #(
    .NUM_RD(NUM_CORES),
    .INIT_FILE(PROGRAM_FILE)
) prog_mem (
    .clk(clk),
    .wr_en(prog_wr_en), .wr_addr(prog_wr_addr), .wr_data(prog_wr_data),
    .rd_addr(rom_rd_addr), .rd_data(rom_rd_data)
);

wire [NUM_CORES-1:0] core_load_valid;
wire [NUM_CORES-1:0] core_load_ready;

// Step 7: when load_broadcast is asserted, the same write reaches all 4
// cores' input BRAMs in the same cycle (the real external-input data path
// for the FPGA board, e.g. a camera/sensor frame); otherwise a transaction
// still targets exactly one core via load_core_sel, as before.
assign core_load_valid[0] = load_valid && (load_broadcast || load_core_sel == 2'd0);
assign core_load_valid[1] = load_valid && (load_broadcast || load_core_sel == 2'd1);
assign core_load_valid[2] = load_valid && (load_broadcast || load_core_sel == 2'd2);
assign core_load_valid[3] = load_valid && (load_broadcast || load_core_sel == 2'd3);
assign load_ready         = load_broadcast ? &core_load_ready : core_load_ready[load_core_sel];
// load_target, load_addr, load_data, load_lane_en are already single shared
// buses (not per-core), so they naturally reach all four cores' tile
// buffers once core_load_valid is asserted for all of them — no further
// per-core plumbing needed beyond the valid/ready change above.

// Cores — four explicit instances so each can carry its own weight/input file.
wire [NUM_CORES-1:0]           core_done_int;
wire signed [NUM_CORES*32-1:0] core_result_bus;      // legacy scalar REDUCE export (kept, additive)
wire        [NUM_CORES*ROW_W-1:0] core_result_row_bus; // Gap 2/4: full per-class logits row per core
wire [`PROGRAM_ADDR_W-1:0]     rom_addr_c0, rom_addr_c1, rom_addr_c2, rom_addr_c3;
wire [LANES*8-1:0]             dbg_tid_c0, dbg_tid_c1, dbg_tid_c2, dbg_tid_c3;
wire [ROW_W-1:0]               dbg_row_c0, dbg_row_c1, dbg_row_c2, dbg_row_c3;

wire [`ACT_OFF_W-1:0]          act_rd_addr_c0, act_rd_addr_c1, act_rd_addr_c2, act_rd_addr_c3;
wire [ROW_W-1:0]               act_rd_data_c0, act_rd_data_c1, act_rd_data_c2, act_rd_data_c3;
wire                           act_wr_en_c0,   act_wr_en_c1,   act_wr_en_c2,   act_wr_en_c3;
wire [`ACT_OFF_W-1:0]          act_wr_addr_c0, act_wr_addr_c1, act_wr_addr_c2, act_wr_addr_c3;
wire [ROW_W-1:0]               act_wr_data_c0, act_wr_data_c1, act_wr_data_c2, act_wr_data_c3;
wire [LANES-1:0]               act_wr_mask_c0, act_wr_mask_c1, act_wr_mask_c2, act_wr_mask_c3;
wire [ROW_W-1:0]               act_wr_rdata_c0, act_wr_rdata_c1, act_wr_rdata_c2, act_wr_rdata_c3;

// Host read enable: written as if/else on purpose (V2 idiom) - if a testbench
// leaves host_act_rd_en unconnected (z), `if (z)` takes the else branch and
// core 0 keeps its own read port.
reg host_act_rd_en_safe;
always @* begin
    if (host_act_rd_en) host_act_rd_en_safe = 1'b1;
    else                host_act_rd_en_safe = 1'b0;
end

// V3 control from core 0 (all cores run the same program in lockstep)
wire [NUM_CORES-1:0]       bank_toggle_req_bus;
wire [NUM_CORES-1:0]       argmin_flag_bus;
wire                       pool_cfg_we_c0, pool_cfg_en_c0;
wire [`POOL_W_BITS-1:0]    pool_cfg_w_c0;
wire [`ACT_OFF_W-1:0]      pool_cfg_base_c0;
wire                       pool_cfg_mode_c0;
wire                       gap_cfg_we_c0;
wire [`GAP_CFG_W-1:0]      gap_cfg_bus_c0;

// ---------------------------------------------------------------------------
// V3 64 KiB double-buffered ping-pong activation RAM (+ streaming MaxPool).
// Host read now has its own RAW port inside the RAM (replica 0, idle only).
// ---------------------------------------------------------------------------
shared_activation_ram #(
    .OFF_W(`ACT_OFF_W),
    .LANES(LANES),
    .DATA_W(DATA_W),
    .ROW_W(ROW_W),
    .POOL_MAX_W(`POOL_MAX_W),
    .INPUT_FILE(INPUT_FILE)
) shared_act_ram (
    .clk(clk),
    .reset(reset),

    .bank_reset(start),                       // every run starts reading bank_0
    .layer_toggle(bank_toggle_req_bus[0]),
    .host_bank_we(host_bank_we),
    .host_bank_val(host_bank_val),
    .bank_state(act_bank_state),

    .pool_cfg_we(pool_cfg_we_c0),
    .pool_cfg_en(pool_cfg_en_c0),
    .pool_cfg_w(pool_cfg_w_c0),
    .pool_cfg_base(pool_cfg_base_c0),
    .pool_cfg_mode(pool_cfg_mode_c0),
    .pool_active(pool_active),
    .gap_cfg_we(gap_cfg_we_c0),
    .gap_cfg_bus(gap_cfg_bus_c0),

    .act_rd_addr_0(act_rd_addr_c0), .act_rd_data_0(act_rd_data_c0),
    .act_wr_en_0(act_wr_en_c0), .act_wr_addr_0(act_wr_addr_c0),
    .act_wr_data_0(act_wr_data_c0), .act_wr_mask_0(act_wr_mask_c0),
    .act_wr_rdata_0(act_wr_rdata_c0),

    .act_rd_addr_1(act_rd_addr_c1), .act_rd_data_1(act_rd_data_c1),
    .act_wr_en_1(act_wr_en_c1), .act_wr_addr_1(act_wr_addr_c1),
    .act_wr_data_1(act_wr_data_c1), .act_wr_mask_1(act_wr_mask_c1),
    .act_wr_rdata_1(act_wr_rdata_c1),

    .act_rd_addr_2(act_rd_addr_c2), .act_rd_data_2(act_rd_data_c2),
    .act_wr_en_2(act_wr_en_c2), .act_wr_addr_2(act_wr_addr_c2),
    .act_wr_data_2(act_wr_data_c2), .act_wr_mask_2(act_wr_mask_c2),
    .act_wr_rdata_2(act_wr_rdata_c2),

    .act_rd_addr_3(act_rd_addr_c3), .act_rd_data_3(act_rd_data_c3),
    .act_wr_en_3(act_wr_en_c3), .act_wr_addr_3(act_wr_addr_c3),
    .act_wr_data_3(act_wr_data_c3), .act_wr_mask_3(act_wr_mask_c3),
    .act_wr_rdata_3(act_wr_rdata_c3),

    .host_wr_en(host_act_wr_en),
    .host_wr_addr(host_act_wr_addr),
    .host_wr_data(host_act_wr_data),
    .host_wr_mask(host_act_wr_mask),
    .host_rd_en(host_act_rd_en_safe),
    .host_rd_addr(host_act_rd_addr),
    .host_rd_data(host_act_rd_data)
);

assign rom_rd_addr[0*`PROGRAM_ADDR_W +: `PROGRAM_ADDR_W] = rom_addr_c0;
assign rom_rd_addr[1*`PROGRAM_ADDR_W +: `PROGRAM_ADDR_W] = rom_addr_c1;
assign rom_rd_addr[2*`PROGRAM_ADDR_W +: `PROGRAM_ADDR_W] = rom_addr_c2;
assign rom_rd_addr[3*`PROGRAM_ADDR_W +: `PROGRAM_ADDR_W] = rom_addr_c3;

core_top #(
    .IN_DEPTH(IN_DEPTH), .WGT_DEPTH(WGT_DEPTH), .OUT_DEPTH(OUT_DEPTH),
    .WARP_ENABLE(WARP_ENABLE),
    .INPUT_FILE(INPUT_FILE), .WEIGHT_FILE(CORE0_WEIGHT_FILE), .BIAS_FILE(CORE0_BIAS_FILE),
    .CORE_ID(0), .USE_SHARED_ACT(1)
) core0 (
    .clk(clk), .reset(reset),
    .start_kernel(core_enable & block_valid[0]),
    .start_pc(slot_base_pc),
    .instruction_mem_data(rom_rd_data[0*`INSTR_W +: `INSTR_W]),
    .rom_addr_out(rom_addr_c0),
    .load_valid(core_load_valid[0]), .load_target(load_target),
    .load_addr(load_addr), .load_data(load_data), .load_lane_en(load_lane_en),
    .load_ready(core_load_ready[0]),
    .host_rd_en(host_rd_en), .host_rd_addr(host_rd_addr),
    .bias_we(bias_we_0), .bias_wr_addr(bias_wr_addr_0), .bias_wdata(bias_wdata_0),
    .dbg_thread_id_bus(dbg_tid_c0), .dbg_tile_row(dbg_row_c0),
    .core_done(core_done_int[0]), .core_active(core_active_bus[0]),
    .core_result(core_result_bus[0*32 +: 32]),
    .core_result_row(core_result_row_bus[0*ROW_W +: ROW_W]),
    .act_rd_addr(act_rd_addr_c0), .act_rd_data(act_rd_data_c0),
    .act_wr_en(act_wr_en_c0), .act_wr_addr(act_wr_addr_c0),
    .act_wr_data(act_wr_data_c0), .act_wr_mask(act_wr_mask_c0),
    .act_wr_rdata(act_wr_rdata_c0),
    .act_wide_mode(act_wide_mode),
    .bank_toggle_req(bank_toggle_req_bus[0]),
    .final_argmin_flag(argmin_flag_bus[0]),
    .pool_cfg_we(pool_cfg_we_c0), .pool_cfg_en(pool_cfg_en_c0),
    .pool_cfg_w(pool_cfg_w_c0), .pool_cfg_base(pool_cfg_base_c0),
    .pool_cfg_mode(pool_cfg_mode_c0),
    .gap_cfg_we(gap_cfg_we_c0), .gap_cfg_bus(gap_cfg_bus_c0)
);

core_top #(
    .IN_DEPTH(IN_DEPTH), .WGT_DEPTH(WGT_DEPTH), .OUT_DEPTH(OUT_DEPTH),
    .WARP_ENABLE(WARP_ENABLE),
    .INPUT_FILE(INPUT_FILE), .WEIGHT_FILE(CORE1_WEIGHT_FILE), .BIAS_FILE(CORE1_BIAS_FILE),
    .CORE_ID(1), .USE_SHARED_ACT(1)
) core1 (
    .clk(clk), .reset(reset),
    .start_kernel(core_enable & block_valid[1]),
    .start_pc(slot_base_pc),
    .instruction_mem_data(rom_rd_data[1*`INSTR_W +: `INSTR_W]),
    .rom_addr_out(rom_addr_c1),
    .load_valid(core_load_valid[1]), .load_target(load_target),
    .load_addr(load_addr), .load_data(load_data), .load_lane_en(load_lane_en),
    .load_ready(core_load_ready[1]),
    .host_rd_en(host_rd_en), .host_rd_addr(host_rd_addr),
    .bias_we(bias_we_1), .bias_wr_addr(bias_wr_addr_1), .bias_wdata(bias_wdata_1),
    .dbg_thread_id_bus(dbg_tid_c1), .dbg_tile_row(dbg_row_c1),
    .core_done(core_done_int[1]), .core_active(core_active_bus[1]),
    .core_result(core_result_bus[1*32 +: 32]),
    .core_result_row(core_result_row_bus[1*ROW_W +: ROW_W]),
    .act_rd_addr(act_rd_addr_c1), .act_rd_data(act_rd_data_c1),
    .act_wr_en(act_wr_en_c1), .act_wr_addr(act_wr_addr_c1),
    .act_wr_data(act_wr_data_c1), .act_wr_mask(act_wr_mask_c1),
    .act_wr_rdata(act_wr_rdata_c1),
    .act_wide_mode(act_wide_mode),
    .bank_toggle_req(bank_toggle_req_bus[1]),
    .final_argmin_flag(argmin_flag_bus[1]),
    .pool_cfg_we(), .pool_cfg_en(), .pool_cfg_w(), .pool_cfg_base(), .pool_cfg_mode(), .gap_cfg_we(), .gap_cfg_bus()
);

core_top #(
    .IN_DEPTH(IN_DEPTH), .WGT_DEPTH(WGT_DEPTH), .OUT_DEPTH(OUT_DEPTH),
    .WARP_ENABLE(WARP_ENABLE),
    .INPUT_FILE(INPUT_FILE), .WEIGHT_FILE(CORE2_WEIGHT_FILE), .BIAS_FILE(CORE2_BIAS_FILE),
    .CORE_ID(2), .USE_SHARED_ACT(1)
) core2 (
    .clk(clk), .reset(reset),
    .start_kernel(core_enable & block_valid[2]),
    .start_pc(slot_base_pc),
    .instruction_mem_data(rom_rd_data[2*`INSTR_W +: `INSTR_W]),
    .rom_addr_out(rom_addr_c2),
    .load_valid(core_load_valid[2]), .load_target(load_target),
    .load_addr(load_addr), .load_data(load_data), .load_lane_en(load_lane_en),
    .load_ready(core_load_ready[2]),
    .host_rd_en(host_rd_en), .host_rd_addr(host_rd_addr),
    .bias_we(bias_we_2), .bias_wr_addr(bias_wr_addr_2), .bias_wdata(bias_wdata_2),
    .dbg_thread_id_bus(dbg_tid_c2), .dbg_tile_row(dbg_row_c2),
    .core_done(core_done_int[2]), .core_active(core_active_bus[2]),
    .core_result(core_result_bus[2*32 +: 32]),
    .core_result_row(core_result_row_bus[2*ROW_W +: ROW_W]),
    .act_rd_addr(act_rd_addr_c2), .act_rd_data(act_rd_data_c2),
    .act_wr_en(act_wr_en_c2), .act_wr_addr(act_wr_addr_c2),
    .act_wr_data(act_wr_data_c2), .act_wr_mask(act_wr_mask_c2),
    .act_wr_rdata(act_wr_rdata_c2),
    .act_wide_mode(act_wide_mode),
    .bank_toggle_req(bank_toggle_req_bus[2]),
    .final_argmin_flag(argmin_flag_bus[2]),
    .pool_cfg_we(), .pool_cfg_en(), .pool_cfg_w(), .pool_cfg_base(), .pool_cfg_mode(), .gap_cfg_we(), .gap_cfg_bus()
);

core_top #(
    .IN_DEPTH(IN_DEPTH), .WGT_DEPTH(WGT_DEPTH), .OUT_DEPTH(OUT_DEPTH),
    .WARP_ENABLE(WARP_ENABLE),
    .INPUT_FILE(INPUT_FILE), .WEIGHT_FILE(CORE3_WEIGHT_FILE), .BIAS_FILE(CORE3_BIAS_FILE),
    .CORE_ID(3), .USE_SHARED_ACT(1)
) core3 (
    .clk(clk), .reset(reset),
    .start_kernel(core_enable & block_valid[3]),
    .start_pc(slot_base_pc),
    .instruction_mem_data(rom_rd_data[3*`INSTR_W +: `INSTR_W]),
    .rom_addr_out(rom_addr_c3),
    .load_valid(core_load_valid[3]), .load_target(load_target),
    .load_addr(load_addr), .load_data(load_data), .load_lane_en(load_lane_en),
    .load_ready(core_load_ready[3]),
    .host_rd_en(host_rd_en), .host_rd_addr(host_rd_addr),
    .bias_we(bias_we_3), .bias_wr_addr(bias_wr_addr_3), .bias_wdata(bias_wdata_3),
    .dbg_thread_id_bus(dbg_tid_c3), .dbg_tile_row(dbg_row_c3),
    .core_done(core_done_int[3]), .core_active(core_active_bus[3]),
    .core_result(core_result_bus[3*32 +: 32]),
    .core_result_row(core_result_row_bus[3*ROW_W +: ROW_W]),
    .act_rd_addr(act_rd_addr_c3), .act_rd_data(act_rd_data_c3),
    .act_wr_en(act_wr_en_c3), .act_wr_addr(act_wr_addr_c3),
    .act_wr_data(act_wr_data_c3), .act_wr_mask(act_wr_mask_c3),
    .act_wr_rdata(act_wr_rdata_c3),
    .act_wide_mode(act_wide_mode),
    .bank_toggle_req(bank_toggle_req_bus[3]),
    .final_argmin_flag(argmin_flag_bus[3]),
    .pool_cfg_we(), .pool_cfg_en(), .pool_cfg_w(), .pool_cfg_base(), .pool_cfg_mode(), .gap_cfg_we(), .gap_cfg_bus()
);

assign core_done_bus = core_done_int;

// ---------------------------------------------------------------------------
// Debug mux (ILA probe point).
// ---------------------------------------------------------------------------
assign dbg_thread_id_bus = (dbg_core_sel == 2'd0) ? dbg_tid_c0 :
                           (dbg_core_sel == 2'd1) ? dbg_tid_c1 :
                           (dbg_core_sel == 2'd2) ? dbg_tid_c2 : dbg_tid_c3;

assign dbg_tile_row      = (dbg_core_sel == 2'd0) ? dbg_row_c0 :
                           (dbg_core_sel == 2'd1) ? dbg_row_c1 :
                           (dbg_core_sel == 2'd2) ? dbg_row_c2 : dbg_row_c3;


// Assign legacy result_out to 0 since global_reduction was deleted
assign result_out = core_result_bus[(NUM_CORES-1)*32 +: 32];   // legacy scalar REDUCE export: last core's REDUCE result (restored; was tied to 0)

// Step 6 / Gap 3 & Gap 4: Classification decision and individual class logits
assign argmin_active = argmin_force | argmin_flag_bus[0];

global_argmax gargmax (
    .row0(core_result_row_bus[0*ROW_W +: ROW_W]),
    .row1(core_result_row_bus[1*ROW_W +: ROW_W]),
    .row2(core_result_row_bus[2*ROW_W +: ROW_W]),
    .row3(core_result_row_bus[3*ROW_W +: ROW_W]),
    .is_argmin_mode(argmin_active),
    .num_classes(num_classes),
    .logit_0(class_logit_0),
    .logit_1(class_logit_1),
    .logit_2(class_logit_2),
    .logit_3(class_logit_3),
    .logit_4(class_logit_4),
    .logit_5(class_logit_5),
    .logit_6(class_logit_6),
    .logit_7(class_logit_7),
    .logit_8(class_logit_8),
    .logit_9(class_logit_9),
    .winning_logit(winning_logit_out),
    .final_class(class_id_out)
);

endmodule
