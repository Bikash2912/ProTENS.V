`timescale 1ns / 1ps
`include "accelerator_pkg.vh"
module systolic_core_execute #(
    parameter ROWS = `ARRAY_ROWS,
    parameter COLS = `ARRAY_COLS,
    parameter LANES = `WARP_SIZE,
    parameter DATA_W = `DATA_W,
    parameter ACC_W  = `ACC_W,
    parameter TILE_ADDR_W = `TILE_ADDR_W,

    // tile-buffer geometry (see README "BRAM budget")
    parameter IN_DEPTH  = `TILE_IN_DEPTH,
    parameter WGT_DEPTH = `TILE_WGT_DEPTH,
    parameter OUT_DEPTH = `TILE_OUT_DEPTH,

    parameter INPUT_FILE  = "",
    parameter WEIGHT_FILE = "",
    parameter BIAS_FILE   = "",
    parameter CORE_ID     = 0,
    parameter USE_SHARED_ACT = 0,
    parameter ACT_OFF_W   = `ACT_OFF_W      // V3: row offset inside a 32 KiB activation bank
)(
    input  wire                      clk,
    input  wire                      reset,

    // dispatch (one instruction, already decoded)
    input  wire                      start,
    input  wire                      bank_reset,   // v2: pulse at kernel start -> bank_sel <= 0 (Bank A = read bank)
    input  wire [`OPCODE_W-1:0]      opcode,
    input  wire [`REG_ADDR_W-1:0]    rd,
    input  wire [`REG_ADDR_W-1:0]    rs1,
    input  wire [`REG_ADDR_W-1:0]    rs2,
    input  wire signed [`IMM_W-1:0]  imm,
    input  wire [4:0]                shamt,
    input  wire                      shift_dir,
    input  wire [`WARP_ID_W-1:0]     warp_id,

    output reg                       busy,
    output reg                       done,

    output reg                       flag_any_eq,
    output reg                       flag_all_eq,
    output reg                       loop_taken,
    output reg  signed [31:0]        reduce_result,

    input  wire                          load_valid,
    input  wire [1:0]                    load_target,   // 0 = input, 1 = weight, 2 = bias
    input  wire [TILE_ADDR_W-1:0]        load_addr,
    input  wire [LANES*DATA_W-1:0]       load_data,
    input  wire [LANES-1:0]              load_lane_en,
    output wire                          load_ready,

    // Runtime bias write port
    input  wire                          bias_we,
    input  wire [TILE_ADDR_W-1:0]        bias_wr_addr,
    input  wire [LANES*DATA_W-1:0]       bias_wdata,

    output wire [LANES*DATA_W-1:0]       dbg_tile_row,

    // Host readback of the output tile (use only while the core is idle).
    // dbg_tile_row returns row host_rd_addr one cycle after host_rd_en.
    input  wire                          host_rd_en,
    input  wire [TILE_ADDR_W-1:0]        host_rd_addr,

    // Latched copy of the most recent SYS_DRAIN row that had
    // SYSDRAIN_PUBLISH_FLAG set in its immediate (Gap 2/3): lets the
    // FC/logits layer's final drain export its full per-class row up to
    // core_top regardless of which output-tile-buffer address it landed
    // at for a given fixture.
    output reg  [LANES*DATA_W-1:0]       final_result_row,

    // External Shared Activation RAM Interface (V3: LOGICAL row offsets; the
    // RAM's ping-pong register selects the physical READ / WRITE bank)
    output wire [ACT_OFF_W-1:0]          act_rd_addr,
    input  wire [LANES*DATA_W-1:0]       act_rd_data,
    output wire                          act_wr_en,
    output wire [ACT_OFF_W-1:0]          act_wr_addr,
    output wire [LANES*DATA_W-1:0]       act_wr_data,
    output wire [LANES-1:0]              act_wr_mask,
    input  wire [LANES*DATA_W-1:0]       act_wr_rdata,

    // ---- V3 additions ----
    input  wire                          act_wide_mode,   // 0 = V2 9-bit offsets, 1 = 11-bit
    output wire                          bank_toggle_req, // 1-cycle: last drain of a layer retired
    output reg                           final_argmin_flag, // published result wants ArgMin
    output reg                           pool_cfg_we,     // OP_POOL_CONFIG strobe
    output reg                           pool_cfg_en,
    output reg  [`POOL_W_BITS-1:0]       pool_cfg_w,
    output reg  [ACT_OFF_W-1:0]          pool_cfg_base,
    output reg                           pool_cfg_mode,   // V3: 0 = 2x2, 1 = 3x3 (MTCNN)
    output reg                           gap_cfg_we,      // OP_GAP_CONFIG strobe
    output reg  [`GAP_CFG_W-1:0]         gap_cfg_bus      // {en, n[9:0], m0[15:0], base[10:0]}
);

localparam PE_ADDR_W = `PE_REG_ADDR_W;

wire [1:0] precision_mode;
reg        prec_set_en;
reg [1:0]  prec_mode_in;
precision_control prec_ctrl (
    .clk(clk), .reset(reset),
    .set_en(prec_set_en), .mode_in(prec_mode_in),
    .mode_out(precision_mode)
);

wire [LANES-1:0] active_mask_out;
reg              mask_we;
reg [LANES-1:0]  mask_in;
active_mask amask (
    .clk(clk), .reset(reset),
    .warp_id(warp_id),
    .mask_write_enable(mask_we),
    .mask_in(mask_in),
    .active_mask_out(active_mask_out)
);

// Core tile buffer
// V3: in_addr / out_addr carry an activation-bank OFFSET up to ACT_OFF_W bits
// (only bits [8:0] are used by the core-local tile buffer, as in V2).
reg [ACT_OFF_W-1:0]   in_addr, out_addr;
reg [TILE_ADDR_W-1:0] wgt_addr;
reg [LANES*DATA_W-1:0] in_wdata, wgt_wdata, out_wdata;
reg [LANES-1:0] in_we, wgt_we, out_we;
wire [LANES*DATA_W-1:0] local_in_rdata, wgt_rdata, local_out_rdata;
wire [LANES*DATA_W-1:0] in_rdata  = USE_SHARED_ACT ? act_rd_data  : local_in_rdata;
wire [LANES*DATA_W-1:0] out_rdata = USE_SHARED_ACT ? act_wr_rdata : local_out_rdata;

wire                    ld_wr_active;
wire [TILE_ADDR_W-1:0]  ld_in_addr,  ld_wgt_addr;
wire [LANES*DATA_W-1:0] ld_in_wdata, ld_wgt_wdata;
wire [LANES-1:0]        ld_in_we,    ld_wgt_we;

data_loader #(.ADDR_W(TILE_ADDR_W), .LANES(LANES), .DATA_W(DATA_W)) loader (
    .clk(clk), .reset(reset),
    .load_valid(load_valid),
    .load_target(load_target),
    .load_addr(load_addr),
    .load_data(load_data),
    .load_lane_en(load_lane_en),
    .load_ready(load_ready),
    .wr_active(ld_wr_active),
    .in_addr(ld_in_addr),   .in_wdata(ld_in_wdata),   .in_we(ld_in_we),
    .wgt_addr(ld_wgt_addr), .wgt_wdata(ld_wgt_wdata), .wgt_we(ld_wgt_we)
);

// ---------------------------------------------------------------------------
// v2 PING-PONG BANK CONTROL
//   bank_sel == 0 : port A (read side)  -> Bank A, port B (write side) -> Bank B
//   bank_sel == 1 : port A (read side)  -> Bank B, port B (write side) -> Bank A
// in_addr / out_addr / mem_base_addr hold a 9-bit ROW OFFSET INSIDE a bank;
// the bank bit is prepended here. Host paths (loader write, host_rd) are RAW
// 10-bit physical row addresses so the host can reach both banks directly.
// ---------------------------------------------------------------------------
reg bank_sel;
reg toggle_pending;   // set by a SYS_DRAIN with SYSDRAIN_TOGGLE_FLAG, applied in ST_DONE
                      // (one cycle AFTER the drain write has landed in the old write bank)
wire [TILE_ADDR_W-1:0]  tb_in_addr   = ld_wr_active ? ld_in_addr   : {bank_sel, in_addr[`ACT_BANK_BIT-1:0]};   // local tile buffer (V2)
wire [LANES*DATA_W-1:0] tb_in_wdata  = ld_wr_active ? ld_in_wdata  : in_wdata;
wire [LANES-1:0]        tb_in_we     = ld_wr_active ? ld_in_we     : in_we;
wire [TILE_ADDR_W-1:0]  tb_wgt_addr  = ld_wr_active ? ld_wgt_addr  : wgt_addr;
wire [LANES*DATA_W-1:0] tb_wgt_wdata = ld_wr_active ? ld_wgt_wdata : wgt_wdata;
wire [LANES-1:0]        tb_wgt_we    = ld_wr_active ? ld_wgt_we    : wgt_we;

reg [TILE_ADDR_W-1:0] bias_addr;
wire [TILE_ADDR_W-1:0] tb_out_addr = host_rd_en ? host_rd_addr : {~bank_sel, out_addr[`ACT_BANK_BIT-1:0]};
wire [LANES*ACC_W-1:0] bias_rdata;     // v2: 16 x 32-bit bias row

core_tile_buffer #(
    .ADDR_W(TILE_ADDR_W), .LANES(LANES), .DATA_W(DATA_W),
    .IN_DEPTH(IN_DEPTH), .WGT_DEPTH(WGT_DEPTH), .OUT_DEPTH(OUT_DEPTH),
    .INPUT_FILE(INPUT_FILE), .WEIGHT_FILE(WEIGHT_FILE), .BIAS_FILE(BIAS_FILE)
) tilebuf (
    .clk(clk),
    .in_addr(tb_in_addr),   .in_wdata(tb_in_wdata),   .in_we(tb_in_we),   .in_rdata(local_in_rdata),
    .wgt_addr(tb_wgt_addr), .wgt_wdata(tb_wgt_wdata), .wgt_we(tb_wgt_we), .wgt_rdata(wgt_rdata),
    .out_addr(tb_out_addr),  .out_wdata(out_wdata),    .out_we(out_we),    .out_rdata(local_out_rdata),
    .bias_addr(bias_addr),  .bias_rdata(bias_rdata),
    // Runtime bias write port (from APB wrapper via load path)
    .bias_we(bias_we),      .bias_wr_addr(bias_wr_addr), .bias_wdata(bias_wdata)
);

// Result-tile readback for host/ILA inspection after a run.
assign dbg_tile_row = out_rdata;

// ---------------------------------------------------------------------------
// Hardware 2D Spatial AGU Address Translation Engine
// Automatically maps (tile, k_chunk) to physical BRAM (row, quarter) for each layer
// ---------------------------------------------------------------------------
reg [2:0] current_layer; // 1: Conv1, 2: Conv2, 3: Conv3, 4: FC1, 5: FC2, 6: Generic Conv / GEMM
reg [7:0] conv_tile_idx;
reg [5:0] conv_k_chunk;

reg [ACT_OFF_W-1:0] hw_row_addr_reg;   // V3: widened 9 -> ACT_OFF_W bits
reg [1:0]           hw_quarter_reg;

// V3: activation offset helper. Compat mode keeps V2's 9-bit offsets
// (upper bits ignored, exactly as V2's {bank_sel, addr[8:0]} did).
wire [ACT_OFF_W-1:0] act_pad_row = act_wide_mode ? `ACT_PAD_ROW_V3 : `ACT_PAD_ROW_V2;
function [ACT_OFF_W-1:0] act_off;
    input [ACT_OFF_W-1:0] a;
    input                 wide;
    begin
        act_off = wide ? a : {{(ACT_OFF_W-9){1'b0}}, a[8:0]};
    end
endfunction

// Universal generic-conv / GEMM AGU (current_layer == 3'd6), see simt_agu.v.
// Its strobes are decoded from the FSM state below (declared before use).
wire                 agu_cfg_we, agu_ctx_reset, agu_adv_kernel, agu_adv_tile;
wire [ACT_OFF_W-1:0] agu_row_off;
wire [1:0]           agu_quarter;
wire                 agu_in_bounds, agu_k1_mode;
reg  signed [`IMM_W-1:0]  imm_lat;     // latched instruction fields (declared early for the AGU)
reg  [`REG_ADDR_W-1:0]    rd_lat;
reg [`OPCODE_W-1:0] op_lat;
reg [4:0] shamt_lat;          // FIX: latched; the instruction buffer pops on start
reg       shift_dir_lat;

// M4 (M-dimension fill): CONV_CONFIG rd[2] = 1 makes every tile 4 consecutive
// output pixels, one per PE row, instead of 1 pixel copied into all 4 rows.
wire                     agu_m4_mode;
wire [4*ACT_OFF_W-1:0]   agu_row_off_m;
wire [1:0]               agu_quarter_raw;
wire [3:0]               agu_pix_valid;
reg  [1:0]               m4_rd_idx;     // pixel (= PE row) whose row is being fetched by SYS_LOAD
reg  [1:0]               m4_wr_row;     // pixel (= PE row) being written by SYS_DRAIN
reg                      drain_m4;      // this drain writes 4 pixel rows
reg  [3:0]               drain_valid;   // pixels of this tile that exist
wire                     m4_act = agu_m4_mode && (current_layer == 3'd6);

simt_agu #(.OFF_W(ACT_OFF_W), .DIM_W(6)) agu (
    .clk(clk), .reset(reset),
    .cfg_we(agu_cfg_we),
    .cfg_stride(imm_lat[1:0]), .cfg_pad(imm_lat[3:2]),
    .cfg_in_dim(imm_lat[9:4]), .cfg_out_dim(imm_lat[15:10]),
    .cfg_quarters(imm_lat[17:16]), .cfg_mode(rd_lat[1:0]),
    .cfg_m4(rd_lat[2]),
    .ctx_reset(agu_ctx_reset), .adv_kernel(agu_adv_kernel), .adv_tile(agu_adv_tile),
    .wide(act_wide_mode), .pad_row(act_pad_row),
    .row_off(agu_row_off), .quarter(agu_quarter),
    .in_bounds(agu_in_bounds), .k1_mode(agu_k1_mode),
    .m4_mode(agu_m4_mode), .row_off_m(agu_row_off_m),
    .quarter_raw(agu_quarter_raw), .pix_valid(agu_pix_valid)
);

// Pre-calculate spatial coordinates for Conv2 (14x14 input, 7x7 output, stride 2, pad 1)
wire [6:0] c2_tile = conv_tile_idx[6:0];
wire [2:0] c2_oy   = c2_tile / 7;
wire [2:0] c2_ox   = c2_tile % 7;
wire [4:0] c2_k    = conv_k_chunk[4:0];
wire [3:0] c2_p    = c2_k >> 1; // point 0..8
wire       c2_q    = c2_k[0];   // quarter 0..1
wire [1:0] c2_ky   = c2_p / 3;
wire [1:0] c2_kx   = c2_p % 3;
wire signed [15:0] c2_iy = $signed({12'd0, c2_oy, 1'b0}) - 16'sd1 + $signed({14'd0, c2_ky});
wire signed [15:0] c2_ix = $signed({12'd0, c2_ox, 1'b0}) - 16'sd1 + $signed({14'd0, c2_kx});
wire c2_in_bounds = (c2_iy >= 16'sd0) && (c2_iy < 16'sd14) && (c2_ix >= 16'sd0) && (c2_ix < 16'sd14);

// Pre-calculate spatial coordinates for Conv3 (7x7 input, 4x4 output, stride 2, pad 1)
wire [3:0] c3_tile = conv_tile_idx[3:0];
wire [1:0] c3_oy   = c3_tile[3:2]; // tile / 4
wire [1:0] c3_ox   = c3_tile[1:0]; // tile % 4
wire [5:0] c3_k    = conv_k_chunk[5:0];
wire [3:0] c3_p    = c3_k >> 2; // point 0..8
wire [1:0] c3_q    = c3_k[1:0]; // quarter 0..3
wire [1:0] c3_ky   = c3_p / 3;
wire [1:0] c3_kx   = c3_p % 3;
wire signed [15:0] c3_iy = $signed({13'd0, c3_oy, 1'b0}) - 16'sd1 + $signed({14'd0, c3_ky});
wire signed [15:0] c3_ix = $signed({13'd0, c3_ox, 1'b0}) - 16'sd1 + $signed({14'd0, c3_kx});
wire c3_in_bounds = (c3_iy >= 16'sd0) && (c3_iy < 16'sd7) && (c3_ix >= 16'sd0) && (c3_ix < 16'sd7);

reg [8:0] legacy_row;   // 9-bit row of the fixed-geometry V1/V2 layers 1..5
always @(*) begin
    legacy_row = 9'd0;
    case (current_layer)
        3'd1: begin // Conv1: 196 rows in Bank A, quarter = chunk
            legacy_row      = {1'b0, conv_tile_idx};
            hw_row_addr_reg = {{(ACT_OFF_W-9){1'b0}}, legacy_row};
            hw_quarter_reg  = conv_k_chunk[1:0];
        end
        3'd2: begin // Conv2: reads 196 rows from Bank B with 3x3 receptive field
            if (c2_in_bounds) begin
                legacy_row      = c2_iy[8:0] * 9'd14 + c2_ix[8:0];
                hw_row_addr_reg = {{(ACT_OFF_W-9){1'b0}}, legacy_row};
                hw_quarter_reg  = {1'b0, c2_q};
            end else begin
                hw_row_addr_reg = act_pad_row; // Zero padding row
                hw_quarter_reg  = 2'd0;
            end
        end
        3'd3: begin // Conv3: reads 49 rows from Bank A with 3x3 receptive field
            if (c3_in_bounds) begin
                legacy_row      = c3_iy[8:0] * 9'd7 + c3_ix[8:0];
                hw_row_addr_reg = {{(ACT_OFF_W-9){1'b0}}, legacy_row};
                hw_quarter_reg  = c3_q;
            end else begin
                hw_row_addr_reg = act_pad_row; // Zero padding row
                hw_quarter_reg  = 2'd0;
            end
        end
        3'd4: begin // FC1: reads 16 rows from Bank B (chunk / 4), quarter = chunk % 4
            hw_row_addr_reg = {{(ACT_OFF_W-4){1'b0}}, conv_k_chunk[5:2]};
            hw_quarter_reg  = conv_k_chunk[1:0];
        end
        3'd5: begin // FC2: reads 2 rows from Bank A (chunk / 4), quarter = chunk % 4
            hw_row_addr_reg = {{(ACT_OFF_W-3){1'b0}}, conv_k_chunk[4:2]};
            hw_quarter_reg  = conv_k_chunk[1:0];
        end
        3'd6: begin // V3 universal AGU: 3x3 / depthwise / 1x1 pointwise / dense / GEMM
            if (agu_m4_mode) begin   // M4: row of the pixel being fetched (pad_row if out of bounds)
                hw_row_addr_reg = agu_row_off_m[m4_rd_idx*ACT_OFF_W +: ACT_OFF_W];
                hw_quarter_reg  = agu_quarter_raw;
            end else begin
                hw_row_addr_reg = agu_row_off;   // pad_row when out of bounds
                hw_quarter_reg  = agu_quarter;
            end
        end
        default: begin
            hw_row_addr_reg = act_off(in_addr, act_wide_mode);
            hw_quarter_reg  = 2'd0;
        end
    endcase
end

// V3: logical offsets only - the shared RAM's ping-pong register adds the bank.
assign act_rd_addr = (USE_SHARED_ACT && current_layer != 3'd0) ? hw_row_addr_reg :
                                                                 act_off(in_addr, act_wide_mode);
assign act_wr_en   = |out_we;
// V2 muxed host_rd_addr onto this bus whenever host_rd_en was high; the AXI
// wrapper never de-asserts host_rd_en after a DBG_ADDR write, which would
// have redirected every later drain to the debug address. In V3 host readback
// of the activation RAM goes through the RAW host port instead.
// M4: pixel r of the tile lands in row out_addr + r (dense raster output)
assign act_wr_addr = act_off(drain_m4 ? (out_addr + {{(ACT_OFF_W-2){1'b0}}, m4_wr_row}) : out_addr,
                             act_wide_mode);

reg [LANES*DATA_W-1:0] act_wr_data_mux;
always @(*) begin
    act_wr_data_mux = {LANES*DATA_W{1'b0}};
    act_wr_data_mux[0*4*8 + CORE_ID*8 +: 8] = out_wdata[0*8 +: 8];
    act_wr_data_mux[1*4*8 + CORE_ID*8 +: 8] = out_wdata[1*8 +: 8];
    act_wr_data_mux[2*4*8 + CORE_ID*8 +: 8] = out_wdata[2*8 +: 8];
    act_wr_data_mux[3*4*8 + CORE_ID*8 +: 8] = out_wdata[3*8 +: 8];
end
assign act_wr_data = act_wr_data_mux;
assign act_wr_mask = (16'h1111 << CORE_ID);

// ---------------------------------------------------------------------------
// PE-local register banks (one per physical PE, i.e. one per lane)
// ---------------------------------------------------------------------------
wire [31:0] reg_rd_a [0:LANES-1];
wire [31:0] reg_rd_b [0:LANES-1];
reg  [PE_ADDR_W-1:0] reg_addr_a, reg_addr_b, reg_waddr;
reg  [31:0] reg_wdata [0:LANES-1];
reg         reg_we;

genvar gl;
generate
    for (gl = 0; gl < LANES; gl = gl + 1) begin : pe_regs
        pe_local_regs regs (
            .clk(clk),
            .read_addr_a(reg_addr_a), .read_addr_b(reg_addr_b),
            .read_data_a(reg_rd_a[gl]), .read_data_b(reg_rd_b[gl]),
            .write_addr(reg_waddr), .write_data(reg_wdata[gl]),
            .write_enable(reg_we & active_mask_out[gl])
        );
    end
endgenerate


// Reduction (generic SUM/MIN/MAX across 16 lanes)
reg  [1:0] reduce_op;
wire signed [31:0] reduce_out;
wire [$clog2(LANES)-1:0] reduce_best_idx, reduce_lane;
wire reduce_start, reduce_step, reduce_last;   // decoded from the FSM state below
reduction_tree #(.LANES(LANES), .DATA_W(32)) redtree (
    .clk(clk), .reset(reset),
    .op_sel(reduce_op),
    .start(reduce_start), .step(reduce_step), .last(reduce_last),
    .lane_idx(reduce_lane),
    .lane_valid_bit(active_mask_out[reduce_lane]),
    .lane_value($signed(reg_rd_a[reduce_lane])),
    .result(reduce_out),
    .best_index(reduce_best_idx)
);

// Systolic 4x4 array
reg  [3:0] pe_op;
reg  clear_all, shift_en, mac_en;
reg  [ROWS*DATA_W-1:0] act_feed_west;
reg  [COLS*DATA_W-1:0] wgt_feed_north;
wire signed [ROWS*COLS*32-1:0] op_a_bus, op_b_bus;
wire signed [ROWS*COLS*32-1:0] alu_result_bus;
wire [ROWS*COLS-1:0] cmp_eq_bus, cmp_lt_bus, cmp_gt_bus;
wire signed [ROWS*COLS*ACC_W-1:0] acc_bus;
wire [ROWS*COLS*DATA_W-1:0] sat_out_bus;

systolic_array_4x4 #(.ROWS(ROWS), .COLS(COLS), .DATA_W(DATA_W), .ACC_W(ACC_W)) array (
    .clk(clk), .reset(reset),
    .precision_mode(precision_mode), .active_mask(active_mask_out),
    .clear_all(clear_all), .shift_en(shift_en), .mac_en(mac_en),
    .act_feed_west(act_feed_west), .wgt_feed_north(wgt_feed_north), .bias_feed(bias_rdata),
    .acc_bus(acc_bus), .sat_out_bus(sat_out_bus)
);

// Shared SIMT aux-ALU cluster: NUM_ALU_UNITS physical ALUs (4) time-shared
// across all LANES (16) lanes, ALU_ROUNDS (4) lanes at a time -- see
// simt_alu_cluster.v. This used to be one full ALU per PE (16 per core, 64
// device-wide); now it's 4 per core (16 device-wide), and an aux-ALU
// instruction takes ALU_ROUNDS issue rounds to cover all lanes instead of
// one. The systolic MAC datapath in `array` above is completely unaffected.
localparam NUM_ALU_UNITS = 2;
localparam ALU_ROUNDS    = LANES / NUM_ALU_UNITS;
reg [$clog2(ALU_ROUNDS)-1:0] alu_round;
wire signed [31:0] movi_val = {{(32-`IMM_W){imm_lat[`IMM_W-1]}}, imm_lat};
genvar go;
generate
    for (go = 0; go < LANES; go = go + 1) begin : alu_opnds
        assign op_a_bus[go*32 +: 32] = reg_rd_a[go];
        assign op_b_bus[go*32 +: 32] = reg_rd_b[go];
    end
endgenerate

// Dispatch FSM
localparam ST_IDLE      = 5'd0,
           ST_ALU_ISS   = 5'd1,
           ST_ALU_WAIT  = 5'd2,
           ST_ALU_WAIT2 = 5'd13,
           ST_ALU_WB    = 5'd3,
           ST_MEM       = 5'd4,
           ST_LOAD_PRIME= 5'd5,
           ST_SYS_STREAM= 5'd6,
           ST_SYS_DRAIN = 5'd7,
           ST_REDUCE_ISS= 5'd8,
           ST_REDUCE_WAIT=5'd9,
           ST_REDUCE_WB = 5'd10,
           ST_DONE      = 5'd12,
           ST_MEM_WAIT  = 5'd14,
           ST_SYS_FLUSH = 5'd15,
           ST_LOAD_TILE = 5'd16,
           ST_LOAD_BUBBLE = 5'd17,
           ST_LOOP        = 5'd18,
           ST_AGU_CFG     = 5'd19,
           ST_AGU_ADV     = 5'd20,
           ST_ARGMAX_ISS  = 5'd21,
           ST_ARGMAX_WB   = 5'd22,
           ST_QUANT_CFG   = 5'd23,
           ST_MEM_WB      = 5'd24,
           ST_SYS_CLEAR_WAIT = 5'd25,
           ST_SYS_DRAIN_SAT  = 5'd26,
           ST_ALU_CAPTURE    = 5'd27,
           ST_DRAIN_MUL      = 5'd28,   // v2
           ST_DRAIN_SHIFT    = 5'd29,   // v2
           ST_AGU_CFG2       = 5'd30,   // v2
           ST_CONV_CFG       = 5'd31;   // v2: programmable conv AGU configuration

reg [4:0] state;
reg [15:0] gap_m0_stage;   // V3: multiplier staged by OP_GAP_SCALE

// V3 AGU strobes (same edges V2 updated its inline conv counters on)
assign reduce_start   = (state == ST_REDUCE_ISS);
assign reduce_step    = (state == ST_REDUCE_WAIT);
assign agu_cfg_we     = (state == ST_CONV_CFG);
assign agu_ctx_reset  = (state == ST_AGU_CFG) && (rd_lat == 4'd0);
assign agu_adv_kernel = (state == ST_AGU_ADV) && (current_layer == 3'd6) && (rd_lat == 4'd0);
assign agu_adv_tile   = (state == ST_AGU_ADV) && (current_layer == 3'd6) && (rd_lat == 4'd2);

// Combinational, not registered: must be true for the whole ST_ALU_CAPTURE
// cycle at the same time `alu_round` still holds that round's value (it
// only advances on the edge leaving this state), so alu_cluster's
// posedge-triggered capture uses matching (round, settled-result) pairs.
// A registered/delayed version of this strobe would fire one cycle after
// alu_round has already advanced to the next round -- exactly the bug this
// replaced.
wire alu_capture = (state == ST_ALU_CAPTURE);

simt_alu_cluster #(.LANES(LANES), .NUM_UNITS(NUM_ALU_UNITS)) alu_cluster (
    .clk(clk), .reset(reset),
    .round(alu_round), .capture(alu_capture),
    .pe_op(pe_op), .shamt(shamt_lat), .shift_dir(shift_dir_lat),
    .active_mask(active_mask_out),
    .imm_sel(op_lat == `OP_MOVI), .imm_val(movi_val),
    .op_a_bus(op_a_bus), .op_b_bus(op_b_bus),
    .alu_result_bus(alu_result_bus),
    .cmp_eq_bus(cmp_eq_bus), .cmp_lt_bus(cmp_lt_bus), .cmp_gt_bus(cmp_gt_bus)
);
reg [7:0] stream_cnt, stream_max, stream_k;
reg [ACT_OFF_W-1:0]   sys_act_base, mem_base_addr;   // V3: activation offsets
reg [TILE_ADDR_W-1:0] sys_wgt_base;

reg signed [31:0] agu_base [0:2];
reg signed [31:0] agu_stride [0:2];
reg [31:0] agu_count [0:2];
// v2 2-D / stride-2 support: after agu_rowlen ADV steps the pointer takes
// agu_rowadv instead of agu_stride (row wrap). agu_rowlen == 0 => plain 1-D.
reg [13:0]        agu_rowlen [0:2];
reg [13:0]        agu_colcnt [0:2];
reg signed [31:0] agu_rowadv [0:2];
reg               sys_gather;           // SYS_LOAD gather mode (see SYSLOAD_GATHER_FLAG)
// argmax_score/argmax_index/argmax_best removed: ARGMAX now reuses reduction_tree
// Requantization parameters (set by QUANT_CONFIG)
reg        [15:0] quant_mult;    // v2: M0, UNSIGNED 16-bit multiplier
reg [4:0]         quant_shift;   // v2: shift_n, 5-bit right shift ({imm[17], rd[3:0]})
reg               quant_relu;    // apply ReLU (clamp negative to 0) before saturate

// ---------------------------------------------------------------------------
// v2 DRAIN / RE-QUANTIZATION UNIT  (replaces the v1 16-multiplier two-stage drain)
//   Only DRAIN_MULTS = 4 multipliers exist (one per PE column). The 16 PE
//   accumulators are drained in 4 passes (pass p = PE row p, lanes 4p..4p+3),
//   each pass a 3-stage pipeline:
//     MUL   : product[c]  = acc[lane] (s32) * {1'b0, M0} (u16)            -> s49
//     SHIFT : shifted[c]  = (product + (1<<(n-1))) >>> n   (round-half-up; n=0: none)
//     SAT   : v = shifted [+ sign-extended identity byte if RESIDUAL]
//             v = ReLU(v) if quant_relu;  byte = clamp(v, -128, 127)
//   After pass 3 the assembled 128-bit row is written to the write bank.
//   Cost: ~12 cycles per drained row instead of 2 in v1 (area/latency trade).
// ---------------------------------------------------------------------------
localparam DRAIN_MULTS = 4;
(* use_dsp = "yes" *) reg signed [48:0] drain_product [0:DRAIN_MULTS-1];
reg signed [10:0] drain_shifted [0:DRAIN_MULTS-1];   // clamped: +/-512 is enough for INT8 + residual
reg [1:0]         drain_pass;
reg               drain_publish_lat;   // latched flags for the whole drain
reg               drain_toggle_lat;
reg               drain_residual_lat;
reg               drain_argmin_lat;    // V3: SYSDRAIN_ARGMIN_FLAG
reg [LANES*DATA_W-1:0] drain_row_acc;  // row assembled across the 4 passes
reg [LANES*DATA_W-1:0] drain_row_tmp;  // blocking temp (merge of this pass)
reg signed [48:0] dr_tmp;              // blocking temp
reg signed [10:0] dr_s;                // blocking temp (after the early clamp)
integer           dr_lane;

reg agu_fault;  // set if AGU address goes out of range

integer li;

reg [DATA_W-1:0] act_buf_flat [0:(`ARRAY_ROWS*`ARRAY_ROWS)-1]; // [k][r] = A[r][k]
reg [DATA_W-1:0] wgt_buf_flat [0:(`ARRAY_ROWS*`ARRAY_COLS)-1]; // [k][c] = B[k][c]
reg [2:0] load_cnt;

// latched instruction fields for the duration of execution
reg [`REG_ADDR_W-1:0] rs1_lat, rs2_lat;   // rd_lat / imm_lat declared with the AGU above

always @(posedge clk or posedge reset) begin
    if (reset) begin
        state <= ST_IDLE;
        busy <= 1'b0; done <= 1'b0;
        clear_all <= 1'b0; shift_en <= 1'b0; mac_en <= 1'b0;
        act_feed_west <= 0; wgt_feed_north <= 0;
        reg_we <= 1'b0; reg_addr_a <= 0; reg_addr_b <= 0; reg_waddr <= 0;
        in_we <= 0; wgt_we <= 0; out_we <= 0;
        in_addr <= 0; wgt_addr <= 0; out_addr <= 0;
        m4_rd_idx <= 2'd0; m4_wr_row <= 2'd0; drain_m4 <= 1'b0; drain_valid <= 4'd0;
        prec_set_en <= 1'b0; mask_we <= 1'b0;
        flag_any_eq <= 1'b0; flag_all_eq <= 1'b0; loop_taken <= 1'b0;
        reduce_result <= 32'sd0;
        final_result_row <= 0;
        agu_base[0] <= 0; agu_base[1] <= 0; agu_base[2] <= 0;
        agu_stride[0] <= 0; agu_stride[1] <= 0; agu_stride[2] <= 0;
        agu_count[0] <= 0; agu_count[1] <= 0; agu_count[2] <= 0;
        agu_fault <= 1'b0;
        agu_rowlen[0] <= 0; agu_rowlen[1] <= 0; agu_rowlen[2] <= 0;
        agu_colcnt[0] <= 0; agu_colcnt[1] <= 0; agu_colcnt[2] <= 0;
        agu_rowadv[0] <= 0; agu_rowadv[1] <= 0; agu_rowadv[2] <= 0;
        sys_gather <= 1'b0;
        current_layer <= 3'd0;
        conv_tile_idx <= 8'd0;
        conv_k_chunk  <= 6'd0;
        final_argmin_flag <= 1'b0; drain_argmin_lat <= 1'b0;
        pool_cfg_we <= 1'b0; pool_cfg_en <= 1'b0; pool_cfg_mode <= 1'b0;
        gap_cfg_we <= 1'b0; gap_cfg_bus <= {`GAP_CFG_W{1'b0}}; gap_m0_stage <= 16'd0;
        pool_cfg_w <= {`POOL_W_BITS{1'b0}}; pool_cfg_base <= {ACT_OFF_W{1'b0}};
        op_lat <= `OP_NOP; rd_lat <= 0; rs1_lat <= 0; rs2_lat <= 0; imm_lat <= 0;
        shamt_lat <= 5'd0; shift_dir_lat <= 1'b0;
        bank_sel <= 1'b0; toggle_pending <= 1'b0;
        drain_pass <= 2'd0; drain_publish_lat <= 1'b0; drain_toggle_lat <= 1'b0;
        drain_residual_lat <= 1'b0; drain_row_acc <= 0;
        quant_mult <= 16'd1; quant_shift <= 5'd0; quant_relu <= 1'b0;
        stream_cnt <= 0; stream_max <= 0; stream_k <= 0; load_cnt <= 0;
        sys_act_base <= 0; sys_wgt_base <= 0; mem_base_addr <= 0;
        alu_round <= 0;
        for (li = 0; li < LANES; li = li + 1) reg_wdata[li] <= 32'sd0;
    end else begin
        // default pulses
        done <= 1'b0;
        clear_all <= 1'b0;
        shift_en <= 1'b0;
        mac_en <= 1'b0;
        reg_we <= 1'b0;
        in_we <= 0; wgt_we <= 0; out_we <= 0;
        prec_set_en <= 1'b0;
        mask_we <= 1'b0;
        pool_cfg_we <= 1'b0;
        gap_cfg_we <= 1'b0;
        if (bank_reset) begin bank_sel <= 1'b0; toggle_pending <= 1'b0; end

        case (state)
        // -------------------------------------------------------------
        ST_IDLE: begin
            busy <= 1'b0;
            if (start) begin
                busy   <= 1'b1;
                loop_taken <= 1'b0;
                agu_fault <= 1'b0;
                op_lat <= opcode; rd_lat <= rd; rs1_lat <= rs1; rs2_lat <= rs2; imm_lat <= imm;
                shamt_lat <= shamt; shift_dir_lat <= shift_dir;

                case (opcode)
                    `OP_SET_PRECISION: begin
                        prec_set_en  <= 1'b1;
                        prec_mode_in <= imm[1:0];
                        state <= ST_DONE;
                    end
                    `OP_MASK_SET: begin
                        mask_we <= 1'b1;
                        mask_in <= imm[LANES-1:0];
                        state <= ST_DONE;
                    end
                    `OP_SYS_CLEAR: begin
                        bias_addr <= imm[TILE_ADDR_W-1:0];
                        state <= ST_SYS_CLEAR_WAIT;
                    end
                    `OP_SYS_LOAD: begin
                        // imm[SYSLOAD_BASE_MSB:SYSLOAD_BASE_LSB] = tile base row
                        // imm[SYSLOAD_K_MSB   :SYSLOAD_K_LSB   ] = K (0 => 4)
                        // These two fields used to overlap on imm[11:8], which
                        // silently corrupted K for any non-trivial base
                        // address. They are now disjoint.
                        sys_act_base <= imm[`SYSLOAD_AGU_FLAG] ? agu_base[0][ACT_OFF_W-1:0] : {{(ACT_OFF_W-10){1'b0}}, imm[`SYSLOAD_BASE_MSB:`SYSLOAD_BASE_LSB]};
                        sys_wgt_base <= imm[`SYSLOAD_AGU_FLAG] ? agu_base[1][TILE_ADDR_W-1:0] : imm[`SYSLOAD_BASE_MSB:`SYSLOAD_BASE_LSB];
                        stream_k     <= (imm[`SYSLOAD_K_MSB:`SYSLOAD_K_LSB] == 0) ? 8'd4 :
                                        {4'd0, imm[`SYSLOAD_K_MSB:`SYSLOAD_K_LSB]};
                        load_cnt     <= 0;
                        m4_rd_idx    <= 2'd0;          // M4: fetch pixel 0 first (during ST_LOAD_PRIME)
                        sys_gather   <= imm[`SYSLOAD_GATHER_FLAG];
                        in_addr      <= imm[`SYSLOAD_AGU_FLAG] ? agu_base[0][ACT_OFF_W-1:0] : {{(ACT_OFF_W-10){1'b0}}, imm[`SYSLOAD_BASE_MSB:`SYSLOAD_BASE_LSB]};
                        wgt_addr     <= imm[`SYSLOAD_AGU_FLAG] ? agu_base[1][TILE_ADDR_W-1:0] : imm[`SYSLOAD_BASE_MSB:`SYSLOAD_BASE_LSB];
                        state <= ST_LOAD_PRIME;
                    end
                    `OP_SYS_START: begin
                        // stream_k was captured during SYS_LOAD
                        stream_cnt <= 0;
                        stream_max <= stream_k + ROWS + COLS - 2;
                        state <= ST_SYS_STREAM;
                    end
                    `OP_SYS_DRAIN: begin
                        out_addr <= imm[`SYSDRAIN_AGU_FLAG] ? agu_base[2][ACT_OFF_W-1:0] : imm[ACT_OFF_W-1:0];
                        // M4: an AGU-addressed drain writes the 4 pixel rows out_addr+0..3
                        // (fixed-address drains such as the layer toggle stay single-row)
                        drain_m4    <= USE_SHARED_ACT && m4_act && imm[`SYSDRAIN_AGU_FLAG];
                        drain_valid <= agu_pix_valid;
                        m4_wr_row   <= 2'd0;
                        state <= ST_SYS_DRAIN;
                    end
                    `OP_REDUCE_SUM, `OP_REDUCE_MIN, `OP_REDUCE_MAX: begin
                        reduce_op <= (opcode == `OP_REDUCE_SUM) ? 2'b00 :
                                     (opcode == `OP_REDUCE_MIN) ? 2'b01 : 2'b10;
                        reg_addr_a <= rs1[PE_ADDR_W-1:0];
                        state <= ST_REDUCE_ISS;
                    end
                    `OP_ARGMAX: begin
                        reduce_op <= 2'b10; // MAX
                        reg_addr_a <= rs1[PE_ADDR_W-1:0];
                        state <= ST_REDUCE_ISS;
                    end
                    `OP_ARGMIN: begin       // V3: k-NN / k-Means / PSO
                        reduce_op <= 2'b01; // MIN
                        reg_addr_a <= rs1[PE_ADDR_W-1:0];
                        state <= ST_REDUCE_ISS;
                    end
                    `OP_POOL_CONFIG: begin  // V3: streaming MaxPool on the drain path
                        pool_cfg_we   <= 1'b1;
                        // FIX: W is imm[5:0]; imm[6] is the enable bit (assembler:
                        // (w & 63) | en << 6). Reading imm[POOL_W_BITS-1:0] = imm[6:0]
                        // folded EN into W (24 -> 88, 8 -> 72, both clamped to 64).
                        pool_cfg_w    <= {{(`POOL_W_BITS-6){1'b0}}, imm[5:0]};
                        pool_cfg_en   <= imm[6];
                        pool_cfg_base <= imm[7 +: ACT_OFF_W];
                        pool_cfg_mode <= rd_lat[0];
                        state <= ST_DONE;
                    end
                    `OP_GAP_SCALE: begin    // V3: stage M0 for the next GAP_CONFIG
                        gap_m0_stage <= imm[15:0];
                        state <= ST_DONE;
                    end
                    `OP_GAP_CONFIG: begin   // V3: streaming Global Average Pool
                        gap_cfg_we  <= 1'b1;
                        gap_cfg_bus <= {imm[11], rd[3:0], imm[17:12], gap_m0_stage, imm[10:0]};
                        state <= ST_DONE;
                    end
                    `OP_AGU_CONFIG: begin
                        reg_addr_a <= rs1[PE_ADDR_W-1:0];
                        reg_addr_b <= rs2[PE_ADDR_W-1:0];
                        state <= ST_AGU_CFG;
                    end
                    `OP_AGU_ADV: begin
                        state <= ST_AGU_ADV;
                    end
                    `OP_AGU_CFG2: begin
                        reg_addr_a <= rs1[PE_ADDR_W-1:0];
                        state <= ST_AGU_CFG2;
                    end
                    `OP_CONV_CONFIG: begin
                        state <= ST_CONV_CFG;
                    end
                    `OP_LOOP: begin
                        reg_addr_a <= rs1[PE_ADDR_W-1:0];
                        state <= ST_LOOP;
                    end

                    `OP_LOAD, `OP_LOAD_OUT, `OP_STORE: begin
                        mem_base_addr <= imm[ACT_OFF_W-1:0];
                        // LOAD's destination and STORE's source both travel in
                        // the `rd` field (accelerator_pkg.vh documents STORE
                        // as "MEM[rs1+imm] <= rd"). Addressing here is
                        // imm-only -- rs1's value was never actually used to
                        // form the address -- so the only register STORE
                        // needs to read is the one named by `rd`. This was
                        // wrongly pointed at `rs1` before, which nothing
                        // caught because no prior testbench exercised STORE:
                        // every STORE silently wrote whatever `rs1` (usually
                        // an unrelated or zero register) happened to hold,
                        // instead of the intended source value.
                        reg_addr_a <= rd[PE_ADDR_W-1:0];
                        state <= ST_MEM;
                    end
                    `OP_QUANT_CONFIG: begin
                        state <= ST_QUANT_CFG;
                    end
                    `OP_NOP, `OP_HALT: state <= ST_DONE;
                    default: begin
                        // R-type aux ALU ops (ADD/SUB/MUL/CMP/MIN/MAX/AND/OR/
                        // XOR/SHIFT/MOV/ZERO/NEG/ABS/MOVI) go through the PE
                        // aux datapath (broadcast op, per-lane operands)
                        reg_addr_a <= rs1[PE_ADDR_W-1:0];
                        reg_addr_b <= rs2[PE_ADDR_W-1:0];
                        state <= ST_ALU_ISS;
                    end
                endcase
            end
        end

        // -------------------------------------------------------------
        ST_ALU_ISS: begin
            // Operands are read combinationally from pe_local_regs: reg_addr_a/b
            // only change in ST_IDLE, so they are stable for all ALU rounds.
            pe_op <= decode_pe_op(op_lat);
            state <= ST_ALU_WAIT;
        end
        ST_ALU_WAIT: begin
            // 2-cycle simt_alu pipeline latency (stage1 register)
            state <= ST_ALU_WAIT2;
        end
        ST_ALU_WAIT2: begin
            // stage2 register becomes valid on the NEXT edge (simt_alu's
            // alu_result is itself a register, one more edge past
            // alu_comb settling), so capture happens the cycle after this
            // one -- do not latch yet, and do NOT advance alu_round yet
            // either, or alu_cluster would capture into the wrong lane
            // group's slot.
            state <= ST_ALU_CAPTURE;
        end
        ST_ALU_CAPTURE: begin
            // `alu_capture` (combinational, = state==ST_ALU_CAPTURE) is
            // already strobing the cluster right now, latching
            // alu_result_bus for this round's NUM_ALU_UNITS lanes while
            // alu_round still holds this round's value. If more lane
            // groups remain, advance the round and re-issue instead of
            // writing back yet -- this extra looping is the only
            // functional-timing cost of sharing 4 ALUs across 16 lanes
            // instead of having 16.
            if (alu_round == ALU_ROUNDS - 1) begin
                alu_round <= 0;
                state     <= ST_ALU_WB;
            end else begin
                alu_round <= alu_round + 1'b1;
                state     <= ST_ALU_ISS;
            end
        end
        ST_ALU_WB: begin
            reg_we    <= 1'b1;
            reg_waddr <= rd_lat[PE_ADDR_W-1:0];
            for (li = 0; li < LANES; li = li + 1)
                reg_wdata[li] <= alu_result_bus[li*32 +: 32];
            flag_any_eq <= |cmp_eq_bus;
            flag_all_eq <= &(cmp_eq_bus | ~active_mask_out);
            state <= ST_DONE;
        end

        // -------------------------------------------------------------
        // LOOP is a real decrement-and-test. Zero is an exit without
        // underflow; one executes the body once and then exits.
        ST_LOOP: begin
            if (reg_rd_a[0] != 0) begin
                for (li = 0; li < LANES; li = li + 1)
                    reg_wdata[li] <= (reg_rd_a[li] != 0) ? (reg_rd_a[li] - 1'b1) : 0;
                reg_we <= 1'b1;
                reg_waddr <= rs1_lat[PE_ADDR_W-1:0];
                loop_taken <= (reg_rd_a[0] > 1);
            end else begin
                loop_taken <= 1'b0;
            end
            state <= ST_DONE;
        end

        // AGU configuration reads base and signed stride from lane 0 of the
        // scalar register bank. Context 0=activation, 1=weight, 2=output.
        ST_AGU_CFG: begin
            if (rd_lat <= 2) begin
                agu_base[rd_lat] <= $signed(reg_rd_a[0]);
                agu_stride[rd_lat] <= $signed(reg_rd_b[0]);
                agu_count[rd_lat] <= imm_lat[13:0];
                agu_rowlen[rd_lat] <= 14'd0;   // v2: AGU_CONFIG returns the context to 1-D mode
                agu_colcnt[rd_lat] <= 14'd0;
                agu_rowadv[rd_lat] <= 32'sd0;
                if (rd_lat == 0) begin
                    conv_tile_idx <= 8'd0;
                    conv_k_chunk  <= 6'd0;
                    // generic-conv counters are cleared inside simt_agu (agu_ctx_reset)
                    case (imm_lat[13:0])
                        14'd196: current_layer <= 3'd1;
                        14'd49:  current_layer <= 3'd2;
                        14'd16:  current_layer <= 3'd3;
                        14'd64:  current_layer <= 3'd4;
                        14'd8:   current_layer <= 3'd5;
                        default: current_layer <= (current_layer == 3'd6) ? 3'd6 : 3'd0;
                    endcase
                end
            end
            state <= ST_DONE;
        end
        // v2: enable 2-D row wrap for a context (stride-2 feature-map walks etc.)
        ST_AGU_CFG2: begin
            if (rd_lat <= 2) begin
                agu_rowadv[rd_lat] <= $signed(reg_rd_a[0]);
                agu_rowlen[rd_lat] <= imm_lat[13:0];
                agu_colcnt[rd_lat] <= 14'd0;
            end
            state <= ST_DONE;
        end
        // v2.1: programmable generic conv layer configuration
        ST_CONV_CFG: begin
            // geometry + kernel mode are loaded into simt_agu by agu_cfg_we
            conv_tile_idx     <= 8'd0;
            conv_k_chunk      <= 6'd0;
            current_layer     <= 3'd6; // Generic Programmable Conv Layer
            state <= ST_DONE;
        end
        ST_AGU_ADV: begin
            // generic-conv (layer 6) kernel / tile walk runs inside simt_agu
            if (rd_lat <= 2) begin
                if (rd_lat == 0) conv_k_chunk <= conv_k_chunk + 6'd1;
                if (rd_lat == 2) begin
                    conv_tile_idx <= conv_tile_idx + 8'd1;
                    conv_k_chunk  <= 6'd0;
                end
                // Pre-compute next address once (saves 3 redundant 32-bit adders)
                begin : agu_adv_blk
                    reg signed [31:0] next_agu;
                    // v2: the row_len-th advance of a row takes row_adv (wrap) instead of stride
                    if (agu_rowlen[rd_lat] != 0 && agu_colcnt[rd_lat] == agu_rowlen[rd_lat] - 1'b1) begin
                        next_agu = agu_base[rd_lat] + agu_rowadv[rd_lat];
                        agu_colcnt[rd_lat] <= 14'd0;
                    end else begin
                        next_agu = agu_base[rd_lat] + agu_stride[rd_lat];
                        if (agu_rowlen[rd_lat] != 0) agu_colcnt[rd_lat] <= agu_colcnt[rd_lat] + 1'b1;
                    end
                    agu_base[rd_lat] <= next_agu;
                    if (agu_count[rd_lat] != 0) agu_count[rd_lat] <= agu_count[rd_lat] - 1'b1;
                    // Bounds check: flag if new address would be negative or exceed the
                    // bank (ctx 0 / 2: offset inside one 512-row bank) or weight depth
                    if (next_agu < 0 ||
                        (rd_lat == 0 && next_agu >= (act_wide_mode ? `ACT_BANK_ROWS_V3 : IN_DEPTH)) ||
                        (rd_lat == 1 && next_agu >= WGT_DEPTH) ||
                        (rd_lat == 2 && next_agu >= (act_wide_mode ? `ACT_BANK_ROWS_V3 : OUT_DEPTH)))
                        agu_fault <= 1'b1;
                end
            end
            state <= ST_DONE;
        end

        // ST_ARGMAX_ISS / ST_ARGMAX_WB are no longer reachable: ARGMAX now
        // routes through the reduction tree (ST_REDUCE_ISS -> ST_REDUCE_WB)
        // to reuse best_index, eliminating a 16-lane linear comparator chain.
        ST_ARGMAX_ISS: state <= ST_DONE;
        ST_ARGMAX_WB:  state <= ST_DONE;
        ST_QUANT_CFG: begin
            quant_mult  <= imm_lat[15:0];                  // M0 (unsigned)
            quant_shift <= {imm_lat[17], rd_lat[3:0]};     // 5-bit shift_n (v1: 4-bit, imm[17] was unused)
            quant_relu  <= imm_lat[16];
            state <= ST_DONE;
        end

        // -------------------------------------------------------------
        ST_MEM: begin
            if (op_lat == `OP_LOAD) begin
                in_addr <= mem_base_addr;
                state   <= ST_MEM_WAIT; // 1-cycle BRAM read latency
            end else if (op_lat == `OP_LOAD_OUT) begin
                out_addr <= mem_base_addr;
                state   <= ST_MEM_WAIT;
            end else begin // STORE
                in_addr  <= mem_base_addr;
                in_wdata <= 0;
                for (li = 0; li < LANES; li = li + 1)
                    in_wdata[li*DATA_W +: DATA_W] <= reg_rd_a[li][DATA_W-1:0];
                in_we <= active_mask_out;
                state <= ST_DONE;
            end
        end
        ST_MEM_WAIT: begin
            state <= ST_MEM_WB; // in_rdata/out_rdata now valid; writeback happens in ST_MEM_WB
        end
        ST_MEM_WB: begin
            // LOAD/LOAD_OUT writeback, one state before ST_DONE, matching
            // the pattern every other opcode uses (ST_ALU_WB, ST_ARGMAX_WB,
            // ST_REDUCE_WB, ST_RNG_WB) so reg_we/reg_waddr/reg_wdata are
            // visible in pe_local_regs on the same edge that ST_DONE
            // asserts done, instead of one cycle later.
            reg_we    <= 1'b1;
            reg_waddr <= rd_lat[PE_ADDR_W-1:0];
            for (li = 0; li < LANES; li = li + 1)
                reg_wdata[li] <= (op_lat == `OP_LOAD_OUT) ?
                    {{24{out_rdata[li*DATA_W + DATA_W-1]}}, out_rdata[li*DATA_W +: DATA_W]} :
                    {{24{in_rdata[li*DATA_W + DATA_W-1]}}, in_rdata[li*DATA_W +: DATA_W]};
            state <= ST_DONE;
        end

        // -------------------------------------------------------------
        ST_LOAD_PRIME: begin
            // one bubble cycle so in_rdata/wgt_rdata reflect the primed
            // address before the first capture (core_tile_buffer read has
            // 1-cycle latency from an address that is itself 1-cycle-late
            // to become visible -> 2 cycles total from "set address" to
            // "data ready")
            state <= ST_LOAD_TILE;
        end

        // -------------------------------------------------------------
        ST_LOAD_TILE: begin
            if (USE_SHARED_ACT && m4_act) begin
                // M4: this read returned pixel load_cnt's row -> all K lanes of PE row load_cnt
                for (li = 0; li < ROWS; li = li + 1)
                    act_buf_flat[li*ROWS + load_cnt] <= in_rdata[(hw_quarter_reg*4 + li)*DATA_W +: DATA_W];
            end else begin
                for (li = 0; li < ROWS; li = li + 1)
                    act_buf_flat[load_cnt*ROWS+li] <= (USE_SHARED_ACT && current_layer != 3'd0) ?
                        in_rdata[(hw_quarter_reg*4 + load_cnt[1:0])*DATA_W +: DATA_W] :
                        (sys_gather ? in_rdata[(li*4 + load_cnt[1:0])*DATA_W +: DATA_W] :
                                      in_rdata[li*DATA_W +: DATA_W]);
            end
            for (li = 0; li < COLS; li = li + 1)
                wgt_buf_flat[load_cnt*COLS+li] <= wgt_rdata[li*DATA_W +: DATA_W];
            // M4 always fetches 4 pixel rows (one per PE row); K <= 4 by construction
            if (load_cnt == ((USE_SHARED_ACT && m4_act) ? 3'd3 : stream_k - 1)) begin
                state <= ST_DONE;
            end else begin
                m4_rd_idx <= load_cnt[1:0] + 2'd1;   // next pixel row (visible during the bubble)
                in_addr  <= (USE_SHARED_ACT && current_layer != 3'd0) ? in_addr :
                            (sys_gather ? sys_act_base : (sys_act_base + load_cnt + 1));
                wgt_addr <= sys_wgt_base + load_cnt + 1;
                load_cnt <= load_cnt + 1;
                state    <= ST_LOAD_BUBBLE;
            end
        end

        // -------------------------------------------------------------
        ST_LOAD_BUBBLE: begin
            // address set last cycle is now visible to the BRAM; its
            // registered read will land in in_rdata at the NEXT edge
            state <= ST_LOAD_TILE;
        end

        // -------------------------------------------------------------
        ST_SYS_STREAM: begin
            // Combinational skewed tap directly into buffered tile data:
            // row r / col c needs its k = (stream_cnt - r) / (stream_cnt - c)
            // element, valid only while that index is within [0, K).
            act_feed_west  <= 0;
            wgt_feed_north <= 0;
            for (li = 0; li < ROWS; li = li + 1)
                if ((stream_cnt >= li) && (stream_cnt - li < stream_k))
                    act_feed_west[li*DATA_W +: DATA_W] <= act_buf_flat[(stream_cnt-li)*ROWS+li];
            for (li = 0; li < COLS; li = li + 1)
                if ((stream_cnt >= li) && (stream_cnt - li < stream_k))
                    wgt_feed_north[li*DATA_W +: DATA_W] <= wgt_buf_flat[(stream_cnt-li)*COLS+li];

            mac_en   <= 1'b1;
            shift_en <= 1'b1;
            if (stream_cnt == stream_max) state <= ST_SYS_FLUSH;
            else                          stream_cnt <= stream_cnt + 1;
        end

        // Let the last fed values finish propagating/accumulating through
        // the array's internal hops before dropping mac_en/shift_en.
        ST_SYS_FLUSH: begin
            act_feed_west  <= 0;
            wgt_feed_north <= 0;
            mac_en   <= 1'b1;
            shift_en <= 1'b1;
            if (stream_cnt == stream_max + ROWS + COLS) state <= ST_DONE;
            else stream_cnt <= stream_cnt + 1;
        end

        // -------------------------------------------------------------
        // v2 DRAIN: setup, then 4 passes of MUL -> SHIFT -> SAT (see header comment)
        ST_SYS_DRAIN: begin
            drain_pass         <= 2'd0;
            drain_publish_lat  <= imm_lat[`SYSDRAIN_PUBLISH_FLAG];
            drain_toggle_lat   <= imm_lat[`SYSDRAIN_TOGGLE_FLAG];
            drain_residual_lat <= imm_lat[`SYSDRAIN_RESIDUAL_FLAG];
            drain_argmin_lat   <= imm_lat[`SYSDRAIN_ARGMIN_FLAG];
            drain_row_acc      <= {LANES*DATA_W{1'b0}};
            state <= ST_DRAIN_MUL;
        end

        // Stage MUL: 4 multipliers, one per PE column of the current PE row
        ST_DRAIN_MUL: begin
            for (li = 0; li < DRAIN_MULTS; li = li + 1)
                drain_product[li] <= $signed(acc_bus[(drain_pass*4 + li)*ACC_W +: ACC_W])
                                     * $signed({1'b0, quant_mult});
            state <= ST_DRAIN_SHIFT;
        end

        // Stage SHIFT: round-half-up arithmetic right shift by shift_n
        ST_DRAIN_SHIFT: begin
            for (li = 0; li < DRAIN_MULTS; li = li + 1) begin
                dr_tmp = drain_product[li];
                if (quant_shift != 5'd0) begin
                    // round-half-up: (x + 2^(n-1)) >>> n == ((x >>> (n-1)) + 1) >>> 1
                    dr_tmp = dr_tmp >>> (quant_shift - 5'd1);
                    dr_tmp = (dr_tmp + 49'sd1) >>> 1;
                end
                // |identity byte| <= 128, so anything beyond +/-512 saturates either way
                drain_shifted[li] <= (dr_tmp > 49'sd511) ? 11'sd511 :
                                     (dr_tmp < -49'sd512) ? -11'sd512 : dr_tmp[10:0];
            end
            state <= ST_SYS_DRAIN_SAT;
        end

        // Stage SAT: residual add (4-lane INT8 adder), ReLU, clamp, assemble/write row
        ST_SYS_DRAIN_SAT: begin
            drain_row_tmp = drain_row_acc;
            for (li = 0; li < DRAIN_MULTS; li = li + 1) begin
                dr_lane = drain_pass*4 + li;
                dr_s    = drain_shifted[li];
                // identity byte comes from the row already sitting in the WRITE bank at
                // the destination address (port B read, stable since the instruction began)
                if (drain_residual_lat)
                    dr_s = dr_s + $signed(out_rdata[dr_lane*DATA_W +: DATA_W]);
                if (quant_relu && dr_s < 0) dr_s = 11'sd0;
                if (dr_s > 11'sd127)        drain_row_tmp[dr_lane*DATA_W +: DATA_W] = 8'sd127;
                else if (dr_s < -11'sd128)  drain_row_tmp[dr_lane*DATA_W +: DATA_W] = -8'sd128;
                else                        drain_row_tmp[dr_lane*DATA_W +: DATA_W] = dr_s[DATA_W-1:0];
            end
            drain_row_acc <= drain_row_tmp;
            if (drain_m4) begin
                // M4: pass r holds pixel r's 4 output channels -> write them now as
                // that pixel's row (the per-core lane mux takes out_wdata lanes 0..3)
                out_wdata <= drain_row_tmp >> (drain_pass * 4 * DATA_W);
                out_we    <= drain_valid[drain_pass] ? {LANES{1'b1}} : {LANES{1'b0}};
                m4_wr_row <= drain_pass;
            end
            if (drain_pass == 2'd3) begin
                if (!drain_m4) begin
                    out_wdata <= drain_row_tmp;
                    out_we    <= {LANES{1'b1}};
                end
                if (drain_publish_lat) begin
                    final_result_row  <= drain_row_tmp;
                    final_argmin_flag <= drain_argmin_lat;   // V3
                end
                toggle_pending <= drain_toggle_lat;
                state <= ST_DONE;
            end else begin
                drain_pass <= drain_pass + 2'd1;
                state <= ST_DRAIN_MUL;
            end
        end

        // -------------------------------------------------------------
        ST_REDUCE_ISS: begin
            // reg_addr_a took effect this cycle; reg_rd_a is valid and held
            state <= ST_REDUCE_WAIT;
        end
        ST_REDUCE_WAIT: begin
            // reduction_tree folds one lane per cycle (LANES cycles)
            if (reduce_last) state <= ST_REDUCE_WB;
        end
        ST_REDUCE_WB: begin
            if (op_lat == `OP_ARGMAX || op_lat == `OP_ARGMIN) begin
                // ARGMAX / ARGMIN: return the index of the max / min lane
                reduce_result <= {{(32-$clog2(LANES)){1'b0}}, reduce_best_idx};
                reg_we    <= 1'b1;
                reg_waddr <= rd_lat[PE_ADDR_W-1:0];
                for (li = 0; li < LANES; li = li + 1)
                    reg_wdata[li] <= {{(32-$clog2(LANES)){1'b0}}, reduce_best_idx};
            end else begin
                // SUM/MIN/MAX: return the reduced value
                reduce_result <= reduce_out;
                reg_we    <= 1'b1;
                reg_waddr <= rd_lat[PE_ADDR_W-1:0];
                for (li = 0; li < LANES; li = li + 1)
                    reg_wdata[li] <= reduce_out;
            end
            state <= ST_DONE;
        end

        // -------------------------------------------------------------
        ST_SYS_CLEAR_WAIT: begin
            clear_all <= 1'b1;
            state <= ST_DONE;
        end

        // -------------------------------------------------------------
        ST_DONE: begin
            // All writebacks (ALU, LOAD/LOAD_OUT, REDUCE, RNG, ARGMAX,
            // QUANT_CFG) now happen exactly one state before ST_DONE, so
            // ST_DONE itself just retires the instruction.
            done  <= 1'b1;
            // v2: apply the ping-pong toggle only now -- the drain write was issued
            // at the end of the previous state and lands on THIS cycle's closing
            // edge using the OLD bank_sel, so flipping here cannot misdirect it.
            if (toggle_pending) begin
                bank_sel       <= ~bank_sel;
                toggle_pending <= 1'b0;
            end
            state <= ST_IDLE;
        end

        default: state <= ST_IDLE;
        endcase
    end
end

// V3: core 0's request drives the shared RAM's bank_toggle_reg. Raised in the
// same ST_DONE cycle in which V2 flipped its own bank_sel.
assign bank_toggle_req = (state == ST_DONE) && toggle_pending;

// PE aux-op decode helper: maps ISA opcode -> PE internal op field
function automatic [3:0] decode_pe_op;
    input [`OPCODE_W-1:0] op;
    begin
        case (op)
            `OP_ADD:  decode_pe_op = `PEOP_ADD;
            `OP_SUB:  decode_pe_op = `PEOP_SUB;
            `OP_MUL:  decode_pe_op = `PEOP_MUL;
            `OP_CMP:  decode_pe_op = `PEOP_CMP;
            `OP_MIN:  decode_pe_op = `PEOP_MIN;
            `OP_MAX:  decode_pe_op = `PEOP_MAX;
            `OP_AND:  decode_pe_op = `PEOP_AND;
            `OP_OR:   decode_pe_op = `PEOP_OR;
            `OP_XOR:  decode_pe_op = `PEOP_XOR;
            `OP_SHIFT:decode_pe_op = `PEOP_SHIFT;
            `OP_MOV:  decode_pe_op = `PEOP_PASS;
            `OP_MOVI: decode_pe_op = `PEOP_PASS;
            `OP_ZERO: decode_pe_op = `PEOP_ZERO;
            `OP_NEG:  decode_pe_op = `PEOP_NEG;
            `OP_ABS:  decode_pe_op = `PEOP_ABS;
            default:  decode_pe_op = `PEOP_PASS;
        endcase
    end
endfunction

// synthesis translate_off
// always @(posedge clk) if (agu_fault) $display("WARNING: AGU address out of range");
// synthesis translate_on

endmodule
