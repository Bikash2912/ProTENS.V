`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

// ============================================================================
// core_tile_buffer.v  --  RTL v2
//
//  * ACTIVATION / RESULT memory: ONE unified 16 KiB TRUE DUAL-PORT RAM
//    (ACT_DEPTH = IN_DEPTH + OUT_DEPTH = 1024 rows x 128 bit), split in two
//    8 KiB banks by the row-address MSB (bit ADDR_W-1 = byte-address bit 13):
//        rows [  0..511] = Bank A      rows [512..1023] = Bank B
//    Port A (the old "in_*" port)  : host loader writes, STORE writes, SYS_LOAD / LOAD reads
//    Port B (the old "out_*" port) : SYS_DRAIN writes, LOAD_OUT / residual / host-readback reads
//    The bank bit is NOT decided here: systolic_core_execute drives
//    {bank_sel, offset} on port A and {~bank_sel, offset} on port B, so port A
//    always reads the bank that port B is NOT writing (ping-pong).
//    Same-address read+write in one cycle returns the OLD data (read-first).
//    The two always-blocks below write the same array from two ports on one
//    clock -- the usual TDP-RAM inference template. Simultaneous writes from
//    both ports to the same address are undefined; the core FSM never does
//    that (host loads are only legal while the core is idle, as in v1).
//
//  * WEIGHT memory: unchanged from v1.
//
//  * BIAS memory (v2): BIAS_DEPTH rows x 512 bit = 16 PEs x 32-bit bias.
//    Host write port is still 128 bit wide: bias_wr_addr = {row[4:0], quarter[1:0]},
//    quarter q fills PEs 4q..4q+3 (little-endian 32-bit words, PE index = lane).
//    Over APB (wrapper unchanged: addr = offset[13:4]) that is simply a linear
//    64-byte-per-row layout starting at the core's bias region base.
//    BIAS_FILE (simulation) = one line per row, 128 hex digits (512 bit).
//
// Byte lanes are still unrolled into 16 separate 8-bit memories (v1 style, so
// the Synplify byte-write LSRAM inference trick is preserved). This file was
// generated from a 16-lane template; I could not run Synplify/Vivado here, so
// RAM inference of the dual-port arrays is NOT tool-verified (simulation only).
// ============================================================================

module core_tile_buffer #(
    parameter ADDR_W    = `TILE_ADDR_W,
    parameter LANES     = `WARP_SIZE,
    parameter DATA_W    = `DATA_W,
    parameter ROW_W     = LANES * DATA_W,
    parameter IN_DEPTH  = `TILE_IN_DEPTH,     // rows in Bank A
    parameter WGT_DEPTH = `TILE_WGT_DEPTH,
    parameter OUT_DEPTH = `TILE_OUT_DEPTH,    // rows in Bank B
    parameter ACT_DEPTH = IN_DEPTH + OUT_DEPTH,
    parameter BIAS_W    = 32,
    parameter INPUT_FILE  = "",
    parameter WEIGHT_FILE = "",
    parameter BIAS_FILE   = ""
)(
    input  wire                   clk,
    // ---- activation DPRAM port A (physical 10-bit row address) ----
    input  wire [ADDR_W-1:0]      in_addr,
    input  wire [ROW_W-1:0]       in_wdata,
    input  wire [LANES-1:0]       in_we,
    output reg  [ROW_W-1:0]       in_rdata,

    input  wire [ADDR_W-1:0]      wgt_addr,
    input  wire [ROW_W-1:0]       wgt_wdata,
    input  wire [LANES-1:0]       wgt_we,
    output reg  [ROW_W-1:0]       wgt_rdata,

    // ---- activation DPRAM port B (physical 10-bit row address) ----
    input  wire [ADDR_W-1:0]      out_addr,
    input  wire [ROW_W-1:0]       out_wdata,
    input  wire [LANES-1:0]       out_we,
    output reg  [ROW_W-1:0]       out_rdata,

    // ---- bias read: one 512-bit row = 16 x 32-bit ----
    input  wire [ADDR_W-1:0]      bias_addr,
    output reg  [LANES*BIAS_W-1:0] bias_rdata,

    // ---- runtime bias write (128-bit beats; addr = {row, quarter}) ----
    input  wire                   bias_we,
    input  wire [ADDR_W-1:0]      bias_wr_addr,
    input  wire [ROW_W-1:0]       bias_wdata
);

function integer clog2_f;
    input integer value;
    integer v;
    begin
        v = value - 1;
        for (clog2_f = 0; v > 0; clog2_f = clog2_f + 1) v = v >> 1;
    end
endfunction

localparam ACT_AW  = clog2_f(ACT_DEPTH);
localparam WGT_AW  = clog2_f(WGT_DEPTH);
localparam BIAS_DEPTH = `BIAS_DEPTH;
localparam BIAS_AW = clog2_f(BIAS_DEPTH);

wire [ACT_AW-1:0] pa_a = in_addr[ACT_AW-1:0];    // port A
wire [ACT_AW-1:0] pb_a = out_addr[ACT_AW-1:0];   // port B
wire [WGT_AW-1:0] wgt_a = wgt_addr[WGT_AW-1:0];
wire [BIAS_AW-1:0] bias_a   = bias_addr[BIAS_AW-1:0];
wire [BIAS_AW-1:0] bias_wra = bias_wr_addr[BIAS_AW+1:2];   // row
wire [1:0]         bias_wrq = bias_wr_addr[1:0];           // quarter

// ============================================================================
// UNROLLED LSRAM ARRAYS
// ============================================================================
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_0 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_1 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_2 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_3 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_4 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_5 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_6 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_7 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_8 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_9 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_10 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_11 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_12 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_13 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_14 [0:ACT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] act_mem_15 [0:ACT_DEPTH-1];

/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_0 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_1 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_2 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_3 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_4 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_5 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_6 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_7 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_8 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_9 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_10 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_11 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_12 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_13 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_14 [0:WGT_DEPTH-1];
/* synthesis syn_ramstyle = "lsram" */ reg [7:0] w_mem_15 [0:WGT_DEPTH-1];

// BIAS MEMORY: four 128-bit quarter arrays read in parallel => 512-bit row
reg [ROW_W-1:0] bias_mem_q0 [0:BIAS_DEPTH-1];
reg [ROW_W-1:0] bias_mem_q1 [0:BIAS_DEPTH-1];
reg [ROW_W-1:0] bias_mem_q2 [0:BIAS_DEPTH-1];
reg [ROW_W-1:0] bias_mem_q3 [0:BIAS_DEPTH-1];

// ============================================================================
// INITIALISATION (simulation / bitstream init)
// ============================================================================
reg [ROW_W-1:0]        temp_init_arr  [0:WGT_DEPTH-1];
reg [4*ROW_W-1:0]      temp_bias_arr  [0:BIAS_DEPTH-1];

integer i;
initial begin
    for (i = 0; i < ACT_DEPTH; i = i + 1) begin
        act_mem_0[i] = 0;
        act_mem_1[i] = 0;
        act_mem_2[i] = 0;
        act_mem_3[i] = 0;
        act_mem_4[i] = 0;
        act_mem_5[i] = 0;
        act_mem_6[i] = 0;
        act_mem_7[i] = 0;
        act_mem_8[i] = 0;
        act_mem_9[i] = 0;
        act_mem_10[i] = 0;
        act_mem_11[i] = 0;
        act_mem_12[i] = 0;
        act_mem_13[i] = 0;
        act_mem_14[i] = 0;
        act_mem_15[i] = 0;
    end
    for (i = 0; i < WGT_DEPTH; i = i + 1) begin
        w_mem_0[i] = 0;
        w_mem_1[i] = 0;
        w_mem_2[i] = 0;
        w_mem_3[i] = 0;
        w_mem_4[i] = 0;
        w_mem_5[i] = 0;
        w_mem_6[i] = 0;
        w_mem_7[i] = 0;
        w_mem_8[i] = 0;
        w_mem_9[i] = 0;
        w_mem_10[i] = 0;
        w_mem_11[i] = 0;
        w_mem_12[i] = 0;
        w_mem_13[i] = 0;
        w_mem_14[i] = 0;
        w_mem_15[i] = 0;
    end
    for (i = 0; i < BIAS_DEPTH; i = i + 1) begin
        bias_mem_q0[i] = 0; bias_mem_q1[i] = 0; bias_mem_q2[i] = 0; bias_mem_q3[i] = 0;
    end

    // INPUT_FILE preloads Bank A (rows 0..IN_DEPTH-1), as the v1 input BRAM did.
    if (INPUT_FILE != "") begin
        for (i = 0; i < WGT_DEPTH; i = i + 1) temp_init_arr[i] = {ROW_W{1'b0}};
        $readmemh(INPUT_FILE, temp_init_arr);
        for (i = 0; i < IN_DEPTH; i = i + 1) begin
            act_mem_0[i] = temp_init_arr[i][7:0];
            act_mem_1[i] = temp_init_arr[i][15:8];
            act_mem_2[i] = temp_init_arr[i][23:16];
            act_mem_3[i] = temp_init_arr[i][31:24];
            act_mem_4[i] = temp_init_arr[i][39:32];
            act_mem_5[i] = temp_init_arr[i][47:40];
            act_mem_6[i] = temp_init_arr[i][55:48];
            act_mem_7[i] = temp_init_arr[i][63:56];
            act_mem_8[i] = temp_init_arr[i][71:64];
            act_mem_9[i] = temp_init_arr[i][79:72];
            act_mem_10[i] = temp_init_arr[i][87:80];
            act_mem_11[i] = temp_init_arr[i][95:88];
            act_mem_12[i] = temp_init_arr[i][103:96];
            act_mem_13[i] = temp_init_arr[i][111:104];
            act_mem_14[i] = temp_init_arr[i][119:112];
            act_mem_15[i] = temp_init_arr[i][127:120];
        end
    end
    if (WEIGHT_FILE != "") begin
        for (i = 0; i < WGT_DEPTH; i = i + 1) temp_init_arr[i] = {ROW_W{1'b0}};
        $readmemh(WEIGHT_FILE, temp_init_arr);
        for (i = 0; i < WGT_DEPTH; i = i + 1) begin
            w_mem_0[i] = temp_init_arr[i][7:0];
            w_mem_1[i] = temp_init_arr[i][15:8];
            w_mem_2[i] = temp_init_arr[i][23:16];
            w_mem_3[i] = temp_init_arr[i][31:24];
            w_mem_4[i] = temp_init_arr[i][39:32];
            w_mem_5[i] = temp_init_arr[i][47:40];
            w_mem_6[i] = temp_init_arr[i][55:48];
            w_mem_7[i] = temp_init_arr[i][63:56];
            w_mem_8[i] = temp_init_arr[i][71:64];
            w_mem_9[i] = temp_init_arr[i][79:72];
            w_mem_10[i] = temp_init_arr[i][87:80];
            w_mem_11[i] = temp_init_arr[i][95:88];
            w_mem_12[i] = temp_init_arr[i][103:96];
            w_mem_13[i] = temp_init_arr[i][111:104];
            w_mem_14[i] = temp_init_arr[i][119:112];
            w_mem_15[i] = temp_init_arr[i][127:120];
        end
    end
    if (BIAS_FILE != "") begin
        for (i = 0; i < BIAS_DEPTH; i = i + 1) temp_bias_arr[i] = {4*ROW_W{1'b0}};
        $readmemh(BIAS_FILE, temp_bias_arr);
        for (i = 0; i < BIAS_DEPTH; i = i + 1) begin
            bias_mem_q0[i] = temp_bias_arr[i][1*ROW_W-1 -: ROW_W];
            bias_mem_q1[i] = temp_bias_arr[i][2*ROW_W-1 -: ROW_W];
            bias_mem_q2[i] = temp_bias_arr[i][3*ROW_W-1 -: ROW_W];
            bias_mem_q3[i] = temp_bias_arr[i][4*ROW_W-1 -: ROW_W];
        end
    end
end

// ============================================================================
// ACTIVATION DPRAM -- PORT A (read/write)
// ============================================================================
always @(posedge clk) begin
    if (in_we[0])  act_mem_0[pa_a] <= in_wdata[7:0];
    if (in_we[1])  act_mem_1[pa_a] <= in_wdata[15:8];
    if (in_we[2])  act_mem_2[pa_a] <= in_wdata[23:16];
    if (in_we[3])  act_mem_3[pa_a] <= in_wdata[31:24];
    if (in_we[4])  act_mem_4[pa_a] <= in_wdata[39:32];
    if (in_we[5])  act_mem_5[pa_a] <= in_wdata[47:40];
    if (in_we[6])  act_mem_6[pa_a] <= in_wdata[55:48];
    if (in_we[7])  act_mem_7[pa_a] <= in_wdata[63:56];
    if (in_we[8])  act_mem_8[pa_a] <= in_wdata[71:64];
    if (in_we[9])  act_mem_9[pa_a] <= in_wdata[79:72];
    if (in_we[10])  act_mem_10[pa_a] <= in_wdata[87:80];
    if (in_we[11])  act_mem_11[pa_a] <= in_wdata[95:88];
    if (in_we[12])  act_mem_12[pa_a] <= in_wdata[103:96];
    if (in_we[13])  act_mem_13[pa_a] <= in_wdata[111:104];
    if (in_we[14])  act_mem_14[pa_a] <= in_wdata[119:112];
    if (in_we[15])  act_mem_15[pa_a] <= in_wdata[127:120];
    in_rdata <= {
        act_mem_15[pa_a],
        act_mem_14[pa_a],
        act_mem_13[pa_a],
        act_mem_12[pa_a],
        act_mem_11[pa_a],
        act_mem_10[pa_a],
        act_mem_9[pa_a],
        act_mem_8[pa_a],
        act_mem_7[pa_a],
        act_mem_6[pa_a],
        act_mem_5[pa_a],
        act_mem_4[pa_a],
        act_mem_3[pa_a],
        act_mem_2[pa_a],
        act_mem_1[pa_a],
        act_mem_0[pa_a]
    };
end

// ACTIVATION DPRAM -- PORT B (read/write)
always @(posedge clk) begin
    if (out_we[0])  act_mem_0[pb_a] <= out_wdata[7:0];
    if (out_we[1])  act_mem_1[pb_a] <= out_wdata[15:8];
    if (out_we[2])  act_mem_2[pb_a] <= out_wdata[23:16];
    if (out_we[3])  act_mem_3[pb_a] <= out_wdata[31:24];
    if (out_we[4])  act_mem_4[pb_a] <= out_wdata[39:32];
    if (out_we[5])  act_mem_5[pb_a] <= out_wdata[47:40];
    if (out_we[6])  act_mem_6[pb_a] <= out_wdata[55:48];
    if (out_we[7])  act_mem_7[pb_a] <= out_wdata[63:56];
    if (out_we[8])  act_mem_8[pb_a] <= out_wdata[71:64];
    if (out_we[9])  act_mem_9[pb_a] <= out_wdata[79:72];
    if (out_we[10])  act_mem_10[pb_a] <= out_wdata[87:80];
    if (out_we[11])  act_mem_11[pb_a] <= out_wdata[95:88];
    if (out_we[12])  act_mem_12[pb_a] <= out_wdata[103:96];
    if (out_we[13])  act_mem_13[pb_a] <= out_wdata[111:104];
    if (out_we[14])  act_mem_14[pb_a] <= out_wdata[119:112];
    if (out_we[15])  act_mem_15[pb_a] <= out_wdata[127:120];
    out_rdata <= {
        act_mem_15[pb_a],
        act_mem_14[pb_a],
        act_mem_13[pb_a],
        act_mem_12[pb_a],
        act_mem_11[pb_a],
        act_mem_10[pb_a],
        act_mem_9[pb_a],
        act_mem_8[pb_a],
        act_mem_7[pb_a],
        act_mem_6[pb_a],
        act_mem_5[pb_a],
        act_mem_4[pb_a],
        act_mem_3[pb_a],
        act_mem_2[pb_a],
        act_mem_1[pb_a],
        act_mem_0[pb_a]
    };
end

// WEIGHT memory (unchanged from v1)
always @(posedge clk) begin
    if (wgt_we[0])  w_mem_0[wgt_a] <= wgt_wdata[7:0];
    if (wgt_we[1])  w_mem_1[wgt_a] <= wgt_wdata[15:8];
    if (wgt_we[2])  w_mem_2[wgt_a] <= wgt_wdata[23:16];
    if (wgt_we[3])  w_mem_3[wgt_a] <= wgt_wdata[31:24];
    if (wgt_we[4])  w_mem_4[wgt_a] <= wgt_wdata[39:32];
    if (wgt_we[5])  w_mem_5[wgt_a] <= wgt_wdata[47:40];
    if (wgt_we[6])  w_mem_6[wgt_a] <= wgt_wdata[55:48];
    if (wgt_we[7])  w_mem_7[wgt_a] <= wgt_wdata[63:56];
    if (wgt_we[8])  w_mem_8[wgt_a] <= wgt_wdata[71:64];
    if (wgt_we[9])  w_mem_9[wgt_a] <= wgt_wdata[79:72];
    if (wgt_we[10])  w_mem_10[wgt_a] <= wgt_wdata[87:80];
    if (wgt_we[11])  w_mem_11[wgt_a] <= wgt_wdata[95:88];
    if (wgt_we[12])  w_mem_12[wgt_a] <= wgt_wdata[103:96];
    if (wgt_we[13])  w_mem_13[wgt_a] <= wgt_wdata[111:104];
    if (wgt_we[14])  w_mem_14[wgt_a] <= wgt_wdata[119:112];
    if (wgt_we[15])  w_mem_15[wgt_a] <= wgt_wdata[127:120];

    wgt_rdata <= {
        w_mem_15[wgt_a],
        w_mem_14[wgt_a],
        w_mem_13[wgt_a],
        w_mem_12[wgt_a],
        w_mem_11[wgt_a],
        w_mem_10[wgt_a],
        w_mem_9[wgt_a],
        w_mem_8[wgt_a],
        w_mem_7[wgt_a],
        w_mem_6[wgt_a],
        w_mem_5[wgt_a],
        w_mem_4[wgt_a],
        w_mem_3[wgt_a],
        w_mem_2[wgt_a],
        w_mem_1[wgt_a],
        w_mem_0[wgt_a]
    };
end

// BIAS memory: 128-bit write beats select a quarter; all four quarters read together.
always @(posedge clk) begin
    if (bias_we) begin
        case (bias_wrq)
            2'd0: bias_mem_q0[bias_wra] <= bias_wdata;
            2'd1: bias_mem_q1[bias_wra] <= bias_wdata;
            2'd2: bias_mem_q2[bias_wra] <= bias_wdata;
            2'd3: bias_mem_q3[bias_wra] <= bias_wdata;
        endcase
    end
    bias_rdata <= { bias_mem_q3[bias_a], bias_mem_q2[bias_a],
                    bias_mem_q1[bias_a], bias_mem_q0[bias_a] };
end

endmodule
