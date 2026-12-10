`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

// ============================================================================
// simt_agu.v  -  ProTENS-V V3 Universal 2-D Address Generation Unit
// ============================================================================
// In V2.1 this logic lived inline in systolic_core_execute.v as the
// "generic programmable conv" path (current_layer == 6).  V3 moves it into
// its own module and adds a kernel-size parameter K in {1, 3}, selected at
// run time by microcode (OP_CONV_CONFIG rd[1:0]):
//
//   K = 3  (MODE_CONV3X3 / MODE_DEPTHWISE)  - identical to V2.1:
//       kernel walk : quarter -> kx (0..2) -> ky
//       iy = oy*stride - pad + ky ;  ix = ox*stride - pad + kx
//       row = iy*in_dim + ix          (padding taps -> pad_row, quarter 0)
//
//   K = 1  (MODE_CONV1X1)  - pure linear address generator:
//       kernel walk : quarter -> krow (0, 1, 2, ...)
//       row = (oy*stride)*in_dim + ox*stride + krow      (pad ignored)
//       * Pointwise conv : krow stays 0 (<= 16 channels fit one row), the
//                          tile walk visits every output pixel.
//       * Dense / GEMM   : in_dim = out_dim = 1, so row = krow: a linear walk
//                          over the packed input vector / matrix rows.
//
// Counter control is by single-cycle strobes from the core FSM:
//   cfg_we     : OP_CONV_CONFIG  - load geometry, clear all counters
//   ctx_reset  : OP_AGU_CONFIG ctx 0 - clear counters (geometry kept)
//   adv_kernel : OP_AGU_ADV ctx 0 - next kernel chunk
//   adv_tile   : OP_AGU_ADV ctx 2 - next output pixel (clears kernel walk)
//
// wide = 0 truncates the row to 9 bits (bit-exact with V2.1 microcode);
// wide = 1 gives the full ACT_OFF_W-bit offset into a 2048-row bank.
// ============================================================================

module simt_agu #(
    parameter OFF_W = `ACT_OFF_W,     // row-offset width (11)
    parameter DIM_W = 6               // in_dim / out_dim / coordinate width
)(
    input  wire              clk,
    input  wire              reset,

    // configuration (OP_CONV_CONFIG)
    input  wire              cfg_we,
    input  wire [1:0]        cfg_stride,
    input  wire [1:0]        cfg_pad,
    input  wire [DIM_W-1:0]  cfg_in_dim,
    input  wire [DIM_W-1:0]  cfg_out_dim,
    input  wire [1:0]        cfg_quarters,
    input  wire [1:0]        cfg_mode,       // MODE_CONV3X3 / MODE_CONV1X1 / MODE_DEPTHWISE
    input  wire              cfg_m4,         // M4: one tile = 4 consecutive output pixels (one per PE row)

    // counter strobes
    input  wire              ctx_reset,
    input  wire              adv_kernel,
    input  wire              adv_tile,

    // addressing mode
    input  wire              wide,           // 0 = V2 9-bit rows, 1 = V3 11-bit rows
    input  wire [OFF_W-1:0]  pad_row,        // zero row used for padding taps

    // generated address
    output wire [OFF_W-1:0]  row_off,
    output wire [1:0]        quarter,
    output wire              in_bounds,
    output wire              k1_mode,

    // M4 multi-pixel outputs (pixel i = tile pixel + i in raster order, i = 0..3)
    output wire              m4_mode,
    output wire [4*OFF_W-1:0] row_off_m,     // row address of pixel i at the current kernel step
    output wire [1:0]        quarter_raw,    // current quarter (pad taps read the all-zero pad row)
    output wire [3:0]        pix_valid       // pixel i exists (tail tile when out_dim^2 % 4 != 0)
);

    reg [1:0]        stride_r, pad_r, quarters_r, mode_r;
    reg              m4_r;
    reg [DIM_W-1:0]  in_dim_r, out_dim_r;
    reg [DIM_W-1:0]  ox, oy;
    reg [1:0]        q, kx, ky;
    reg [OFF_W-1:0]  krow;

    assign k1_mode = (mode_r == `MODE_CONV1X1);
    assign m4_mode = m4_r;

    // ------------------------------------------------------------------
    // M4: raster-order pixel stepping (ox + n, wrapping into the next rows).
    // n <= 4, so at most 4 wraps are needed even for out_dim = 1.
    // ------------------------------------------------------------------
    function [2*(DIM_W+2)-1:0] step_px;       // returns {oy', ox'}
        input [DIM_W-1:0] oy_i, ox_i, dim;
        input [2:0]       n;
        reg   [DIM_W+1:0] ty, tx;
        integer           s;
        begin
            ty = {2'b00, oy_i};
            tx = {2'b00, ox_i} + n;
            for (s = 0; s < 4; s = s + 1)
                if (tx >= {2'b00, dim}) begin
                    tx = tx - {2'b00, dim};
                    ty = ty + 1'b1;
                end
            step_px = {ty, tx};
        end
    endfunction

    wire [2*(DIM_W+2)-1:0] step4 = step_px(oy, ox, out_dim_r, 3'd4);   // next M4 tile origin

    // ------------------------------------------------------------------
    // Counters (strobe behaviour for K=3 matches V2.1 exactly)
    // ------------------------------------------------------------------
    always @(posedge clk or posedge reset) begin
        if (reset) begin
            stride_r   <= 2'd1;
            pad_r      <= 2'd0;
            in_dim_r   <= 6'd28;
            out_dim_r  <= 6'd26;
            quarters_r <= 2'd0;
            mode_r     <= `MODE_CONV3X3;
            m4_r       <= 1'b0;
            ox <= 0; oy <= 0; q <= 0; kx <= 0; ky <= 0; krow <= 0;
        end else if (cfg_we) begin
            stride_r   <= cfg_stride;
            pad_r      <= cfg_pad;
            in_dim_r   <= cfg_in_dim;
            out_dim_r  <= cfg_out_dim;
            quarters_r <= cfg_quarters;
            mode_r     <= cfg_mode;
            m4_r       <= cfg_m4;
            ox <= 0; oy <= 0; q <= 0; kx <= 0; ky <= 0; krow <= 0;
        end else if (ctx_reset) begin
            ox <= 0; oy <= 0; q <= 0; kx <= 0; ky <= 0; krow <= 0;
        end else if (adv_tile) begin
            q <= 0; kx <= 0; ky <= 0; krow <= 0;
            if (m4_r) begin                              // M4: next group of 4 pixels
                {oy, ox} <= {step4[DIM_W+DIM_W+1:DIM_W+2], step4[DIM_W-1:0]};
            end else if (ox == out_dim_r - 1'b1) begin
                ox <= 0;
                oy <= oy + 1'b1;
            end else begin
                ox <= ox + 1'b1;
            end
        end else if (adv_kernel) begin
            if (q == quarters_r) begin
                q <= 0;
                if (k1_mode) begin
                    krow <= krow + 1'b1;               // K=1: linear row walk
                end else if (kx == 2'd2) begin         // K=3: kx then ky
                    kx <= 0;
                    ky <= ky + 1'b1;
                end else begin
                    kx <= kx + 1'b1;
                end
            end else begin
                q <= q + 1'b1;
            end
        end
    end

    // ------------------------------------------------------------------
    // Address arithmetic
    // ------------------------------------------------------------------
    wire [1:0]  eff_pad = k1_mode ? 2'd0 : pad_r;
    wire [1:0]  eff_kx  = k1_mode ? 2'd0 : kx;
    wire [1:0]  eff_ky  = k1_mode ? 2'd0 : ky;

    wire signed [15:0] iy = $signed({10'd0, oy} * {14'd0, stride_r}) - $signed({14'd0, eff_pad}) + $signed({14'd0, eff_ky});
    wire signed [15:0] ix = $signed({10'd0, ox} * {14'd0, stride_r}) - $signed({14'd0, eff_pad}) + $signed({14'd0, eff_kx});

    assign in_bounds = (iy >= 16'sd0) && (iy < $signed({10'd0, in_dim_r})) &&
                       (ix >= 16'sd0) && (ix < $signed({10'd0, in_dim_r}));

    wire [12:0] spatial = iy[DIM_W-1:0] * in_dim_r + ix[DIM_W-1:0];
    wire [12:0] lin     = spatial + krow;            // krow == 0 for K=3
    wire [OFF_W-1:0] row_raw = wide ? lin[OFF_W-1:0] : {{(OFF_W-9){1'b0}}, lin[8:0]};

    assign row_off = in_bounds ? row_raw : pad_row;
    assign quarter = in_bounds ? q : 2'd0;

    // ------------------------------------------------------------------
    // M4: per-pixel address of the same kernel tap for pixels 0..3
    // ------------------------------------------------------------------
    assign quarter_raw = q;

    genvar gp;
    generate
        for (gp = 0; gp < 4; gp = gp + 1) begin : gen_m4
            wire [2*(DIM_W+2)-1:0] st  = step_px(oy, ox, out_dim_r, gp);
            wire [DIM_W+1:0]       poy = st[2*(DIM_W+2)-1:DIM_W+2];
            wire [DIM_W+1:0]       pox = st[DIM_W+1:0];
            wire signed [15:0] piy = $signed({8'd0, poy} * {14'd0, stride_r}) - $signed({14'd0, eff_pad}) + $signed({14'd0, eff_ky});
            wire signed [15:0] pix = $signed({8'd0, pox} * {14'd0, stride_r}) - $signed({14'd0, eff_pad}) + $signed({14'd0, eff_kx});
            wire pin = (piy >= 16'sd0) && (piy < $signed({10'd0, in_dim_r})) &&
                       (pix >= 16'sd0) && (pix < $signed({10'd0, in_dim_r}));
            wire [12:0] plin = piy[DIM_W:0] * in_dim_r + pix[DIM_W:0] + krow;
            wire [OFF_W-1:0] praw = wide ? plin[OFF_W-1:0] : {{(OFF_W-9){1'b0}}, plin[8:0]};
            assign pix_valid[gp] = (poy < {2'b00, out_dim_r});
            assign row_off_m[gp*OFF_W +: OFF_W] = (pin && pix_valid[gp]) ? praw : pad_row;
        end
    endgenerate

endmodule
