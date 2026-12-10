`timescale 1ns / 1ps
`include "accelerator_pkg.vh"

module device_control (
    input  wire                     clk,
    input  wire                     reset,
    input  wire                     start_kernel,
    input  wire [`NUM_CORES-1:0]    core_done,
    input  wire [`NUM_CORES-1:0]    core_active,
    output reg                      core_enable,
    output reg                      accel_busy,
    output reg                      kernel_done
);

localparam IDLE       = 3'd0;
localparam LOAD       = 3'd1;
localparam WAIT_START = 3'd2;
localparam RUN        = 3'd3;
localparam DONE       = 3'd4;

localparam [15:0] START_TIMEOUT = 16'd1023;

reg [2:0]  state;
reg [15:0] start_wait;

wire all_cores_done   = &core_done;
wire all_cores_active = &core_active;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        state       <= IDLE;
        core_enable <= 0;
        accel_busy  <= 0;
        kernel_done <= 0;
        start_wait  <= 0;
    end else begin
        case (state)
        IDLE: begin
            kernel_done <= 0;
            accel_busy  <= 0;
            start_wait  <= 0;
            if (start_kernel) state <= LOAD;
        end
        LOAD: begin
            core_enable <= 1;
            accel_busy  <= 1;
            state       <= WAIT_START;
        end
        WAIT_START: begin
            start_wait <= start_wait + 16'd1;
            if (all_cores_active || start_wait >= START_TIMEOUT) state <= RUN;
        end
        RUN: begin
            if (all_cores_done) state <= DONE;
        end
        DONE: begin
            core_enable <= 0;
            accel_busy  <= 0;
            kernel_done <= 1;
            state       <= IDLE;
        end
        default: state <= IDLE;
        endcase
    end
end

endmodule
