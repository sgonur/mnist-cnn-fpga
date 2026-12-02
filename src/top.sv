module top
  #(
    // uart_rx samples each bit for 8 * prescale_p clock cycles.
    // 108 gives 115200 baud from the Basys3's 100 MHz clock (100e6 / (115200 * 8)).
     parameter prescale_p = 108)
   ( input [0:0]                     clk_i
    ,input [0:0]                     reset_i
    // 8N1 serial input. Each frame is the 784 pixels of a 28x28 image, raster order.
    ,input [0:0]                     rx_serial_i
    // Predicted digit, updated once per frame. digit_valid_o pulses when it changes.
    ,output [3:0]                    digit_o
    ,output [0:0]                    digit_valid_o
    // The ten FC scores behind digit_o, score i in bits [i*24 +: 24].
    ,output [10 * 24 - 1 : 0]        scores_o
    // Sticky UART error flags, cleared by reset.
    ,output logic [0:0]              rx_frame_error_o
    ,output logic [0:0]              rx_overrun_error_o
    );

//*---------------------------------------------------------
// Module Name: top
// Designed by: Rishikesh Sethuraman
// Description: The whole CNN of proposal Table I, layers 0-9. Layer 0 is the
// UART receiver: uart_rx turns the serial input into a valid/ready stream of
// pixel bytes, which feeds cnn_core (layers 1-9) directly. cnn_core reports the
// predicted digit and its scores once per 784-byte frame. Reset starts a new frame.
//
// uart_rx has a one-byte output register, so the core must take each byte
// before the next one finishes arriving. At prescale_p = 108 a byte lasts
// 10 * 8 * 108 = 8640 cycles, far longer than the core's slowest stretch (the
// conv1 work on the bottom padding rows at the end of a frame). The simulation
// runs a much smaller prescale_p and waits for each frame's digit before
// sending the next image.
//*---------------------------------------------------------

wire [7:0] rx_data_w;
wire [0:0] rx_valid_w, rx_ready_w;
wire [0:0] rx_overrun_w, rx_frame_w;

uart_rx #(
    .DATA_WIDTH(8)
) rx (
    .clk(clk_i),
    .rst(reset_i),
    .m_axis_tdata(rx_data_w),
    .m_axis_tvalid(rx_valid_w),
    .m_axis_tready(rx_ready_w),
    .rxd(rx_serial_i),
    /* verilator lint_off PINCONNECTEMPTY */
    .busy(),
    /* verilator lint_on PINCONNECTEMPTY */
    .overrun_error(rx_overrun_w),
    .frame_error(rx_frame_w),
    .prescale(16'(prescale_p))
);

cnn_core core (
    .clk_i(clk_i),
    .reset_i(reset_i),
    .valid_i(rx_valid_w),
    .ready_o(rx_ready_w),
    .data_i(rx_data_w),
    .valid_o(digit_valid_o),
    .ready_i(1'b1),
    .digit_o(digit_o),
    .scores_o(scores_o)
);

always_ff @(posedge clk_i) begin
    if (reset_i) begin
        rx_frame_error_o   <= 1'b0;
        rx_overrun_error_o <= 1'b0;
    end else begin
        rx_frame_error_o   <= rx_frame_error_o | rx_frame_w;
        rx_overrun_error_o <= rx_overrun_error_o | rx_overrun_w;
    end
end

endmodule
