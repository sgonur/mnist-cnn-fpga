module conv1
  #(
    // This is the number of pixels in each line of the image. The CNN zero-pads
    // the 28x28 input by 2 on every side, so each line conv1 sees is 32 pixels.
     parameter  linewidth_px_p = 32
    // Number of lines in each frame (also padded).
    ,parameter  height_px_p = linewidth_px_p
    ,parameter width_p = 8)
   ( input [0:0] clk_i
    ,input [0:0] reset_i
    ,input [0:0] valid_i
    ,output [0:0] ready_o
    // Signed int8 pixel: the uint8 pixel with its MSB flipped (pixel - 128).
    ,input [width_p - 1 : 0] data_i
    ,output logic [0:0] valid_o
    ,input [0:0] ready_i
    // 25 products of int8 x int8 plus the bias fit in 21 signed bits.
    ,output signed [20 : 0] data1_o
    ,output signed [20 : 0] data2_o
    );

//*---------------------------------------------------------
// Module Name: conv1
// Designed by: Kailan Bugata
// Description: This module implements the first convlutional layer of the CNN. It takes in a stream of zero-padded image pixels (linewidth_px_p x height_px_p, raster order) with each entering data_i at valid_i and ready_o. The module consists of several RAM delay buffers which all connect to a 5x5 sliding window; every accepted pixel shifts the window and the delay buffers. Row/column counters track where the pixel sits in the frame. Only once the window holds a full 5x5 patch of the current frame (row >= 4 and col >= 4) does a counter start counting from 0 to 24, so a 32x32 padded frame gives exactly 28x28 outputs and windows that wrap across lines or frames are never used. For each number in the counter, a specific entry of the sliding window and BRAM memory, which is holding the weight data is inputted into a MAC8_21 module (signed x signed). window_w[0] is the newest pixel (bottom right of the patch), so tap k of the PyTorch-ordered kernel is multiplied with window_w[24 - k]. When the count finishes, the MAC output is added with the bias (conv1_bias_acc.mem) and inputted into a ReLU module, and the result is stored in an output DFF together with valid_o. valid_o stays high until ready_i, and no new pixel is accepted while a result is waiting. The module will output two data_o signals for both of the filters in this convolution layer.
//*---------------------------------------------------------

localparam kernel_lp = 5;
localparam taps_lp = kernel_lp * kernel_lp;
localparam tap_bits_lp = $clog2(taps_lp);
localparam acc_width_lp = 21;
localparam col_bits_lp = $clog2(linewidth_px_p);
localparam row_bits_lp = $clog2(height_px_p);

typedef enum logic [1:0] {
    IDLE  = 2'd0,
    COUNTING  = 2'd1,
    DONE = 2'd2  // MAC holds the full sum; load the output DFF
} state_t;

state_t state_d, state_q;

wire in_fire_w = valid_i & ready_o; // handshake

// Where the accepted pixel sits in the padded frame
logic [col_bits_lp - 1 : 0] col_q;
logic [row_bits_lp - 1 : 0] row_q;

always_ff @(posedge clk_i) begin
  if(reset_i) begin
    col_q <= '0;
    row_q <= '0;
  end else if(in_fire_w) begin
    if(col_q == col_bits_lp'(linewidth_px_p - 1)) begin
      col_q <= '0;
      row_q <= (row_q == row_bits_lp'(height_px_p - 1)) ? '0 : row_q + 1'b1;
    end else begin
      col_q <= col_q + 1'b1;
    end
  end
end

// Start a convolution only when the window holds a full patch of this frame
wire start_w = in_fire_w
             & (32'(row_q) >= kernel_lp - 1)
             & (32'(col_q) >= kernel_lp - 1);

// 6 bits so the second filter's weight address (counter + 25) fits
logic [$clog2(2 * taps_lp) - 1 : 0] counter_d, counter_q;
//Counter logic for reading from Mem, handling all pixels going thru MAC
always_comb begin
  state_d = state_q;
  counter_d = counter_q;
  case(state_q)
    IDLE: begin
      if(start_w) begin
        counter_d = '0;
        state_d = COUNTING;
      end
    end
    COUNTING: begin
      if(counter_q == 6'(taps_lp - 1)) begin
        counter_d = '0;
        state_d = DONE;
      end else begin
        counter_d = counter_q + 1'b1;
      end
    end
    DONE: begin
      state_d = IDLE;
    end
    default: begin
      state_d = IDLE;
    end
  endcase
end

always_ff @(posedge clk_i) begin
  if(reset_i) begin
    state_q <= IDLE;
    counter_q <= '0;
  end else begin
    state_q <= state_d;
    counter_q <= counter_d;
  end
end

wire [width_p-1:0] ram0_out, ram1_out, ram2_out, ram3_out;

/* verilator lint_off PINCONNECTEMPTY */ // delay buffers always accept; their ready_o/valid_o are unused
// The delay buffers shift on the same handshake as the window
delaybuffer #(
.width_p(width_p),
.delay_p(linewidth_px_p - 1)
) delay1
(
.clk_i(clk_i),
.reset_i(reset_i),
.valid_i(in_fire_w),
.data_i(data_i),
.ready_i(1'b1),
.ready_o(),
.valid_o(),
.data_o(ram0_out)
);


delaybuffer #(
.width_p(width_p),
.delay_p(linewidth_px_p - 1)
) delay2
(
.clk_i(clk_i),
.reset_i(reset_i),
.valid_i(in_fire_w),
.data_i(ram0_out),
.ready_i(1'b1),
.ready_o(),
.valid_o(),
.data_o(ram1_out)
);

delaybuffer #(
.width_p(width_p),
.delay_p(linewidth_px_p - 1)
) delay3
(
.clk_i(clk_i),
.reset_i(reset_i),
.valid_i(in_fire_w),
.data_i(ram1_out),
.ready_i(1'b1),
.ready_o(),
.valid_o(),
.data_o(ram2_out)
);

delaybuffer #(
.width_p(width_p),
.delay_p(linewidth_px_p - 1)
) delay4
(
.clk_i(clk_i),
.reset_i(reset_i),
.valid_i(in_fire_w),
.data_i(ram2_out),
.ready_i(1'b1),
.ready_o(),
.valid_o(),
.data_o(ram3_out)
);

/* verilator lint_on PINCONNECTEMPTY */

//Sliding window construction (treat as a packed array so easier to iterate thru them for MAC)
logic [width_p-1:0] window_w [24:0];

always_ff @(posedge clk_i) begin
  if(reset_i) begin
    for(int i = 0; i < 25; i++) begin
      window_w[i] <= '0;
    end
  end else if(in_fire_w) begin //same condition as valid_i in the ram delay buffer

  // Five pixels from the oldest line.
    window_w[24] <= window_w[23];
    window_w[23] <= window_w[22];
    window_w[22] <= window_w[21];
    window_w[21] <= window_w[20];
    window_w[20] <= ram3_out;

  // Five pixels from the next line.
    window_w[19] <= window_w[18];
    window_w[18] <= window_w[17];
    window_w[17] <= window_w[16];
    window_w[16] <= window_w[15];
    window_w[15] <= ram2_out;

    window_w[14] <= window_w[13];
    window_w[13] <= window_w[12];
    window_w[12] <= window_w[11];
    window_w[11] <= window_w[10];
    window_w[10] <= ram1_out;

    window_w[9] <= window_w[8];
    window_w[8] <= window_w[7];
    window_w[7] <= window_w[6];
    window_w[6] <= window_w[5];
    window_w[5] <= ram0_out;

  // Five pixels from the "newest" line.
    window_w[4] <= window_w[3];
    window_w[3] <= window_w[2];
    window_w[2] <= window_w[1];
    window_w[1] <= window_w[0];
    window_w[0] <= data_i;
  end
end


logic signed [width_p-1:0] filterweight1_o, filterweight2_o;

//dual read port RAM. The read is synchronous, so it is addressed with
//counter_d: the weight for tap k is ready in the cycle where counter_q == k.
ram_2r1w_sync #(
.width_p(width_p),
.depth_p(50),
.filename_p("conv1_weight.mem"),
.init_p(1)
) WeightRam
(
.clk_i(clk_i),
.reset_i(reset_i),
.wr_valid_i(1'b0),
.wr_data_i('0),
.wr_addr_i('0),
.rd_valid1_i(1'b1),
.rd_valid2_i(1'b1),
.rd_addr1_i(counter_d),
.rd_addr2_i(counter_d + 6'd25),
.rd_data1_o(filterweight1_o),
.rd_data2_o(filterweight2_o)
);

// Bias at the accumulator's scale, one 32-bit word per filter
/* verilator lint_off UNUSEDSIGNAL */
logic [31:0] bias_mem [0:1];
/* verilator lint_on UNUSEDSIGNAL */
initial begin
  $readmemh("conv1_bias_acc.mem", bias_mem);
end
wire signed [acc_width_lp - 1 : 0] bias1_w = bias_mem[0][acc_width_lp - 1 : 0];
wire signed [acc_width_lp - 1 : 0] bias2_w = bias_mem[1][acc_width_lp - 1 : 0];

// Take a new pixel only when idle and the output DFF is free (or being read)
assign ready_o = (state_q == IDLE) & (~valid_o | ready_i);

// Kernel tap k pairs with window_w[24 - k] (window_w[0] is the newest pixel)
wire [tap_bits_lp - 1 : 0] tap_w = tap_bits_lp'(taps_lp - 1) - tap_bits_lp'(counter_q);

logic signed [acc_width_lp - 1 : 0] mac1_o, mac2_o;
logic signed [acc_width_lp - 1 : 0] pipelineDFF1_o, pipelineDFF2_o;

MAC8_21 #(
.acc_width_p(acc_width_lp),
.signed_data_p(1)
) MAC1 (
.clk_i(clk_i),
.reset_i(reset_i | start_w),
.data_i(window_w[tap_w]),
.weight_i(filterweight1_o),
.mac_o(mac1_o)
);

MAC8_21 #(
.acc_width_p(acc_width_lp),
.signed_data_p(1)
) MAC2 (
.clk_i(clk_i),
.reset_i(reset_i | start_w),
.data_i(window_w[tap_w]),
.weight_i(filterweight2_o),
.mac_o(mac2_o)
);

wire signed [acc_width_lp - 1 : 0] sum1_w = mac1_o + bias1_w; //adding the bias
wire signed [acc_width_lp - 1 : 0] sum2_w = mac2_o + bias2_w;
wire signed [acc_width_lp - 1 : 0] relu1_w, relu2_w;

ReLU #(.width_p(acc_width_lp))
ReLU1 (
.data_i(sum1_w),
.data_o(relu1_w)
);

ReLU #(.width_p(acc_width_lp))
ReLU2 (
.data_i(sum2_w),
.data_o(relu2_w)
);

// Output DFF: data and valid_o load together and hold until ready_i
always_ff @(posedge clk_i) begin
  if(reset_i) begin
    pipelineDFF1_o <= '0;
    pipelineDFF2_o <= '0;
    valid_o <= 1'b0;
  end else if(state_q == DONE) begin
    pipelineDFF1_o <= relu1_w;
    pipelineDFF2_o <= relu2_w;
    valid_o <= 1'b1;
  end else if(ready_i) begin
    valid_o <= 1'b0;
  end
end

assign data1_o = pipelineDFF1_o;
assign data2_o = pipelineDFF2_o;

endmodule
