module conv2
  #(
    // This is the number of pixels in each line of the image. The CNN zero-pads
    // the 14x14 pool1 output by 1 on every side, so each line conv2 sees is 16 pixels.
     parameter  linewidth_px_p = 16
    // Number of lines in each frame (also padded).
    ,parameter  height_px_p = linewidth_px_p
    ,parameter width_p = 8)
   (input [0:0] clk_i
    ,input [0:0] reset_i
    ,input [0:0] valid_i
    ,output [0:0] ready_o
    // Unsigned uint8 activations, one per input channel.
    ,input [width_p - 1 : 0] data1_i
    ,input [width_p - 1 : 0] data2_i
    ,output logic [0:0] valid_o
    ,input [0:0] ready_i
    // 18 products of uint8 x int8 plus the bias fit in 22 signed bits.
    ,output signed [21 : 0] data1_o
    ,output signed [21 : 0] data2_o
    ,output signed [21 : 0] data3_o
    );

//*---------------------------------------------------------
// Module Name: conv2
// Designed by: Kailan Bugata
// Description: This module implements the second convlutional layer of the CNN. It takes in a stream of zero-padded image pixels (linewidth_px_p x height_px_p, raster order) with each entering data_i at valid_i and ready_o. The module consists of several RAM delay buffers which all connect to a 3x3 sliding window; every accepted pixel shifts the windows and the delay buffers. Row/column counters track where the pixel sits in the frame. Only once the windows hold a full 3x3 patch of the current frame (row >= 2 and col >= 2) does a counter start counting from 0 to 8, so a 16x16 padded frame gives exactly 14x14 outputs. For each number in the counter, a specific entry of the sliding window(one for each data) and BRAM memory, which is holding the weight data is inputted into a MAC8_21 module. window_w[0] is the newest pixel (bottom right of the patch), so tap k of the PyTorch-ordered kernel is multiplied with window_w[8 - k]. When the count finishes, the two MAC outputs of each filter are added with the bias (conv2_bias_acc.mem) and inputted into a ReLU module, and the result is stored in an output DFF together with valid_o. valid_o stays high until ready_i, and no new pixel is accepted while a result is waiting. The module will output three data_o signals for the three filters in this convolution layer. There are 6 MACs in the module with two per output filter. For each filter, data1 and data2 goes in and gets muliplied by a 3x3 kernel(Kernel A for data1 and Kernel B for data2)
//*---------------------------------------------------------

localparam kernel_lp = 3;
localparam taps_lp = kernel_lp * kernel_lp;
localparam tap_bits_lp = $clog2(taps_lp);
localparam mac_width_lp = 21;
localparam acc_width_lp = 22;
localparam col_bits_lp = $clog2(linewidth_px_p);
localparam row_bits_lp = $clog2(height_px_p);

typedef enum logic [1:0] {
    IDLE  = 2'd0,
    COUNTING  = 2'd1,
    DONE = 2'd2  // MACs hold the full sums; load the output DFFs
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

// Start a convolution only when the windows hold a full patch of this frame
wire start_w = in_fire_w
             & (32'(row_q) >= kernel_lp - 1)
             & (32'(col_q) >= kernel_lp - 1);

// 5 bits so the second channel's weight address (counter + 9) fits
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
      if(counter_q == 5'(taps_lp - 1)) begin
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

//0 and 1 for data1_i, 2 and 3 for data2_i
wire [width_p-1:0] ram0_out, ram1_out, ram2_out, ram3_out;

/* verilator lint_off PINCONNECTEMPTY */ // delay buffers always accept; their ready_o/valid_o are unused
// The delay buffers shift on the same handshake as the windows
delaybuffer #(
.width_p(width_p),
.delay_p(linewidth_px_p - 1)
) delay1
(
.clk_i(clk_i),
.reset_i(reset_i),
.valid_i(in_fire_w),
.data_i(data1_i),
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
.data_i(data2_i),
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
logic [width_p-1:0] window1_w [8:0];
logic [width_p-1:0] window2_w [8:0];

always_ff @(posedge clk_i) begin
  if(reset_i) begin
    for(int i = 0; i < 9; i++) begin
      window1_w[i] <= '0;
      window2_w[i] <= '0;
    end
  end else if(in_fire_w) begin //same condition as valid_i in the ram delay buffer

  // Three pixels from the oldest line.
    window2_w[8] <= window2_w[7];
    window2_w[7] <= window2_w[6];
    window2_w[6] <= ram3_out;

  // Three pixels from the next line.
    window2_w[5] <= window2_w[4];
    window2_w[4] <= window2_w[3];
    window2_w[3] <= ram2_out;

  // Three pixels from the "newest" line.
    window2_w[2] <= window2_w[1];
    window2_w[1] <= window2_w[0];
    window2_w[0] <= data2_i;


  // Three pixels from the oldest line.
    window1_w[8] <= window1_w[7];
    window1_w[7] <= window1_w[6];
    window1_w[6] <= ram1_out;

  // Three pixels from the next line.
    window1_w[5] <= window1_w[4];
    window1_w[4] <= window1_w[3];
    window1_w[3] <= ram0_out;

  // Three pixels from the "newest" line.
    window1_w[2] <= window1_w[1];
    window1_w[1] <= window1_w[0];
    window1_w[0] <= data1_i;
  end
end


logic signed [width_p-1:0] filter0weight1_o, filter0weight2_o, filter1weight1_o, filter1weight2_o, filter2weight1_o, filter2weight2_o ;

//Filter 0
ram_2r1w_sync #(
.width_p(width_p),
.depth_p(18),
.filename_p("conv2_weightF0.mem"),
.init_p(1)
) WeightRam0
(
.clk_i(clk_i),
.reset_i(reset_i),
.wr_valid_i(1'b0),
.wr_data_i('0),
.wr_addr_i('0),
.rd_valid1_i(1'b1),
.rd_valid2_i(1'b1),
.rd_addr1_i(counter_d),
.rd_addr2_i(counter_d + 5'd9),
.rd_data1_o(filter0weight1_o),
.rd_data2_o(filter0weight2_o)
);

//Filter 1
ram_2r1w_sync #(
.width_p(width_p),
.depth_p(18),
.filename_p("conv2_weightF1.mem"),
.init_p(1)
) WeightRam1
(
.clk_i(clk_i),
.reset_i(reset_i),
.wr_valid_i(1'b0),
.wr_data_i('0),
.wr_addr_i('0),
.rd_valid1_i(1'b1),
.rd_valid2_i(1'b1),
.rd_addr1_i(counter_d),
.rd_addr2_i(counter_d + 5'd9),
.rd_data1_o(filter1weight1_o),
.rd_data2_o(filter1weight2_o)
);

//Filter 2
ram_2r1w_sync #(
.width_p(width_p),
.depth_p(18),
.filename_p("conv2_weightF2.mem"),
.init_p(1)
) WeightRam2
(
.clk_i(clk_i),
.reset_i(reset_i),
.wr_valid_i(1'b0),
.wr_data_i('0),
.wr_addr_i('0),
.rd_valid1_i(1'b1),
.rd_valid2_i(1'b1),
.rd_addr1_i(counter_d),
.rd_addr2_i(counter_d + 5'd9),
.rd_data1_o(filter2weight1_o),
.rd_data2_o(filter2weight2_o)
);

// Bias at the accumulator's scale, one 32-bit word per filter
/* verilator lint_off UNUSEDSIGNAL */
logic [31:0] bias_mem [0:2];
/* verilator lint_on UNUSEDSIGNAL */
initial begin
  $readmemh("conv2_bias_acc.mem", bias_mem);
end
wire signed [acc_width_lp - 1 : 0] bias1_w = bias_mem[0][acc_width_lp - 1 : 0];
wire signed [acc_width_lp - 1 : 0] bias2_w = bias_mem[1][acc_width_lp - 1 : 0];
wire signed [acc_width_lp - 1 : 0] bias3_w = bias_mem[2][acc_width_lp - 1 : 0];

// Take a new pixel only when idle and the output DFFs are free (or being read)
assign ready_o = (state_q == IDLE) & (~valid_o | ready_i);

// Kernel tap k pairs with window_w[8 - k] (window_w[0] is the newest pixel)
wire [tap_bits_lp - 1 : 0] tap_w = tap_bits_lp'(taps_lp - 1) - tap_bits_lp'(counter_q);

logic signed [mac_width_lp - 1 : 0] macF01_o, macF02_o, macF11_o,macF12_o,macF21_o,macF22_o;
logic signed [acc_width_lp - 1 : 0] pipelineDFF1_o, pipelineDFF2_o, pipelineDFF3_o;


//Filter 0
MAC8_21 MAC1 (
.clk_i(clk_i),
.reset_i(reset_i | start_w),
.data_i(window1_w[tap_w]),
.weight_i(filter0weight1_o),
.mac_o(macF01_o)
);

MAC8_21 MAC2 (
.clk_i(clk_i),
.reset_i(reset_i | start_w),
.data_i(window2_w[tap_w]),
.weight_i(filter0weight2_o),
.mac_o(macF02_o)
);

//Filter 1
MAC8_21 MAC3 (
.clk_i(clk_i),
.reset_i(reset_i | start_w),
.data_i(window1_w[tap_w]),
.weight_i(filter1weight1_o),
.mac_o(macF11_o)
);

MAC8_21 MAC4 (
.clk_i(clk_i),
.reset_i(reset_i | start_w),
.data_i(window2_w[tap_w]),
.weight_i(filter1weight2_o),
.mac_o(macF12_o)
);


//Filter 2
MAC8_21 MAC5 (
.clk_i(clk_i),
.reset_i(reset_i | start_w),
.data_i(window1_w[tap_w]),
.weight_i(filter2weight1_o),
.mac_o(macF21_o)
);

MAC8_21 MAC6 (
.clk_i(clk_i),
.reset_i(reset_i | start_w),
.data_i(window2_w[tap_w]),
.weight_i(filter2weight2_o),
.mac_o(macF22_o)
);

//adding the two channels and the bias
wire signed [acc_width_lp - 1 : 0] sum1_w = macF01_o + macF02_o + bias1_w;
wire signed [acc_width_lp - 1 : 0] sum2_w = macF11_o + macF12_o + bias2_w;
wire signed [acc_width_lp - 1 : 0] sum3_w = macF21_o + macF22_o + bias3_w;
wire signed [acc_width_lp - 1 : 0] relu1_w, relu2_w, relu3_w;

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

ReLU #(.width_p(acc_width_lp))
ReLU3 (
.data_i(sum3_w),
.data_o(relu3_w)
);

// Output DFFs: data and valid_o load together and hold until ready_i
always_ff @(posedge clk_i) begin
  if(reset_i) begin
    pipelineDFF1_o <= '0;
    pipelineDFF2_o <= '0;
    pipelineDFF3_o <= '0;
    valid_o <= 1'b0;
  end else if(state_q == DONE) begin
    pipelineDFF1_o <= relu1_w;
    pipelineDFF2_o <= relu2_w;
    pipelineDFF3_o <= relu3_w;
    valid_o <= 1'b1;
  end else if(ready_i) begin
    valid_o <= 1'b0;
  end
end

assign data1_o = pipelineDFF1_o;
assign data2_o = pipelineDFF2_o;
assign data3_o = pipelineDFF3_o;

endmodule
