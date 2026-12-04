module flatten_fc
  #(
    // FC accumulator width. 147 products of uint8 x int8 (plus the bias) need 24 bits.
     parameter acc_width_p = 24
  )
(
  input clk_i,
  input reset_i,
  // One pool2 pixel per beat: channel 0/1/2 of the 3x7x7 map, raster order.
  input [7:0] data1_i,
  input [7:0] data2_i,
  input [7:0] data3_i,
  output logic ready_o,
  input valid_i,
  // Predicted digit, held with valid_o until ready_i.
  output logic [3:0] digit_o,
  output logic valid_o,
  input ready_i,
  // The ten FC scores (acc + bias) behind digit_o, score i in bits [i*acc_width_p +: acc_width_p].
  output logic [10 * acc_width_p - 1 : 0] scores_o
);

//*---------------------------------------------------------
// Module Name: flatten_fc
// Designed by: Kailan Bugata
// Description: This module implements the flatten and fully connected layers of the CNN, followed by the argmax. In ACCUMULATING it takes 49 beats (one 7x7 pool2 pixel of all three channels per beat) and writes them into fc_buffer in channel-major order (index c*49 + r*7 + col, the same order as PyTorch's flatten). After the 49th beat it stops taking data (ready_o low) and goes to MAC, where it walks the 147 buffer entries through 10 MAC8_21 modules (one per digit, 24-bit accumulators) with weights read from five dual-port BRAMs (fc_weight01..89.mem, two digits per BRAM). In DONE the accumulators hold the full sums, the bias (fc_bias_acc.mem) is added, Argmax picks the digit, and digit_o, scores_o and valid_o load together. valid_o stays high until ready_i, then the module goes back to ACCUMULATING for the next frame.
//*---------------------------------------------------------

localparam beats_lp = 49;
localparam inputs_lp = 3 * beats_lp; // 147

logic [7:0] data_o;

typedef enum logic [1:0] {
    ACCUMULATING  = 2'd0,
    MAC = 2'd1,
    DONE = 2'd2
} state_t;

state_t state_d,state_q;

logic [7:0] fc_buffer [0:146]; //buffer to hold and organize data by (000000..011111..112222.22)

logic [$clog2(beats_lp)-1:0] accum_counter_q, accum_counter_d;
// 9 bits so the second digit's weight address (counter + 147) fits
logic [$clog2(2 * inputs_lp)-1:0] mac_counter_q, mac_counter_d;

always_ff @(posedge clk_i) begin
  if(reset_i) begin
    accum_counter_q <= '0;
    mac_counter_q <= '0;
    state_q <= ACCUMULATING;
  end else begin
    accum_counter_q <= accum_counter_d;
    mac_counter_q <= mac_counter_d;
    state_q <= state_d;
  end
end

always_ff @(posedge clk_i) begin
  if(ready_o & valid_i) begin
    fc_buffer[8'(accum_counter_q)]          <= data1_i; // Indices 0..48
    fc_buffer[8'(accum_counter_q) + 8'd49]  <= data2_i; // Indices 49..97
    fc_buffer[8'(accum_counter_q) + 8'd98]  <= data3_i; // Indices 98..146
  end
end

// The last beat of a frame starts the MAC pass (and clears the accumulators)
wire mac_start_w = (state_q == ACCUMULATING) & valid_i & (accum_counter_q == 6'(beats_lp - 1));

always_comb begin
  state_d = state_q;
  ready_o = 0;
  accum_counter_d = accum_counter_q;
  mac_counter_d = mac_counter_q;
  data_o = 0; // products are 0 outside MAC, so the accumulators hold their sums

  case(state_q)
    ACCUMULATING: begin
      ready_o = 1;
      if(valid_i) begin
        if(accum_counter_q == 6'(beats_lp - 1)) begin
          accum_counter_d = '0;
          mac_counter_d = '0;
          state_d = MAC; //buffer is filled now time for MAC
        end else begin
          accum_counter_d = accum_counter_q + 1; // Increment counter!
        end
      end
    end
    MAC: begin
      data_o = fc_buffer[mac_counter_q[7:0]]; // < 147 here
      if(mac_counter_q == 9'(inputs_lp - 1)) begin
        mac_counter_d = '0;
        state_d = DONE;
      end else begin
        mac_counter_d = mac_counter_q + 1; // Increment MAC counter
      end
    end
    DONE: begin
      if(~valid_o | ready_i) begin //output register is free, result loads this cycle
        state_d = ACCUMULATING;
      end
    end
    default: begin
      state_d = ACCUMULATING;
    end
  endcase
end

// The weight BRAM reads are synchronous, so they are addressed with mac_counter_d:
// the weight for entry k is ready in the cycle where mac_counter_q == k.
wire signed [acc_width_p - 1 : 0] mac_accum_out [0:9];

logic signed [7:0] weight0,weight1,weight2,weight3,weight4,weight5,weight6,weight7,weight8,weight9;

ram_2r1w_sync #(
.width_p(8),
.depth_p(294),
.filename_p("fc_weight01.mem"),
.init_p(1)
) WeightRam01
(
.clk_i(clk_i),
.reset_i(reset_i),
.wr_valid_i(1'b0),
.wr_data_i('0),
.wr_addr_i('0),
.rd_valid1_i(1'b1),
.rd_valid2_i(1'b1),
.rd_addr1_i(mac_counter_d),
.rd_addr2_i(mac_counter_d + 9'd147),
.rd_data1_o(weight0),
.rd_data2_o(weight1)
);

MAC8_21 #(.acc_width_p(acc_width_p)) MAC0 (
.clk_i(clk_i),
.reset_i(reset_i | mac_start_w),
.data_i(data_o),
.weight_i(weight0),
.mac_o(mac_accum_out[0])
);

MAC8_21 #(.acc_width_p(acc_width_p)) MAC1 (
.clk_i(clk_i),
.reset_i(reset_i | mac_start_w),
.data_i(data_o),
.weight_i(weight1),
.mac_o(mac_accum_out[1])
);


ram_2r1w_sync #(
.width_p(8),
.depth_p(294),
.filename_p("fc_weight23.mem"),
.init_p(1)
) WeightRam23
(
.clk_i(clk_i),
.reset_i(reset_i),
.wr_valid_i(1'b0),
.wr_data_i('0),
.wr_addr_i('0),
.rd_valid1_i(1'b1),
.rd_valid2_i(1'b1),
.rd_addr1_i(mac_counter_d),
.rd_addr2_i(mac_counter_d + 9'd147),
.rd_data1_o(weight2),
.rd_data2_o(weight3)
);

MAC8_21 #(.acc_width_p(acc_width_p)) MAC2 (
.clk_i(clk_i),
.reset_i(reset_i | mac_start_w),
.data_i(data_o),
.weight_i(weight2),
.mac_o(mac_accum_out[2])
);

MAC8_21 #(.acc_width_p(acc_width_p)) MAC3 (
.clk_i(clk_i),
.reset_i(reset_i | mac_start_w),
.data_i(data_o),
.weight_i(weight3),
.mac_o(mac_accum_out[3])
);

ram_2r1w_sync #(
.width_p(8),
.depth_p(294),
.filename_p("fc_weight45.mem"),
.init_p(1)
) WeightRam45
(
.clk_i(clk_i),
.reset_i(reset_i),
.wr_valid_i(1'b0),
.wr_data_i('0),
.wr_addr_i('0),
.rd_valid1_i(1'b1),
.rd_valid2_i(1'b1),
.rd_addr1_i(mac_counter_d),
.rd_addr2_i(mac_counter_d + 9'd147),
.rd_data1_o(weight4),
.rd_data2_o(weight5)
);

MAC8_21 #(.acc_width_p(acc_width_p)) MAC4 (
.clk_i(clk_i),
.reset_i(reset_i | mac_start_w),
.data_i(data_o),
.weight_i(weight4),
.mac_o(mac_accum_out[4])
);

MAC8_21 #(.acc_width_p(acc_width_p)) MAC5 (
.clk_i(clk_i),
.reset_i(reset_i | mac_start_w),
.data_i(data_o),
.weight_i(weight5),
.mac_o(mac_accum_out[5])
);

ram_2r1w_sync #(
.width_p(8),
.depth_p(294),
.filename_p("fc_weight67.mem"),
.init_p(1)
) WeightRam67
(
.clk_i(clk_i),
.reset_i(reset_i),
.wr_valid_i(1'b0),
.wr_data_i('0),
.wr_addr_i('0),
.rd_valid1_i(1'b1),
.rd_valid2_i(1'b1),
.rd_addr1_i(mac_counter_d),
.rd_addr2_i(mac_counter_d + 9'd147),
.rd_data1_o(weight6),
.rd_data2_o(weight7)
);

MAC8_21 #(.acc_width_p(acc_width_p)) MAC6 (
.clk_i(clk_i),
.reset_i(reset_i | mac_start_w),
.data_i(data_o),
.weight_i(weight6),
.mac_o(mac_accum_out[6])
);

MAC8_21 #(.acc_width_p(acc_width_p)) MAC7 (
.clk_i(clk_i),
.reset_i(reset_i | mac_start_w),
.data_i(data_o),
.weight_i(weight7),
.mac_o(mac_accum_out[7])
);

ram_2r1w_sync #(
.width_p(8),
.depth_p(294),
.filename_p("fc_weight89.mem"),
.init_p(1)
) WeightRam89
(
.clk_i(clk_i),
.reset_i(reset_i),
.wr_valid_i(1'b0),
.wr_data_i('0),
.wr_addr_i('0),
.rd_valid1_i(1'b1),
.rd_valid2_i(1'b1),
.rd_addr1_i(mac_counter_d),
.rd_addr2_i(mac_counter_d + 9'd147),
.rd_data1_o(weight8),
.rd_data2_o(weight9)
);

MAC8_21 #(.acc_width_p(acc_width_p)) MAC8 (
.clk_i(clk_i),
.reset_i(reset_i | mac_start_w),
.data_i(data_o),
.weight_i(weight8),
.mac_o(mac_accum_out[8])
);

MAC8_21 #(.acc_width_p(acc_width_p)) MAC9 (
.clk_i(clk_i),
.reset_i(reset_i | mac_start_w),
.data_i(data_o),
.weight_i(weight9),
.mac_o(mac_accum_out[9])
);

// Bias at the accumulator's scale, one 32-bit word per digit
/* verilator lint_off UNUSEDSIGNAL */
logic [31:0] fc_bias [0:9];
/* verilator lint_on UNUSEDSIGNAL */
initial begin
  $readmemh("fc_bias_acc.mem", fc_bias);
end

wire signed [acc_width_p - 1 : 0] scores_w [0:9];
wire [10 * acc_width_p - 1 : 0] scores_packed_w;

genvar i;
generate
  for (i = 0; i < 10; i++) begin : score
    assign scores_w[i] = mac_accum_out[i] + fc_bias[i][acc_width_p - 1 : 0];
    assign scores_packed_w[i * acc_width_p +: acc_width_p] = scores_w[i];
  end
endgenerate

wire [3:0] digit;
Argmax #(.width_p(acc_width_p)) greatPerformace (
  .scores(scores_w),
  .winning_digit(digit)
);

always_ff @(posedge clk_i) begin
  if(reset_i) begin
      digit_o <= 4'b0;
      scores_o <= '0;
      valid_o <= 0;
    end else begin
      if((state_q == DONE) & (~valid_o | ready_i)) begin
        digit_o <= digit;
        scores_o <= scores_packed_w;
        valid_o <= 1;
      end else if(ready_i) begin
        valid_o <= 0;
      end
  end
end

endmodule
