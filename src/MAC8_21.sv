module MAC8_21
  #(
    // Accumulator width. 21 holds 25 or 18 products of 8x8 bits; the FC layer
    // (147 products) needs 24.
     parameter acc_width_p = 21
    // 0: data_i is unsigned (uint8 activations). 1: data_i is signed (int8 input pixels).
    ,parameter signed_data_p = 0
  )
  (
    input clk_i,
    input reset_i,
    input [7:0] data_i,
    input signed [7:0] weight_i,
    output signed [acc_width_p - 1:0] mac_o //we might need to increase the output length
  );
//*---------------------------------------------------------
// Module Name: MAC8_21
// Designed by: Kailan Bugata
// Description: This module implements multiply-accumulate for an 8-bit input data (unsigned by default, signed when signed_data_p = 1) and 8-bit signed weight value, outputting an acc_width_p-bit signed output (21 bits by default).
//*---------------------------------------------------------

wire signed [8:0] data_ext;
wire signed [acc_width_p - 1:0] product;

assign data_ext = signed_data_p ? {data_i[7], data_i} : {1'b0, data_i}; //casted data_i to signed for the multiplication
assign product = data_ext * weight_i;

logic signed [acc_width_p - 1:0] accumulator_d, accumulator_q;

always_comb begin
  accumulator_d = accumulator_q + product;
end

always_ff @(posedge clk_i) begin
  if (reset_i) begin
    accumulator_q <= '0;
  end else begin
    accumulator_q <= accumulator_d;
  end
end

assign mac_o = accumulator_q;

endmodule
