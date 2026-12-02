module pad_stream
  #(
    // Width (pixels per line) and height (lines per frame) of the input image.
     parameter                       width_px_p  = 28
    ,parameter                       height_px_p = width_px_p
    // Zero pixels added on every side.
    ,parameter                       pad_p       = 2
    // Bits per beat. Several channels can be packed side by side.
    ,parameter                       width_p     = 8)
   ( input [0:0]                     clk_i
    ,input [0:0]                     reset_i
    ,input [0:0]                     valid_i
    ,output [0:0]                    ready_o
    ,input  [width_p - 1 : 0]        data_i
    ,output [0:0]                    valid_o
    ,input [0:0]                     ready_i
    ,output [width_p - 1 : 0]        data_o
    );

//*---------------------------------------------------------
// Module Name: pad_stream
// Designed by: Rishikesh Sethuraman
// Description: Zero padding on a raster-order valid/ready stream. For every
// width_px_p x height_px_p input frame it emits a
// (width_px_p + 2*pad_p) x (height_px_p + 2*pad_p) frame, also in raster order,
// with pad_p zero pixels around the image (the "same" padding of the conv layers).
//
// A column/row counter walks the output frame:
//   border position   : emit 0 without taking an input beat (ready_o low).
//   interior position : pass the next input beat through (ready_o high).
// The output is a single register (like elastic), so it runs at one beat per
// cycle and data_o holds while valid_o is high and ready_i is low.
//*---------------------------------------------------------

localparam out_w_lp    = width_px_p + 2 * pad_p;
localparam out_h_lp    = height_px_p + 2 * pad_p;
localparam col_bits_lp = (out_w_lp > 1) ? $clog2(out_w_lp) : 1;
localparam row_bits_lp = (out_h_lp > 1) ? $clog2(out_h_lp) : 1;

// ---------------- Output position counters ----------------
logic [col_bits_lp - 1 : 0] col_q;
logic [row_bits_lp - 1 : 0] row_q;

wire inside_w = (32'(col_q) >= pad_p) & (32'(col_q) < pad_p + width_px_p)
              & (32'(row_q) >= pad_p) & (32'(row_q) < pad_p + height_px_p);

logic [0:0]           valid_q;
logic [width_p - 1:0] data_q;

wire slot_w = ~valid_q | ready_i;           // output register can take a beat
wire step_w = slot_w & (~inside_w | valid_i); // a beat (zero or pixel) moves out

assign ready_o = slot_w & inside_w;

always_ff @(posedge clk_i) begin
    if (reset_i) begin
        col_q <= '0;
        row_q <= '0;
    end else if (step_w) begin
        if (col_q == col_bits_lp'(out_w_lp - 1)) begin // check if last column
            col_q <= '0;
            row_q <= (row_q == row_bits_lp'(out_h_lp - 1)) ? '0 : row_q + 1'b1;
        end else begin
            col_q <= col_q + 1'b1;
        end
    end
end

// ---------------- Output register ----------------
always_ff @(posedge clk_i) begin
    if (reset_i) begin
        valid_q <= 1'b0;
        data_q  <= '0;
    end else if (slot_w) begin
        valid_q <= step_w;
        data_q  <= inside_w ? data_i : '0;
    end
end

assign valid_o = valid_q;
assign data_o  = data_q;

endmodule
