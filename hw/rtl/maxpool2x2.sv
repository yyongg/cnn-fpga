// 2x2 max pool with stride 2 on a raster order pixel stream, writing the pooled
// pixels straight into the next layer's ram
//
// works on the 4 bit activation codes directly, since max commutes with the
// quantization. keeps the previous pixel and a half row buffer:
//   even row, odd x: rowbuf[x/2] = max(prev, cur)
//   odd row, odd x:  write max(rowbuf[x/2], prev, cur) to (y/2)*out_w + x/2
// input pixels must be at least 2 cycles apart (conv_layer gives 9 or more)
module maxpool2x2
  import cnn_pkg::*;
#(
  parameter int IN_W = 24,   // input width, even
  parameter int IN_H = 24,   // input height, even
  parameter int C    = 16    // channels packed per pixel
) (
  input  logic                                 clk,
  input  logic                                 rst_n,
  input  logic                                 in_valid,
  input  logic [$clog2(IN_W)-1:0]              in_x,
  input  logic [$clog2(IN_H)-1:0]              in_y,
  input  logic [C*ACT_W-1:0]                   in_data,
  output logic                                 wr_en,
  output logic [$clog2(IN_W*IN_H/4)-1:0]       wr_addr,
  output logic [C*ACT_W-1:0]                   wr_data
);

  localparam int OUT_W = IN_W / 2;
  localparam int OAW   = $clog2(IN_W*IN_H/4);

  // channel by channel max of two packed pixels
  function automatic logic [C*ACT_W-1:0] lane_max(input logic [C*ACT_W-1:0] a,
                                                  input logic [C*ACT_W-1:0] b);
    logic [C*ACT_W-1:0] r;
    for (int i = 0; i < C; i++)
      r[i*ACT_W +: ACT_W] = (a[i*ACT_W +: ACT_W] > b[i*ACT_W +: ACT_W])
                            ? a[i*ACT_W +: ACT_W] : b[i*ACT_W +: ACT_W];
    return r;
  endfunction

  logic [C*ACT_W-1:0] prev;
  logic [C*ACT_W-1:0] rowbuf [OUT_W];

  wire [C*ACT_W-1:0] hmax = lane_max(prev, in_data);
  wire [$clog2(IN_W)-1:0] half_x = in_x >> 1;

  always_ff @(posedge clk) begin
    wr_en <= 1'b0;
    if (rst_n && in_valid) begin
      if (!in_x[0]) begin
        prev <= in_data;
      end else if (!in_y[0]) begin
        rowbuf[half_x] <= hmax;
      end else begin
        wr_en   <= 1'b1;
        wr_addr <= OAW'((in_y >> 1) * OUT_W + half_x);
        wr_data <= lane_max(rowbuf[half_x], hmax);
      end
    end
  end

endmodule
