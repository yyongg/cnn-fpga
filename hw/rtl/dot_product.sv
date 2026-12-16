// pipelined simd dot product: sum of act[i] * wgt[i]
//
// act lanes are in_bits wide: unsigned (4 bit activations) or signed (8 bit image).
// wgt lanes are signed 4 bit. lane i is at bits [i*w +: w]
//
// latency DOT_LAT (3): registered products, a register halfway down the adder tree
// (level MID) and a registered output. each tree level grows by one bit only, to
// keep carry chains short
module dot_product
  import cnn_pkg::*;
#(
  parameter int SIMD      = 16,
  parameter int IN_BITS   = 4,
  parameter bit IN_SIGNED = 0
) (
  input  logic                    clk,
  input  logic [SIMD*IN_BITS-1:0] act,
  input  logic [SIMD*WGT_W-1:0]   wgt,
  output acc_t                    sum
);

  localparam int PW     = IN_BITS + WGT_W + 1;              // signed product width
  localparam int LEVELS = (SIMD > 1) ? $clog2(SIMD) : 0;
  localparam int NPAD   = 1 << LEVELS;                       // simd rounded up to a power of 2
  localparam int MID    = LEVELS / 2;                        // tree level with a register

  // products. act gets one extra bit: a copy of its sign if signed, else zero
  logic signed [PW-1:0] prod [SIMD];

  for (genvar i = 0; i < SIMD; i++) begin : g_mul
    wire [IN_BITS-1:0]      x = act[i*IN_BITS +: IN_BITS];
    wire signed [IN_BITS:0] a = {IN_SIGNED && x[IN_BITS-1], x};
    wire signed [WGT_W-1:0] w = wgt[i*WGT_W +: WGT_W];

    always_ff @(posedge clk) prod[i] <= a * w;
  end

  // adder tree. g_lvl[l].node holds npad >> l partial sums of pw + l bits
  for (genvar l = 0; l <= LEVELS; l++) begin : g_lvl
    logic signed [PW+l-1:0] node [NPAD >> l];
    logic signed [PW+l-1:0] comb [NPAD >> l];

    for (genvar i = 0; i < (NPAD >> l); i++) begin : g_node
      if (l == 0) begin : g_leaf
        if (i < SIMD) begin : g_in
          assign comb[i] = prod[i];
        end else begin : g_pad
          assign comb[i] = '0;
        end
      end else begin : g_add
        assign comb[i] = g_lvl[l-1].node[2*i] + g_lvl[l-1].node[2*i+1];
      end

      if (l == MID) begin : g_reg
        always_ff @(posedge clk) node[i] <= comb[i];
      end else begin : g_wire
        assign node[i] = comb[i];
      end
    end
  end

  always_ff @(posedge clk) sum <= acc_t'(g_lvl[LEVELS].node[0]);

endmodule
