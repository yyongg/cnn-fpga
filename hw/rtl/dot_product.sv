// Pipelined SIMD dot product: sum over i of act[i] * wgt[i].
//
// act lanes are IN_BITS wide and either unsigned (4-bit ReLU outputs) or
// signed (the 8-bit input image). wgt lanes are signed 4-bit. Lane i sits at
// bits [i*W +: W] of each packed vector.
//
// Latency is cnn_pkg::DOT_LAT (3) cycles:
//   1. registered products
//   2. explicit binary adder tree, registered halfway down (level MID)
//   3. registered output
// Each tree level is only one bit wider than the one below, which keeps the
// carry chains short.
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

  localparam int PW     = IN_BITS + WGT_W + 1;            // signed product width
  localparam int LEVELS = (SIMD > 1) ? $clog2(SIMD) : 0;
  localparam int NPAD   = 1 << LEVELS;                     // SIMD rounded up to 2^k
  localparam int MID    = LEVELS / 2;                      // registered tree level

  // ---------------------------------------------------------- products
  logic signed [PW-1:0] prod [SIMD];

  for (genvar i = 0; i < SIMD; i++) begin : g_mul
    logic signed [IN_BITS:0] a;
    logic signed [WGT_W-1:0] w;
    logic                    a_msb;

    // Sign-extend signed inputs, zero-extend unsigned ones.
    assign a_msb = IN_SIGNED ? act[i*IN_BITS + IN_BITS-1] : 1'b0;
    assign a     = {a_msb, act[i*IN_BITS +: IN_BITS]};
    assign w     = wgt[i*WGT_W +: WGT_W];

    always_ff @(posedge clk) prod[i] <= a * w;
  end

  // ---------------------------------------------------------- adder tree
  // g_lvl[l].node holds NPAD >> l partial sums of PW + l bits.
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
