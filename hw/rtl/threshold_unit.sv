// Folded BatchNorm + quantized ReLU: the 4-bit output is the number of the
// 15 per-channel thresholds that the accumulator meets or exceeds.
// thr packs threshold k (signed ACC_W bits) at bits [k*ACC_W +: ACC_W].
//
// The 15 comparisons are registered; q is the popcount of the registered
// results, so q is valid one cycle after acc/thr.
module threshold_unit
  import cnn_pkg::*;
(
  input  logic                   clk,
  input  acc_t                   acc,
  input  logic [N_THR*ACC_W-1:0] thr,
  output logic [ACT_W-1:0]       q
);

  logic [N_THR-1:0] ge;

  always_ff @(posedge clk)
    for (int k = 0; k < N_THR; k++)
      ge[k] <= (acc >= $signed(thr[k*ACC_W +: ACC_W]));

  always_comb begin
    q = '0;
    for (int k = 0; k < N_THR; k++) q += ACT_W'(ge[k]);
  end

endmodule
