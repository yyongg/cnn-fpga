// folded batchnorm + quantized relu: q is how many of the 15 thresholds acc meets
// or exceeds. threshold k is at thr[k*ACC_W +: ACC_W]
//
// the compares are registered and q is their popcount, so q lags acc by one cycle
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
