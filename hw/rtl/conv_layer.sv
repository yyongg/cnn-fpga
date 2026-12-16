// 3x3 valid convolution plus threshold activation (folded batchnorm + relu)
//
// input: one ram word per pixel, all ic channels packed
// output: one pixel at a time in raster order, all oc channels packed
//
// loop order: oy, ox, fold, ky, kx. each cycle reads one input pixel and computes
// pe output channels, so a layer takes out_h * out_w * (oc/pe) * 9 cycles
//
// pipeline:
//   stage 0: counters drive the ram and weight rom addresses
//   stage 1: dot products, summed over the 9 taps
//   stage 2: threshold compare
//   stage 3: collect each fold's channels in out_data
//
// memory files (from export_hw.py):
//   w_file: oc/pe*9 words of pe*ic*4 bits. word fold*9 + ky*3 + kx holds output
//           channel fold*pe + p, input channel i at bits [(p*ic + i)*4 +: 4]
//   t_file: oc*15 thresholds. entry oc*15 + k is threshold k of channel oc (ascending)
module conv_layer
  import cnn_pkg::*;
#(
  parameter int    IN_W      = 28,
  parameter int    IN_H      = 28,
  parameter int    IC        = 1,
  parameter int    OC        = 16,
  parameter int    PE        = 16,   // output channels computed in parallel, must divide oc
  parameter int    IN_BITS   = 4,
  parameter bit    IN_SIGNED = 0,
  parameter string W_FILE    = "",
  parameter string T_FILE    = ""
) (
  input  logic                         clk,
  input  logic                         rst_n,
  input  logic                         start,     // pulse, ignored while busy
  output logic                         busy,
  output logic                         done,      // pulse after the last pixel
  // input feature map ram read port (1 cycle latency)
  output logic [$clog2(IN_W*IN_H)-1:0] rd_addr,
  input  logic [IC*IN_BITS-1:0]        rd_data,
  // output pixels in raster order
  output logic                         out_valid,
  output logic [$clog2(IN_W-2)-1:0]    out_x,
  output logic [$clog2(IN_H-2)-1:0]    out_y,
  output logic [OC*ACT_W-1:0]          out_data
);

  localparam int OUT_W   = IN_W - 2;
  localparam int OUT_H   = IN_H - 2;
  localparam int FOLDS   = OC / PE;
  localparam int FW      = (FOLDS > 1) ? $clog2(FOLDS) : 1;
  localparam int XW      = $clog2(OUT_W);
  localparam int YW      = $clog2(OUT_H);
  localparam int AW      = $clog2(IN_W*IN_H);
  localparam int W_WIDTH = PE*IC*WGT_W;
  localparam int W_DEPTH = FOLDS*9;
  localparam int WAW     = (W_DEPTH > 1) ? $clog2(W_DEPTH) : 1;

  initial begin
    if (OC % PE != 0) $fatal(1, "conv_layer: PE (%0d) must divide OC (%0d)", PE, OC);
  end

  // roms
  logic [W_WIDTH-1:0] w_rom [W_DEPTH];
  acc_t               t_rom [OC*N_THR];

  initial begin
    $readmemh(W_FILE, w_rom);
    $readmemh(T_FILE, t_rom);
  end

  // stage 0: loop counters, each wraps when it and all inner ones are at their max
  logic [YW-1:0] oy;
  logic [XW-1:0] ox;
  logic [FW-1:0] fold;
  logic [1:0]    ky, kx;

  wire wrap_kx   = (kx == 2'd2);
  wire wrap_ky   = wrap_kx && (ky == 2'd2);   // last tap of the 3x3 window
  wire wrap_fold = wrap_ky && (fold == FW'(FOLDS-1));
  wire wrap_x    = wrap_fold && (ox == XW'(OUT_W-1));
  wire wrap_y    = wrap_x && (oy == YW'(OUT_H-1));

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      busy <= 1'b0;
    end else if (!busy) begin
      if (start) begin
        busy <= 1'b1;
        {oy, ox, fold, ky, kx} <= '0;
      end
    end else begin
      kx <= wrap_kx ? '0 : kx + 1'b1;
      if (wrap_kx)   ky   <= wrap_ky   ? '0 : ky + 1'b1;
      if (wrap_ky)   fold <= wrap_fold ? '0 : fold + 1'b1;
      if (wrap_fold) ox   <= wrap_x    ? '0 : ox + 1'b1;
      if (wrap_x)    oy   <= wrap_y    ? '0 : oy + 1'b1;
      if (wrap_y)    busy <= 1'b0;
    end
  end

  assign rd_addr = AW'((oy + ky) * IN_W + (ox + kx));

  logic [W_WIDTH-1:0] w_q;
  always_ff @(posedge clk) w_q <= w_rom[WAW'(fold * 9 + ky * 3 + kx)];

  // control delay line next to the data. ctl[0] lines up with rd_data and w_q,
  // ctl[DOT_LAT] with the dot products. c2 and c3 carry it through stages 2 and 3,
  // valid only on a fold's last tap
  typedef struct packed {
    logic          v;
    logic          first;   // first tap of a fold, restart the sum
    logic          last;    // last tap of a fold, the sum is done
    logic [FW-1:0] fold;
    logic [XW-1:0] x;
    logic [YW-1:0] y;
  } ctl_t;

  ctl_t ctl [DOT_LAT+1];
  ctl_t ca, c2, c3;

  always_ff @(posedge clk) begin
    ctl[0].v     <= rst_n && busy;
    ctl[0].first <= (ky == 2'd0) && (kx == 2'd0);
    ctl[0].last  <= wrap_ky;
    ctl[0].fold  <= fold;
    ctl[0].x     <= ox;
    ctl[0].y     <= oy;
    for (int i = 1; i <= DOT_LAT; i++) begin
      ctl[i]   <= ctl[i-1];
      ctl[i].v <= rst_n && ctl[i-1].v;
    end
    c2   <= ca;
    c2.v <= rst_n && ca.v && ca.last;
    c3   <= c2;
    c3.v <= rst_n && c2.v;
  end

  assign ca = ctl[DOT_LAT];

  // one lane per output channel of the current fold
  logic [PE*ACT_W-1:0] q3;   // activations of the fold in c3

  for (genvar p = 0; p < PE; p++) begin : g_pe
    acc_t                   dot, acc;
    logic [N_THR*ACC_W-1:0] thr;

    dot_product #(
      .SIMD(IC), .IN_BITS(IN_BITS), .IN_SIGNED(IN_SIGNED)
    ) u_dot (
      .clk,
      .act(rd_data),
      .wgt(w_q[p*IC*WGT_W +: IC*WGT_W]),
      .sum(dot)
    );

    // stage 1: sum the 9 taps
    always_ff @(posedge clk)
      if (ca.v) acc <= (ca.first ? acc_t'(0) : acc) + dot;

    // stage 2: acc holds the finished sum while c2 is valid. thresholds are lut
    // logic indexed by fold (a pe*15*20 bit rom word won't infer)
    always_comb
      for (int k = 0; k < N_THR; k++)
        thr[k*ACC_W +: ACC_W] = t_rom[(c2.fold*PE + p)*N_THR + k];

    threshold_unit u_thr (.clk, .acc, .thr, .q(q3[p*ACT_W +: ACT_W]));
  end

  // stage 3: collect each fold's channels, the pixel is ready after the last fold
  always_ff @(posedge clk) begin
    out_valid <= rst_n && c3.v && (c3.fold == FW'(FOLDS-1));
    done      <= rst_n && out_valid && (out_x == XW'(OUT_W-1)) && (out_y == YW'(OUT_H-1));
    if (c3.v) begin
      out_data[c3.fold*PE*ACT_W +: PE*ACT_W] <= q3;
      out_x <= c3.x;
      out_y <= c3.y;
    end
  end

endmodule
