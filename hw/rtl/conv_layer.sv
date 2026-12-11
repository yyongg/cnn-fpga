// 3x3 valid convolution + folded BatchNorm/quantized ReLU (thresholds).
//
// Reads its input feature map from a RAM (one word per pixel, all IC channels
// packed) and emits one packed output pixel (all OC channels) at a time in
// raster order on the out_* port.
//
// Loop order: for oy, for ox, for fold in 0..OC/PE-1, for ky, for kx.
// Each cycle reads one input pixel (all IC channels at once = SIMD) and
// multiplies it with the weights of PE output channels in parallel.
// Cycles per image: OUT_H * OUT_W * (OC/PE) * 9.
//
// Pipeline:
//   stage 0: counters -> RAM address, weight-ROM address
//   stage 1: RAM data + weights valid -> dot products (DOT_LAT cycles) -> accumulate
//   stage 2: register the finished sums of a fold
//   stage 3: compare with the thresholds (registered), popcount -> 4-bit outputs
//   stage 4: merge into out_buf; out_valid with the complete pixel
//
// Memory files (written by cnn-trainer/src/export_hw.py):
//   W_FILE: OC/PE*9 words of PE*IC*4 bits; word fold*9 + ky*3 + kx holds the
//           weight of output channel fold*PE+p, input channel i at bits
//           [(p*IC + i)*4 +: 4].
//   T_FILE: OC*15 signed ACC_W-bit values; entry oc*15 + k is threshold k of
//           output channel oc (ascending in k).
module conv_layer
  import cnn_pkg::*;
#(
  parameter int    IN_W      = 28,
  parameter int    IN_H      = 28,
  parameter int    IC        = 1,
  parameter int    OC        = 16,
  parameter int    PE        = 16,   // output channels computed in parallel; must divide OC
  parameter int    IN_BITS   = 4,
  parameter bit    IN_SIGNED = 0,
  parameter string W_FILE    = "",
  parameter string T_FILE    = ""
) (
  input  logic                         clk,
  input  logic                         rst_n,
  input  logic                         start,     // pulse; ignored while busy
  output logic                         busy,
  output logic                         done,      // pulse after the last pixel
  // read port of the input feature-map RAM (1-cycle read latency)
  output logic [$clog2(IN_W*IN_H)-1:0] rd_addr,
  input  logic [IC*IN_BITS-1:0]        rd_data,
  // output pixels, raster order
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
  localparam int T_WIDTH = PE*N_THR*ACC_W;

  initial begin
    if (OC % PE != 0) $fatal(1, "conv_layer: PE (%0d) must divide OC (%0d)", PE, OC);
  end

  // ---------------------------------------------------------------- ROMs
  logic [W_WIDTH-1:0] w_rom [W_DEPTH];
  acc_t               t_rom [OC*N_THR];

  initial begin
    $readmemh(W_FILE, w_rom);
    $readmemh(T_FILE, t_rom);
  end

  // ---------------------------------------------------------- stage 0
  logic [YW-1:0] oy;
  logic [XW-1:0] ox;
  logic [FW-1:0] fold;
  logic [1:0]    ky, kx;

  wire last_kx   = (kx == 2'd2);
  wire last_tap  = last_kx && (ky == 2'd2);
  wire last_fold = (fold == FW'(FOLDS-1));
  wire last_x    = (ox == XW'(OUT_W-1));
  wire last_y    = (oy == YW'(OUT_H-1));

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      busy <= 1'b0;
    end else if (!busy) begin
      if (start) begin
        busy <= 1'b1;
        oy <= '0; ox <= '0; fold <= '0; ky <= '0; kx <= '0;
      end
    end else begin
      if (!last_kx) begin
        kx <= kx + 1'b1;
      end else begin
        kx <= '0;
        if (!last_tap) begin
          ky <= ky + 1'b1;
        end else begin
          ky <= '0;
          if (!last_fold) begin
            fold <= fold + 1'b1;
          end else begin
            fold <= '0;
            if (!last_x) begin
              ox <= ox + 1'b1;
            end else begin
              ox <= '0;
              if (!last_y) oy <= oy + 1'b1;
              else         busy <= 1'b0;
            end
          end
        end
      end
    end
  end

  assign rd_addr = AW'((oy + ky) * IN_W + (ox + kx));

  wire [WAW-1:0] w_addr = WAW'(fold * 9 + ky * 3 + kx);
  logic [W_WIDTH-1:0] w_q;
  always_ff @(posedge clk) w_q <= w_rom[w_addr];

  // ---------------------------------------------------------- stage 1
  // Control travels down a delay line so that it lines up with the dot
  // products, which arrive DOT_LAT cycles after rd_data / w_q.
  typedef struct packed {
    logic          v;
    logic          first;   // first tap of a fold: restart the accumulator
    logic          last;    // last tap of a fold: sum is complete
    logic [FW-1:0] fold;
    logic [XW-1:0] x;
    logic [YW-1:0] y;
  } ctl_t;

  ctl_t ctl [DOT_LAT+1];    // ctl[0] aligned with rd_data, ctl[DOT_LAT] with dot

  always_ff @(posedge clk) begin
    ctl[0].v     <= rst_n && busy;
    ctl[0].first <= (ky == 2'd0) && (kx == 2'd0);
    ctl[0].last  <= last_tap;
    ctl[0].fold  <= fold;
    ctl[0].x     <= ox;
    ctl[0].y     <= oy;
    for (int i = 1; i <= DOT_LAT; i++) begin
      ctl[i]   <= ctl[i-1];
      ctl[i].v <= rst_n && ctl[i-1].v;
    end
  end

  ctl_t ca;
  assign ca = ctl[DOT_LAT];

  acc_t dot   [PE];
  acc_t acc   [PE];
  acc_t total [PE];

  for (genvar p = 0; p < PE; p++) begin : g_pe
    dot_product #(
      .SIMD(IC), .IN_BITS(IN_BITS), .IN_SIGNED(IN_SIGNED)
    ) u_dot (
      .clk,
      .act(rd_data),
      .wgt(w_q[p*IC*WGT_W +: IC*WGT_W]),
      .sum(dot[p])
    );

    assign total[p] = (ca.first ? acc_t'(0) : acc[p]) + dot[p];

    always_ff @(posedge clk)
      if (ca.v) acc[p] <= total[p];
  end

  // ---------------------------------------------------------- stage 2
  // Register the finished sums of this fold.
  logic          v2;
  logic [FW-1:0] fold2;
  logic [XW-1:0] x2;
  logic [YW-1:0] y2;
  acc_t          sum2 [PE];

  always_ff @(posedge clk) begin
    v2 <= rst_n && ca.v && ca.last;
    if (ca.v && ca.last) begin
      fold2 <= ca.fold;
      x2    <= ca.x;
      y2    <= ca.y;
      for (int p = 0; p < PE; p++) sum2[p] <= total[p];
    end
  end

  // ---------------------------------------------------------- stage 3
  // Thresholds of the PE channels in this fold. The table is small (OC*15
  // entries) and read as LUT logic indexed by fold2; a wide per-fold ROM word
  // (PE*15*20 bits) is not something Vivado can infer as a ROM.
  logic [T_WIDTH-1:0]  t_q;
  logic [PE*ACT_W-1:0] q3;     // valid with v3 (threshold_unit registers its compares)
  logic                v3;
  logic [FW-1:0]       fold3;
  logic [XW-1:0]       x3;
  logic [YW-1:0]       y3;

  always_comb
    for (int p = 0; p < PE; p++)
      for (int k = 0; k < N_THR; k++)
        t_q[(p*N_THR + k)*ACC_W +: ACC_W] = t_rom[(fold2*PE + p)*N_THR + k];

  for (genvar p = 0; p < PE; p++) begin : g_thr
    threshold_unit u_thr (
      .clk,
      .acc(sum2[p]),
      .thr(t_q[p*N_THR*ACC_W +: N_THR*ACC_W]),
      .q  (q3[p*ACT_W +: ACT_W])
    );
  end

  always_ff @(posedge clk) begin
    v3    <= rst_n && v2;
    fold3 <= fold2;
    x3    <= x2;
    y3    <= y2;
  end

  // ---------------------------------------------------------- stage 4
  // Collect PE channels per fold until the pixel is complete.
  logic [OC*ACT_W-1:0] out_buf, next_buf;

  always_comb begin
    next_buf = out_buf;
    next_buf[fold3*PE*ACT_W +: PE*ACT_W] = q3;
  end

  always_ff @(posedge clk) begin
    out_valid <= 1'b0;
    done      <= 1'b0;
    if (rst_n) begin
      if (v3) begin
        out_buf <= next_buf;
        if (fold3 == FW'(FOLDS-1)) begin
          out_valid <= 1'b1;
          out_data  <= next_buf;
          out_x     <= x3;
          out_y     <= y3;
        end
      end
      done <= out_valid && (out_x == XW'(OUT_W-1)) && (out_y == YW'(OUT_H-1));
    end
  end

endmodule
