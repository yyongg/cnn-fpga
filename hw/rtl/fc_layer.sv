// fully connected layer (npix pixels x c channels to ncls classes) plus argmax
//
// loop order: class j, pixel p. each cycle does a c wide dot product of one pooled
// pixel with class j's weights, so it takes ncls * npix cycles (160 here)
//
// w_file: ncls*npix words of c*4 bits. word j*npix + p holds class j, pixel p,
// channel c at bits [c*4 +: 4] (pytorch w[j, c*npix + p], flatten order is c, y, x)
//
// scores are integer logits (float logits / a positive scale), so pred is their
// argmax, ties going to the lowest index like torch
module fc_layer
  import cnn_pkg::*;
#(
  parameter int    NPIX   = 16,
  parameter int    C      = 32,
  parameter int    NCLS   = 10,
  parameter string W_FILE = ""
) (
  input  logic                    clk,
  input  logic                    rst_n,
  input  logic                    start,
  output logic                    busy,
  output logic                    done,
  output logic [$clog2(NPIX)-1:0] rd_addr,
  input  logic [C*ACT_W-1:0]      rd_data,
  output acc_t                    scores [NCLS],
  output logic [3:0]              pred
);

  localparam int PW  = $clog2(NPIX);
  localparam int JW  = $clog2(NCLS);
  localparam int WAW = $clog2(NCLS*NPIX);

  logic [C*WGT_W-1:0] w_rom [NCLS*NPIX];
  initial $readmemh(W_FILE, w_rom);

  // stage 0: loop counters
  logic [JW-1:0] j;
  logic [PW-1:0] p;

  wire wrap_p = (p == PW'(NPIX-1));
  wire wrap_j = wrap_p && (j == JW'(NCLS-1));

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      busy <= 1'b0;
    end else if (!busy) begin
      if (start) begin
        busy <= 1'b1;
        j <= '0;
        p <= '0;
      end
    end else begin
      p <= wrap_p ? '0 : p + 1'b1;
      if (wrap_p) j    <= wrap_j ? '0 : j + 1'b1;
      if (wrap_j) busy <= 1'b0;
    end
  end

  assign rd_addr = p;

  logic [C*WGT_W-1:0] w_q;
  always_ff @(posedge clk) w_q <= w_rom[WAW'(j * NPIX + p)];

  // control delay line, ctl[DOT_LAT] lines up with the dot product
  typedef struct packed {
    logic          v;
    logic          first;   // first pixel of a class, restart the sum
    logic          last;    // last pixel of a class, the score is done
    logic [JW-1:0] j;
  } ctl_t;

  ctl_t ctl [DOT_LAT+1];
  ctl_t ca;

  always_ff @(posedge clk) begin
    ctl[0].v     <= rst_n && busy;
    ctl[0].first <= (p == '0);
    ctl[0].last  <= wrap_p;
    ctl[0].j     <= j;
    for (int i = 1; i <= DOT_LAT; i++) begin
      ctl[i]   <= ctl[i-1];
      ctl[i].v <= rst_n && ctl[i-1].v;
    end
  end

  assign ca = ctl[DOT_LAT];

  acc_t dot, acc, best;

  dot_product #(.SIMD(C), .IN_BITS(ACT_W), .IN_SIGNED(1'b0)) u_dot (
    .clk,
    .act(rd_data),
    .wgt(w_q),
    .sum(dot)
  );

  // stage 1 sums a class's pixels in acc. stage 2 (sv) is the cycle after the last
  // pixel, when acc holds the finished score of class sj
  logic          sv;
  logic [JW-1:0] sj;

  always_ff @(posedge clk) begin
    if (ca.v) acc <= (ca.first ? acc_t'(0) : acc) + dot;
    sv   <= rst_n && ca.v && ca.last;
    sj   <= ca.j;
    done <= rst_n && sv && (sj == JW'(NCLS-1));
    if (sv) begin
      scores[sj] <= acc;
      if (sj == '0 || acc > best) begin
        best <= acc;
        pred <= 4'(sj);
      end
    end
  end

endmodule
