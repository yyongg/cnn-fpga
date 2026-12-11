// Fully connected layer (NPIX pixels x C channels -> NCLS classes) + argmax.
//
// Loop order: for class j, for pixel p. Each cycle reads one pooled pixel
// (C channels packed) and does a C-wide dot product with the weights of class
// j for that pixel. Cycles: NCLS * NPIX (160 for this network).
//
// W_FILE: NCLS*NPIX words of C*4 bits; word j*NPIX + p holds the weight for
// class j, channel c, pixel p at bits [c*4 +: 4]. This equals the PyTorch
// weight W[j, c*NPIX + p] because nn.Flatten orders features as (c, y, x).
//
// scores[j] is the integer logit (the float logit divided by a positive
// scale), so pred = argmax(scores); ties go to the lowest index like torch.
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

  // ---------------------------------------------------------- stage 0
  logic [JW-1:0] j;
  logic [PW-1:0] p;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      busy <= 1'b0;
    end else if (!busy) begin
      if (start) begin
        busy <= 1'b1;
        j <= '0;
        p <= '0;
      end
    end else if (p != PW'(NPIX-1)) begin
      p <= p + 1'b1;
    end else begin
      p <= '0;
      if (j != JW'(NCLS-1)) j <= j + 1'b1;
      else                  busy <= 1'b0;
    end
  end

  assign rd_addr = p;

  logic [C*WGT_W-1:0] w_q;
  always_ff @(posedge clk) w_q <= w_rom[WAW'(j * NPIX + p)];

  // ---------------------------------------------------------- stage 1
  // Control delay line, aligned with the dot product DOT_LAT cycles later.
  logic          v_d     [DOT_LAT+1];
  logic          first_d [DOT_LAT+1];
  logic          last_d  [DOT_LAT+1];
  logic [JW-1:0] j_d     [DOT_LAT+1];

  always_ff @(posedge clk) begin
    v_d[0]     <= rst_n && busy;
    first_d[0] <= (p == '0);
    last_d[0]  <= (p == PW'(NPIX-1));
    j_d[0]     <= j;
    for (int i = 1; i <= DOT_LAT; i++) begin
      v_d[i]     <= rst_n && v_d[i-1];
      first_d[i] <= first_d[i-1];
      last_d[i]  <= last_d[i-1];
      j_d[i]     <= j_d[i-1];
    end
  end

  wire           va     = v_d[DOT_LAT];
  wire           firsta = first_d[DOT_LAT];
  wire           lasta  = last_d[DOT_LAT];
  wire [JW-1:0]  ja     = j_d[DOT_LAT];

  acc_t dot, acc, total;

  dot_product #(.SIMD(C), .IN_BITS(ACT_W), .IN_SIGNED(1'b0)) u_dot (
    .clk,
    .act(rd_data),
    .wgt(w_q),
    .sum(dot)
  );

  assign total = (firsta ? acc_t'(0) : acc) + dot;

  // ---------------------------------------------------------- stage 2
  // Store the finished score, then compare it with the best so far.
  logic          sv;
  logic [JW-1:0] sj;
  acc_t          sval, best;

  always_ff @(posedge clk) begin
    sv   <= 1'b0;
    done <= 1'b0;
    if (va) begin
      acc <= total;
      if (lasta) begin
        scores[ja] <= total;
        sv   <= rst_n;
        sj   <= ja;
        sval <= total;
      end
    end
    if (sv) begin
      if (sj == '0 || sval > best) begin
        best <= sval;
        pred <= 4'(sj);
      end
      if (sj == JW'(NCLS-1)) done <= rst_n;
    end
  end

endmodule
