// Whole network: feature-map RAMs, four conv layers, two pooling units, the
// FC layer and a sequencer that runs the layers one after another.
//
//   ram0 (28x28 x  8b) -> conv1 ------------------> ram1 (26x26 x 16ch)
//   ram1               -> conv2 -> maxpool -------> ram2 (12x12 x 16ch)
//   ram2               -> conv3 ------------------> ram3 (10x10 x 32ch)
//   ram3               -> conv4 -> maxpool -------> ram4 ( 4x4  x 32ch)
//   ram4               -> fc    -> scores[10], pred
//
// Load the quantized image through img_we/img_waddr/img_wdata, pulse start,
// wait for done. scores and pred stay valid until the next run finishes.
module cnn_core
  import cnn_pkg::*;
  import cnn_cfg_pkg::*;
#(
  parameter string MEM_DIR  = "",   // prefix for the .mem files, e.g. "../mem/"
  parameter int    PE_CONV1 = cnn_cfg_pkg::PE_CONV1,
  parameter int    PE_CONV2 = cnn_cfg_pkg::PE_CONV2,
  parameter int    PE_CONV3 = cnn_cfg_pkg::PE_CONV3,
  parameter int    PE_CONV4 = cnn_cfg_pkg::PE_CONV4
) (
  input  logic       clk,
  input  logic       rst_n,
  // input image (signed 8-bit, address y*28 + x)
  input  logic       img_we,
  input  logic [9:0] img_waddr,
  input  logic [7:0] img_wdata,
  // control
  input  logic       start,
  output logic       busy,
  output logic       done,
  // results
  output acc_t       scores [10],
  output logic [3:0] pred
);

  // ------------------------------------------------------------ RAMs
  logic [9:0]   r0_raddr;  logic [7:0]   r0_rdata;
  logic         r1_we;     logic [9:0]   r1_waddr, r1_raddr;  logic [63:0]  r1_wdata, r1_rdata;
  logic         r2_we;     logic [7:0]   r2_waddr, r2_raddr;  logic [63:0]  r2_wdata, r2_rdata;
  logic         r3_we;     logic [6:0]   r3_waddr, r3_raddr;  logic [127:0] r3_wdata, r3_rdata;
  logic         r4_we;     logic [3:0]   r4_waddr, r4_raddr;  logic [127:0] r4_wdata, r4_rdata;

  ram_sdp #(.WIDTH(8),   .DEPTH(784)) u_ram0 (.clk, .we(img_we), .waddr(img_waddr), .wdata(img_wdata), .raddr(r0_raddr), .rdata(r0_rdata));
  ram_sdp #(.WIDTH(64),  .DEPTH(676)) u_ram1 (.clk, .we(r1_we),  .waddr(r1_waddr),  .wdata(r1_wdata),  .raddr(r1_raddr), .rdata(r1_rdata));
  ram_sdp #(.WIDTH(64),  .DEPTH(144)) u_ram2 (.clk, .we(r2_we),  .waddr(r2_waddr),  .wdata(r2_wdata),  .raddr(r2_raddr), .rdata(r2_rdata));
  ram_sdp #(.WIDTH(128), .DEPTH(100)) u_ram3 (.clk, .we(r3_we),  .waddr(r3_waddr),  .wdata(r3_wdata),  .raddr(r3_raddr), .rdata(r3_rdata));
  ram_sdp #(.WIDTH(128), .DEPTH(16))  u_ram4 (.clk, .we(r4_we),  .waddr(r4_waddr),  .wdata(r4_wdata),  .raddr(r4_raddr), .rdata(r4_rdata));

  // ------------------------------------------------------------ layers
  logic start1, start2, start3, start4, start5;
  logic done1,  done2,  done3,  done4,  done5;
  logic busy1,  busy2,  busy3,  busy4,  busy5;

  // conv1: 1x28x28 (int8) -> 16x26x26
  logic c1_v; logic [4:0] c1_x, c1_y; logic [63:0] c1_d;
  conv_layer #(
    .IN_W(28), .IN_H(28), .IC(1), .OC(16), .PE(PE_CONV1), .IN_BITS(8), .IN_SIGNED(1'b1),
    .W_FILE({MEM_DIR, "conv1_w.mem"}), .T_FILE({MEM_DIR, "conv1_t.mem"})
  ) u_conv1 (
    .clk, .rst_n, .start(start1), .busy(busy1), .done(done1),
    .rd_addr(r0_raddr), .rd_data(r0_rdata),
    .out_valid(c1_v), .out_x(c1_x), .out_y(c1_y), .out_data(c1_d)
  );
  assign r1_we    = c1_v;
  assign r1_waddr = 10'(c1_y * 26 + c1_x);
  assign r1_wdata = c1_d;

  // conv2: 16x26x26 -> 16x24x24, then 2x2 max pool -> 16x12x12
  logic c2_v; logic [4:0] c2_x, c2_y; logic [63:0] c2_d;
  conv_layer #(
    .IN_W(26), .IN_H(26), .IC(16), .OC(16), .PE(PE_CONV2), .IN_BITS(4), .IN_SIGNED(1'b0),
    .W_FILE({MEM_DIR, "conv2_w.mem"}), .T_FILE({MEM_DIR, "conv2_t.mem"})
  ) u_conv2 (
    .clk, .rst_n, .start(start2), .busy(busy2), .done(done2),
    .rd_addr(r1_raddr), .rd_data(r1_rdata),
    .out_valid(c2_v), .out_x(c2_x), .out_y(c2_y), .out_data(c2_d)
  );
  maxpool2x2 #(.IN_W(24), .IN_H(24), .C(16)) u_pool1 (
    .clk, .rst_n, .in_valid(c2_v), .in_x(c2_x), .in_y(c2_y), .in_data(c2_d),
    .wr_en(r2_we), .wr_addr(r2_waddr), .wr_data(r2_wdata)
  );

  // conv3: 16x12x12 -> 32x10x10
  logic c3_v; logic [3:0] c3_x, c3_y; logic [127:0] c3_d;
  conv_layer #(
    .IN_W(12), .IN_H(12), .IC(16), .OC(32), .PE(PE_CONV3), .IN_BITS(4), .IN_SIGNED(1'b0),
    .W_FILE({MEM_DIR, "conv3_w.mem"}), .T_FILE({MEM_DIR, "conv3_t.mem"})
  ) u_conv3 (
    .clk, .rst_n, .start(start3), .busy(busy3), .done(done3),
    .rd_addr(r2_raddr), .rd_data(r2_rdata),
    .out_valid(c3_v), .out_x(c3_x), .out_y(c3_y), .out_data(c3_d)
  );
  assign r3_we    = c3_v;
  assign r3_waddr = 7'(c3_y * 10 + c3_x);
  assign r3_wdata = c3_d;

  // conv4: 32x10x10 -> 32x8x8, then 2x2 max pool -> 32x4x4
  logic c4_v; logic [2:0] c4_x, c4_y; logic [127:0] c4_d;
  conv_layer #(
    .IN_W(10), .IN_H(10), .IC(32), .OC(32), .PE(PE_CONV4), .IN_BITS(4), .IN_SIGNED(1'b0),
    .W_FILE({MEM_DIR, "conv4_w.mem"}), .T_FILE({MEM_DIR, "conv4_t.mem"})
  ) u_conv4 (
    .clk, .rst_n, .start(start4), .busy(busy4), .done(done4),
    .rd_addr(r3_raddr), .rd_data(r3_rdata),
    .out_valid(c4_v), .out_x(c4_x), .out_y(c4_y), .out_data(c4_d)
  );
  maxpool2x2 #(.IN_W(8), .IN_H(8), .C(32)) u_pool2 (
    .clk, .rst_n, .in_valid(c4_v), .in_x(c4_x), .in_y(c4_y), .in_data(c4_d),
    .wr_en(r4_we), .wr_addr(r4_waddr), .wr_data(r4_wdata)
  );

  // fc: 32x4x4 -> 10
  fc_layer #(.NPIX(16), .C(32), .NCLS(10), .W_FILE({MEM_DIR, "fc_w.mem"})) u_fc (
    .clk, .rst_n, .start(start5), .busy(busy5), .done(done5),
    .rd_addr(r4_raddr), .rd_data(r4_rdata),
    .scores, .pred
  );

  // ------------------------------------------------------------ sequencer
  typedef enum logic [2:0] {IDLE, L1, L2, L3, L4, FC} state_t;
  state_t state;

  always_ff @(posedge clk) begin
    {start1, start2, start3, start4, start5, done} <= '0;
    if (!rst_n) begin
      state <= IDLE;
    end else begin
      case (state)
        IDLE: if (start) begin state <= L1; start1 <= 1'b1; end
        L1:   if (done1) begin state <= L2; start2 <= 1'b1; end
        L2:   if (done2) begin state <= L3; start3 <= 1'b1; end
        L3:   if (done3) begin state <= L4; start4 <= 1'b1; end
        L4:   if (done4) begin state <= FC; start5 <= 1'b1; end
        FC:   if (done5) begin state <= IDLE; done  <= 1'b1; end
        default: state <= IDLE;
      endcase
    end
  end

  assign busy = (state != IDLE);

endmodule
