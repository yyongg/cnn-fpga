// End-to-end test of the AXI-Stream top: streams each test image in with
// random gaps on TVALID, reads the 11 result words with random TREADY
// back-pressure, and checks them (and TLAST) against the integer model.
`timescale 1ns / 1ps

module tb_cnn_axis_top;
  import cnn_cfg_pkg::*;

  parameter string MEM_DIR = "../mem/";

  logic aclk = 1'b0;
  logic aresetn = 1'b0;
  always #5 aclk = ~aclk;

  logic [7:0]  s_tdata;
  logic        s_tvalid = 1'b0, s_tready, s_tlast = 1'b0;
  logic [31:0] m_tdata;
  logic        m_tvalid, m_tready = 1'b0, m_tlast;

  cnn_axis_top #(.MEM_DIR(MEM_DIR)) dut (
    .aclk, .aresetn,
    .s_axis_tdata(s_tdata), .s_axis_tvalid(s_tvalid), .s_axis_tready(s_tready), .s_axis_tlast(s_tlast),
    .m_axis_tdata(m_tdata), .m_axis_tvalid(m_tvalid), .m_axis_tready(m_tready), .m_axis_tlast(m_tlast)
  );

  logic [7:0]  img     [784];
  logic [31:0] exp_out [11];
  int errors = 0;

  task automatic send_image();
    for (int a = 0; a < 784; a++) begin
      while ($urandom_range(3) == 0) begin   // random idle cycles
        s_tvalid <= 1'b0;
        @(posedge aclk);
      end
      s_tvalid <= 1'b1;
      s_tdata  <= img[a];
      s_tlast  <= (a == 783);
      do @(posedge aclk); while (!s_tready);
    end
    s_tvalid <= 1'b0;
    s_tlast  <= 1'b0;
  endtask

  task automatic receive_and_check(int n);
    int k = 0;
    while (k < 11) begin
      m_tready <= ($urandom_range(2) != 0);
      @(posedge aclk);
      if (m_tvalid && m_tready) begin
        if (m_tdata !== exp_out[k]) begin
          $display("  image %0d word %0d: got %h expected %h", n, k, m_tdata, exp_out[k]);
          errors++;
        end
        if (m_tlast !== (k == 10)) begin
          $display("  image %0d word %0d: bad TLAST", n, k);
          errors++;
        end
        k++;
      end
    end
    m_tready <= 1'b0;
  endtask

  initial begin
    repeat (5) @(posedge aclk);
    aresetn <= 1'b1;

    for (int n = 0; n < NUM_TV; n++) begin
      automatic string base = $sformatf("%stv/img%0d_", MEM_DIR, n);
      automatic int err0 = errors;
      $readmemh({base, "in.mem"},  img);
      $readmemh({base, "out.mem"}, exp_out);
      send_image();
      receive_and_check(n);
      $display("image %0d: %s", n, (errors == err0) ? "OK" : "MISMATCH");
    end

    if (errors == 0) $display("PASS: AXI-Stream results match for all %0d images", NUM_TV);
    else             $display("FAIL: %0d mismatches", errors);
    $finish;
  end

  initial begin
    #50ms;
    $display("FAIL: timeout");
    $finish;
  end

endmodule
