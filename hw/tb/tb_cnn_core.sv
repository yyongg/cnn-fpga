// Runs cnn_core on the exported test vectors and checks every layer's RAM
// contents and the final scores/prediction against the Python integer model.
`timescale 1ns / 1ps

module tb_cnn_core;
  import cnn_pkg::*;
  import cnn_cfg_pkg::*;

  parameter string MEM_DIR = "../mem/";

  logic clk = 1'b0;
  logic rst_n = 1'b0;
  always #5 clk = ~clk;   // 100 MHz

  logic       img_we = 1'b0;
  logic [9:0] img_waddr;
  logic [7:0] img_wdata;
  logic       start = 1'b0;
  logic       busy, done;
  acc_t       scores [10];
  logic [3:0] pred;

  cnn_core #(.MEM_DIR(MEM_DIR)) dut (
    .clk, .rst_n, .img_we, .img_waddr, .img_wdata,
    .start, .busy, .done, .scores, .pred
  );

  logic [7:0]   img    [784];
  logic [63:0]  exp_l1 [676];
  logic [63:0]  exp_l2 [144];
  logic [127:0] exp_l3 [100];
  logic [127:0] exp_l4 [16];
  logic [31:0]  exp_out[11];

  int errors = 0;

  // Compare a DUT RAM with expected words; print the first few mismatches.
  `define CHECK_RAM(NAME, RAM, EXP, N) \
    begin \
      automatic int bad = 0; \
      for (int a = 0; a < N; a++) \
        if (RAM[a] !== EXP[a]) begin \
          if (bad < 3) $display("  %s[%0d]: got %h expected %h", NAME, a, RAM[a], EXP[a]); \
          bad++; \
        end \
      if (bad) $display("  %s: %0d / %0d words wrong", NAME, bad, N); \
      errors += bad; \
    end

  initial begin
    int cycles;
    repeat (5) @(posedge clk);
    rst_n <= 1'b1;
    @(posedge clk);

    for (int n = 0; n < NUM_TV; n++) begin
      automatic string base = $sformatf("%stv/img%0d_", MEM_DIR, n);
      $readmemh({base, "in.mem"},  img);
      $readmemh({base, "l1.mem"},  exp_l1);
      $readmemh({base, "l2.mem"},  exp_l2);
      $readmemh({base, "l3.mem"},  exp_l3);
      $readmemh({base, "l4.mem"},  exp_l4);
      $readmemh({base, "out.mem"}, exp_out);

      // load the image through the write port
      for (int a = 0; a < 784; a++) begin
        img_we    <= 1'b1;
        img_waddr <= 10'(a);
        img_wdata <= img[a];
        @(posedge clk);
      end
      img_we <= 1'b0;

      start <= 1'b1;
      @(posedge clk);
      start <= 1'b0;
      cycles = 1;
      while (!done) begin
        @(posedge clk);
        cycles++;
      end

      begin
        automatic int err0 = errors;
        `CHECK_RAM("conv1", dut.u_ram1.mem, exp_l1, 676)
        `CHECK_RAM("pool1", dut.u_ram2.mem, exp_l2, 144)
        `CHECK_RAM("conv3", dut.u_ram3.mem, exp_l3, 100)
        `CHECK_RAM("pool2", dut.u_ram4.mem, exp_l4, 16)
        for (int j = 0; j < 10; j++)
          if (32'(scores[j]) !== exp_out[j]) begin
            $display("  score[%0d]: got %0d expected %0d", j, scores[j], $signed(exp_out[j]));
            errors++;
          end
        if (pred !== exp_out[10][3:0]) begin
          $display("  pred: got %0d expected %0d", pred, exp_out[10]);
          errors++;
        end
        $display("image %0d: pred %0d (expected %0d), %0d cycles  %s",
                 n, pred, exp_out[10], cycles, (errors == err0) ? "OK" : "MISMATCH");
      end
    end

    if (errors == 0) $display("PASS: all %0d images match the integer model", NUM_TV);
    else             $display("FAIL: %0d mismatches", errors);
    $finish;
  end

  initial begin
    #50ms;
    $display("FAIL: timeout");
    $finish;
  end

endmodule
