// simple dual port ram: one write port, one read port, one clock
// the read is registered (data comes one cycle after the address) so vivado
// can map it to block ram
module ram_sdp #(
  parameter int WIDTH = 64,
  parameter int DEPTH = 676
) (
  input  logic                     clk,
  input  logic                     we,
  input  logic [$clog2(DEPTH)-1:0] waddr,
  input  logic [WIDTH-1:0]         wdata,
  input  logic [$clog2(DEPTH)-1:0] raddr,
  output logic [WIDTH-1:0]         rdata
);

  logic [WIDTH-1:0] mem [DEPTH];

  always_ff @(posedge clk) begin
    if (we) mem[waddr] <= wdata;
    rdata <= mem[raddr];
  end

endmodule
