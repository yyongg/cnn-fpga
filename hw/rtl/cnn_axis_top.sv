// AXI-Stream wrapper around cnn_core, meant to sit behind an AXI DMA.
//
// In  (s_axis, 8-bit):  784 signed 8-bit pixels of one quantized image in
//                       raster order. When the 784th byte arrives the
//                       network starts. A TLAST before the 784th byte drops
//                       the partial image (resynchronizes the stream).
// Out (m_axis, 32-bit): 11 words per image: scores[0..9] (sign-extended),
//                       then the predicted digit. TLAST is set on word 11.
//
// One image is processed at a time; s_axis_tready is low while the network
// runs and while the results are being sent.
module cnn_axis_top
  import cnn_pkg::*;
#(
  parameter string MEM_DIR = ""
) (
  input  logic        aclk,
  input  logic        aresetn,

  input  logic [7:0]  s_axis_tdata,
  input  logic        s_axis_tvalid,
  output logic        s_axis_tready,
  input  logic        s_axis_tlast,

  output logic [31:0] m_axis_tdata,
  output logic        m_axis_tvalid,
  input  logic        m_axis_tready,
  output logic        m_axis_tlast
);

  localparam int NPIX  = 784;
  localparam int NOUT  = 11;

  typedef enum logic [1:0] {LOAD, RUN, SEND} state_t;
  state_t state;

  logic [9:0] pix_cnt;
  logic [3:0] out_idx;

  logic       img_we;
  logic       core_start, core_busy, core_done;
  acc_t       scores [10];
  logic [3:0] pred;

  wire in_hs  = s_axis_tvalid && s_axis_tready;
  wire out_hs = m_axis_tvalid && m_axis_tready;

  assign s_axis_tready = (state == LOAD);
  assign img_we        = in_hs;

  cnn_core #(.MEM_DIR(MEM_DIR)) u_core (
    .clk(aclk), .rst_n(aresetn),
    .img_we, .img_waddr(pix_cnt), .img_wdata(s_axis_tdata),
    .start(core_start), .busy(core_busy), .done(core_done),
    .scores, .pred
  );

  always_ff @(posedge aclk) begin
    core_start <= 1'b0;
    if (!aresetn) begin
      state   <= LOAD;
      pix_cnt <= '0;
      out_idx <= '0;
    end else begin
      case (state)
        LOAD: if (in_hs) begin
          if (pix_cnt == 10'(NPIX-1)) begin
            pix_cnt    <= '0;
            core_start <= 1'b1;
            state      <= RUN;
          end else if (s_axis_tlast) begin
            pix_cnt <= '0;                 // short frame: drop it
          end else begin
            pix_cnt <= pix_cnt + 1'b1;
          end
        end
        RUN: if (core_done) begin
          out_idx <= '0;
          state   <= SEND;
        end
        SEND: if (out_hs) begin
          if (out_idx == 4'(NOUT-1)) state <= LOAD;
          else                       out_idx <= out_idx + 1'b1;
        end
        default: state <= LOAD;
      endcase
    end
  end

  assign m_axis_tvalid = (state == SEND);
  assign m_axis_tlast  = (state == SEND) && (out_idx == 4'(NOUT-1));
  assign m_axis_tdata  = (out_idx < 4'd10) ? 32'(signed'(scores[out_idx])) : {28'd0, pred};

endmodule
