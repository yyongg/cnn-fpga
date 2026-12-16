// axi stream wrapper around cnn_core, meant to sit behind an axi dma
//
// in  (s_axis, 8 bit):  784 signed pixels of one image in raster order. the network
//                       starts on the 784th byte. an early tlast drops the partial image
// out (m_axis, 32 bit): 13 words per image, tlast on the last one
//                         0..9  scores (sign extended)
//                         10    predicted digit
//                         11    run cycles: network start to done
//                         12    stream cycles: first input byte to done (includes dma time)
//
// one image at a time: s_axis_tready is low while running and sending results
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

  localparam int NPIX = 784;
  localparam int NOUT = 13;

  typedef enum logic [1:0] {LOAD, RUN, SEND} state_t;
  state_t state;

  logic [9:0]  pix_cnt;
  logic [3:0]  out_idx;
  logic [31:0] run_cycles, stream_cycles;

  logic       core_start, core_done;
  acc_t       scores [10];
  logic [3:0] pred;

  wire in_hs  = s_axis_tvalid && s_axis_tready;
  wire out_hs = m_axis_tvalid && m_axis_tready;

  assign s_axis_tready = (state == LOAD);

  cnn_core #(.MEM_DIR(MEM_DIR)) u_core (
    .clk(aclk), .rst_n(aresetn),
    .img_we(in_hs), .img_waddr(pix_cnt), .img_wdata(s_axis_tdata),
    .start(core_start), .busy(), .done(core_done),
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
            pix_cnt <= '0;   // short frame, drop it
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

  // cycle counters, held once the results are ready
  //   run_cycles:    cleared on the last pixel, counts in RUN until core_done
  //   stream_cycles: 1 on the first pixel, counts until core_done
  always_ff @(posedge aclk) begin
    if (!aresetn) begin
      run_cycles    <= '0;
      stream_cycles <= '0;
    end else begin
      if (state == LOAD && in_hs && pix_cnt == 10'(NPIX-1)) run_cycles <= '0;
      else if (state == RUN && !core_done)                  run_cycles <= run_cycles + 1'b1;

      if (state == LOAD && in_hs && pix_cnt == '0)                   stream_cycles <= 32'd1;
      else if ((state == LOAD && pix_cnt != '0) || (state == RUN && !core_done))
        stream_cycles <= stream_cycles + 1'b1;
    end
  end

  assign m_axis_tvalid = (state == SEND);
  assign m_axis_tlast  = (state == SEND) && (out_idx == 4'(NOUT-1));
  always_comb begin
    case (out_idx)
      4'd10:   m_axis_tdata = {28'd0, pred};
      4'd11:   m_axis_tdata = run_cycles;
      4'd12:   m_axis_tdata = stream_cycles;
      default: m_axis_tdata = 32'(signed'(scores[out_idx]));
    endcase
  end

endmodule
