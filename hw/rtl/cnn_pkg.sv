// shared widths and types
//
// data layouts (export_hw.py writes the .mem files the same way):
//   feature map: one ram word per pixel at address y*w + x, with all channels packed.
//                channel c is unsigned 4 bit at bits [4c+3:4c]
//   input image: one signed 8 bit value per pixel at address y*28 + x
//   accumulators and thresholds: signed acc_w bit integers
package cnn_pkg;

  localparam int ACC_W   = 20;  // largest |acc| is about 54k (fc layer), so 20 bits has room
  localparam int ACT_W   = 4;   // activation bits, unsigned 0 to 15
  localparam int WGT_W   = 4;   // weight bits, signed -7 to 7
  localparam int N_THR   = 15;  // thresholds per output channel (2^act_w - 1)
  localparam int DOT_LAT = 3;   // dot_product latency in cycles

  typedef logic signed [ACC_W-1:0] acc_t;

endpackage
