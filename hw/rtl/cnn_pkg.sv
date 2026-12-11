// Shared types for the CNN accelerator.
//
// Data formats used throughout the design (the Python export writes the
// .mem files in exactly these layouts):
//   * Feature map: one RAM word per pixel at address y*W + x, all channels
//     packed in the word; channel c occupies bits [4c+3:4c] (unsigned 4-bit).
//   * Input image: one signed 8-bit value per pixel at address y*28 + x.
//   * Accumulators and thresholds: signed ACC_W-bit integers.
package cnn_pkg;

  // Worst-case |accumulator| in this network is about 54k (FC layer), so
  // 20 bits signed leaves plenty of margin.
  localparam int ACC_W  = 20;
  localparam int ACT_W  = 4;   // activation bits (unsigned, 0..15)
  localparam int WGT_W  = 4;   // weight bits (signed, -7..7)
  localparam int N_THR  = 15;  // thresholds per output channel (2^ACT_W - 1)
  localparam int DOT_LAT = 3;  // pipeline latency of dot_product

  typedef logic signed [ACC_W-1:0] acc_t;

endpackage
