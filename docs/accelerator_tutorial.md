# How the CNN accelerator works: a SystemVerilog walk-through

This tutorial follows one handwritten digit from the moment Python sends it to the
FPGA until the FPGA answers "this is a 7". On the way it explains every
SystemVerilog file in [`hw/rtl/`](../hw/rtl/), the CNN ideas behind each one, and
why the hardware is built the way it is.

**What you should know already:** binary numbers and two's complement, logic
gates, what a flip-flop and a clock are, and enough Verilog to recognize
`module`, `input`, `output` and `always`. Everything else is explained when it
first appears.

**How to read it:** Parts 1 to 3 are background: CNNs, quantization and a short
SystemVerilog primer. Part 4 is the main walk-through, in the order the data
moves. If you already know CNNs, skip to [Part 3](#part-3-hardware-ideas-and-a-systemverilog-primer)
or straight to [Part 4](#part-4-following-one-image-through-the-hardware).

## Contents

- [Part 0: The big picture](#part-0-the-big-picture)
- [Part 1: CNN concepts](#part-1-cnn-concepts)
- [Part 2: Quantization, or how to make a CNN integer-only](#part-2-quantization-or-how-to-make-a-cnn-integer-only)
- [Part 3: Hardware ideas and a SystemVerilog primer](#part-3-hardware-ideas-and-a-systemverilog-primer)
- [Part 4: Following one image through the hardware](#part-4-following-one-image-through-the-hardware)
  - [Step 1: Python prepares the image](#step-1-python-prepares-the-image)
  - [Step 2: The Verilog wrapper](#step-2-the-verilog-wrapper-cnn_accelv)
  - [Step 3: Receiving the image over AXI-Stream](#step-3-receiving-the-image-over-axi-stream-cnn_axis_topsv)
  - [Step 4: The core and its memories](#step-4-the-core-and-its-memories-cnn_coresv-ram_sdpsv)
  - [Step 5: The sequencer starts layer 1](#step-5-the-sequencer-starts-layer-1)
  - [Step 6: Inside a convolution layer](#step-6-inside-a-convolution-layer-conv_layersv)
  - [Step 7: Layer 1 in particular](#step-7-layer-1-in-particular-signed-8-bit-input)
  - [Step 8: Layer 2 and max pooling](#step-8-layer-2-and-max-pooling-maxpool2x2sv)
  - [Step 9: Layers 3 and 4, and folding](#step-9-layers-3-and-4-and-folding)
  - [Step 10: The fully connected layer and argmax](#step-10-the-fully-connected-layer-and-argmax-fc_layersv)
  - [Step 11: Sending the answer back](#step-11-sending-the-answer-back)
  - [Step 12: Back in Python](#step-12-back-in-python)
- [Part 5: Where the cycles go](#part-5-where-the-cycles-go)
- [Part 6: Where the numbers come from and how the design is checked](#part-6-where-the-numbers-come-from-and-how-the-design-is-checked)
- [Part 7: Experiments to try](#part-7-experiments-to-try)
- [Glossary](#glossary)

---

## Part 0: The big picture

The PYNQ-Z2 board carries a Zynq-7020 chip. A Zynq is two things in one package:

- the **PS** (processing system): two ARM cores running Linux and Python;
- the **PL** (programmable logic): the FPGA fabric where our accelerator lives.

They share the board's DDR memory. An **AXI DMA** block (a standard Xilinx IP
core, not written by us) copies data between DDR and our accelerator, so the ARM
doesn't have to push every byte itself.

```
        ARM + Python (PS)                          FPGA fabric (PL)
 ┌──────────────────────────┐            ┌──────────────────────────────────────┐
 │ cnn_pynq.py              │            │                                      │
 │  image (28x28 uint8)     │   DDR      │  AXI DMA ──784 bytes──► cnn_accel    │
 │   │ look-up table        │ ◄────────► │          (s_axis, 8-bit)    │        │
 │   ▼                      │            │                             ▼        │
 │  784 int8 values ───────────────────────────────────────►  the CNN          │
 │                          │            │                             │        │
 │  scores, digit, cycles ◄────────────────────── 13 words ◄──────────┘        │
 │                          │            │  AXI DMA ◄──(m_axis, 32-bit)         │
 └──────────────────────────┘            └──────────────────────────────────────┘
```

Inside the accelerator the network runs **layer by layer**. Each layer reads its
input from an on-chip RAM and writes its output into the next RAM:

```
 ram0 ──► conv1 ──────────► ram1 ──► conv2 ──► pool ──► ram2 ──► conv3 ──────────► ram3 ──► conv4 ──► pool ──► ram4 ──► fc ──► scores, digit
 28x28     16 ch             26x26    16 ch             12x12     32 ch             10x10     32 ch             4x4      10 classes
 1 ch                        16 ch                      16 ch                       32 ch                       32 ch
```

The files, in the order this tutorial visits them:

| File | What it is | Where |
|---|---|---|
| [`hw/pynq/cnn_pynq.py`](../hw/pynq/cnn_pynq.py) | Python driver on the ARM | [Step 1](#step-1-python-prepares-the-image), [Step 12](#step-12-back-in-python) |
| [`hw/rtl/cnn_accel.v`](../hw/rtl/cnn_accel.v) | Plain-Verilog top-level wrapper for Vivado | [Step 2](#step-2-the-verilog-wrapper-cnn_accelv) |
| [`hw/rtl/cnn_axis_top.sv`](../hw/rtl/cnn_axis_top.sv) | Receives the image, sends the results (AXI-Stream) | [Step 3](#step-3-receiving-the-image-over-axi-stream-cnn_axis_topsv), [Step 11](#step-11-sending-the-answer-back) |
| [`hw/rtl/cnn_pkg.sv`](../hw/rtl/cnn_pkg.sv) | Shared constants and types | [Part 3](#35-the-shared-package-cnn_pkgsv) |
| [`hw/rtl/cnn_cfg_pkg.sv`](../hw/rtl/cnn_cfg_pkg.sv) | Parallelism settings (generated by Python) | [Part 3](#37-parallelism-knobs-simd-pe-and-folds) |
| [`hw/rtl/cnn_core.sv`](../hw/rtl/cnn_core.sv) | RAMs, layers and the sequencer | [Step 4](#step-4-the-core-and-its-memories-cnn_coresv-ram_sdpsv), [Step 5](#step-5-the-sequencer-starts-layer-1) |
| [`hw/rtl/ram_sdp.sv`](../hw/rtl/ram_sdp.sv) | Block RAM | [Step 4](#step-4-the-core-and-its-memories-cnn_coresv-ram_sdpsv) |
| [`hw/rtl/conv_layer.sv`](../hw/rtl/conv_layer.sv) | Convolution engine (used 4 times) | [Step 6](#step-6-inside-a-convolution-layer-conv_layersv) |
| [`hw/rtl/dot_product.sv`](../hw/rtl/dot_product.sv) | Pipelined multiply-and-add | [Step 6.5](#65-the-dot-product-dot_productsv) |
| [`hw/rtl/threshold_unit.sv`](../hw/rtl/threshold_unit.sv) | BatchNorm + ReLU as 15 comparisons | [Step 6.8](#68-stage-3-batchnorm-and-relu-as-15-comparisons-threshold_unitsv) |
| [`hw/rtl/maxpool2x2.sv`](../hw/rtl/maxpool2x2.sv) | 2x2 max pooling | [Step 8](#step-8-layer-2-and-max-pooling-maxpool2x2sv) |
| [`hw/rtl/fc_layer.sv`](../hw/rtl/fc_layer.sv) | Fully connected layer + argmax | [Step 10](#step-10-the-fully-connected-layer-and-argmax-fc_layersv) |

---

## Part 1: CNN concepts

### 1.1 An image is a grid of numbers

An MNIST digit is a 28 x 28 grid of brightness values from 0 (black) to 255
(white): 784 numbers. The digit is drawn in white on a black background.

A CNN turns those 784 numbers into 10 **scores**, one per digit 0 to 9. The
highest score is the answer.

### 1.2 Convolution

A **convolution** slides a small grid of weights, the **kernel**, over the
image. At every position it multiplies the kernel with the pixels under it and
adds the products up. That sum is one output pixel.

Here is a 4 x 4 image and a 3 x 3 kernel:

```
 image                kernel
 1  2  0  1            1  0 -1
 0  1  3  1            0  2  0
 2  1  0  0           -1  0  1
 1  0  1  2
```

Put the kernel on the top-left 3 x 3 patch and multiply element by element:

```
 1*1 + 2*0 + 0*(-1)
+0*0 + 1*2 + 3*0
+2*(-1) + 1*0 + 0*1     = 1 + 2 - 2 = 1
```

Slide one step right and do it again (result 6), then down a row (results -1
and 2). The output is

```
  1  6
 -1  2
```

The kernel fits in only 2 x 2 positions, so the output is smaller than the
input. This is called a **valid** convolution: a 3 x 3 kernel shrinks each side
by 2. A 28 x 28 image becomes 26 x 26.

What does it compute? A kernel acts as a **pattern detector**. The output is
large where the image patch looks like the kernel: an edge, a corner, a stroke
at some angle. Training chooses the kernel values.

Each of the 9 kernel positions is called a **tap**. In the hardware, the
position inside the kernel is `(ky, kx)`, each from 0 to 2, and the output
pixel is `(oy, ox)`. The formula is:

```
out[oy][ox] = sum over ky, kx of  in[oy+ky][ox+kx] * w[ky][kx]
```

Remember `oy+ky` and `ox+kx`; you'll meet them again as a RAM address.

### 1.3 Channels

One kernel finds one kind of pattern. A layer uses many kernels at once. Layer 1
has 16 kernels, so it produces 16 output images, called **channels** or
**feature maps**. Together they form a 16 x 26 x 26 block of numbers.

The next layer's input has 16 channels, so each of its kernels is 16 x 3 x 3:
one 3 x 3 slice for each input channel, all added together.

```
out[oc][oy][ox] = sum over ic, ky, kx of  in[ic][oy+ky][ox+kx] * w[oc][ic][ky][kx]
```

- `IC` = number of input channels, `OC` = number of output channels.
- Each output pixel of each output channel needs `IC * 9` multiplications.
- One multiply plus one add is called a **MAC** (multiply-accumulate).

Here is the key fact that the hardware is built on: for one output pixel and one
tap `(ky, kx)`, all `IC` input channels are multiplied by different weights and
added. That is a **dot product** of two vectors of length `IC`:

```
for one tap:  sum over ic of  in[ic][y][x] * w[oc][ic][ky][kx]
```

The hardware reads all `IC` channels of one pixel at once and computes that dot
product in one clock cycle. It does this for 9 taps in a row and adds the 9
results.

### 1.4 BatchNorm

After each convolution, **batch normalization** (BatchNorm) rescales and shifts
each channel. During training it learns 4 numbers per channel. After training it
is just a per-channel linear function:

```
z = a * x + b          (a and b are fixed numbers, one pair per channel)
```

It makes training faster and more stable. In the hardware it disappears into the
thresholds of [Part 2](#23-folding-batchnorm-and-relu-into-15-thresholds).

### 1.5 ReLU, and a 4-bit ReLU

**ReLU** ("rectified linear unit") sets negative values to zero:
`relu(z) = max(z, 0)`. Without a non-linear step like this, stacking layers would
be no more powerful than one layer.

This network uses a **4-bit quantized ReLU**: it also rounds the result to one of
16 levels, 0 to 15:

```
q = clamp(round(z / s), 0, 15)     # s is a fixed step size
```

So every activation between layers is a 4-bit unsigned number. That's why the
RAMs can store a pixel's channel in 4 bits.

### 1.6 Max pooling

**Max pooling** shrinks a feature map by keeping only the largest value in each
2 x 2 block:

```
 3 1 | 0 2
 4 2 | 5 1            4 5
 ----+----     ──►    6 7
 0 0 | 7 3
 1 6 | 2 2
```

Each side halves (24 x 24 becomes 12 x 12). Each channel is pooled on its own.
Pooling keeps the strongest response in each region and makes later layers
cheaper.

### 1.7 Flatten, fully connected layer, argmax

After the last pooling layer we have 32 channels of 4 x 4 pixels, or 512 numbers.
**Flatten** lines them up as one vector. The **fully connected** (FC) layer
computes 10 dot products of that vector, one per digit:

```
score[j] = sum over i of  feature[i] * W[j][i]      for j = 0..9
```

**Argmax** picks the index of the largest score. That index is the predicted
digit.

### 1.8 This network

From [`cnn-trainer/src/model.py`](../cnn-trainer/src/model.py):

| # | Layer | Output shape | Weights | MACs per image |
|---|---|---|---|---|
| | input (8-bit) | 1 x 28 x 28 | | |
| 1 | conv 3x3, BN, 4-bit ReLU | 16 x 26 x 26 | 144 | 97,344 |
| 2 | conv 3x3, BN, 4-bit ReLU | 16 x 24 x 24 | 2,304 | 1,327,104 |
| | max pool 2x2 | 16 x 12 x 12 | | |
| 3 | conv 3x3, BN, 4-bit ReLU | 32 x 10 x 10 | 4,608 | 460,800 |
| 4 | conv 3x3, BN, 4-bit ReLU | 32 x 8 x 8 | 9,216 | 589,824 |
| | max pool 2x2 | 32 x 4 x 4 | | |
| 5 | flatten, FC | 10 | 5,120 | 5,120 |
| | **total** | | **21,392** | **about 2.5 million** |

At 4 bits each, all the weights fit in about 10.7 KB. That is why everything can
stay inside the FPGA's own block RAM and lookup tables, with no external memory
traffic during inference.

---

## Part 2: Quantization, or how to make a CNN integer-only

### 2.1 Real number = scale x integer

The network was trained with [Brevitas](https://github.com/Xilinx/brevitas), a
PyTorch library for **quantized** networks. Quantized means every value is stored
as a small integer times a fixed **scale**:

```
real value = scale * integer
```

| Tensor | Integer range | Bits | Scale |
|---|---|---|---|
| Input image | -128 .. 127 | 8 signed | one for the whole input |
| Weights | -7 .. 7 | 4 signed | one per layer |
| Activations (ReLU outputs) | 0 .. 15 | 4 unsigned | one per layer |

The weights use only -7..7, not -8..7. That's called **narrow range**; it keeps
the range symmetric.

### 2.2 Scales come out of the sum

Take one output of a convolution. Every activation is `s_a * a_int` and every
weight is `s_w * w_int`, so

```
sum of (s_a * a_int) * (s_w * w_int)  =  (s_a * s_w) * sum of (a_int * w_int)
                                                      └──────────┬──────────┘
                                                         integer: "acc"
```

The scales factor out. The hardware only computes the integer sum, called the
**accumulator** or `acc`. The real value is `s_acc * acc` with
`s_acc = s_a * s_w`, a constant the hardware never has to multiply by.

### 2.3 Folding BatchNorm and ReLU into 15 thresholds

After the convolution comes BatchNorm (`z = a*x + b`) and the 4-bit ReLU
(`q = clamp(round(z / s_out), 0, 15)`). Put together, for one channel:

```
q = clamp( round( (A * acc + b) / s_out ), 0, 15 )      with A = s_acc * a
```

This needs a multiply, an add, a division and rounding, all with real numbers.
But look at it differently. `q` is a staircase function of `acc`: as `acc` grows,
`q` steps up from 0 to 15, one level at a time. A staircase with 15 steps is fully
described by **where the 15 steps are**.

`q` reaches level `k` once `(A*acc + b)/s_out` reaches `k - 0.5`, because that's
where rounding goes up. Solving for `acc` (when `A > 0`):

```
q >= k   exactly when   acc >= T_k = ceil( ((k - 0.5) * s_out - b) / A )
```

So:

```
q = number of thresholds T_1 .. T_15 that acc is greater than or equal to
```

Fifteen integer comparisons and a count. No multipliers, no real numbers. The
Python export computes the `T_k` once per channel and the hardware stores them.

**A real example.** These are the thresholds of output channel 0 of layer 1,
read from [`hw/mem/conv1_t.mem`](../hw/mem/conv1_t.mem):

```
T_1 .. T_15 = -174, -87, 0, 86, 173, 260, 346, 433, 520, 606, 693, 780, 866, 953, 1040
```

| acc | thresholds met | q |
|---|---|---|
| -300 | none | 0 |
| -100 | -174 | 1 |
| 0 | -174, -87, 0 | 3 |
| 200 | -174, -87, 0, 86, 173 | 5 |
| 5000 | all 15 | 15 |

The thresholds are evenly spaced, about 87 apart: that's `s_out / A`. The first
one is negative because this channel's BatchNorm shift `b` is large and positive,
so even a slightly negative sum produces a non-zero output.

**What if `A` is negative?** Then `q` goes *down* as `acc` goes up, and the
comparison flips. Rather than build a second kind of comparator, the export
negates that channel's weights, which negates `acc`, and the staircase points
the normal way again. The hardware never knows.

> Ties: Brevitas rounds exact halves to the nearest even number. An accumulator
> landing exactly on `k - 0.5` would need the threshold set one higher for odd
> `k`. In practice this almost never happens, and the integer model matched
> Brevitas's predictions on all 10,000 test images.

### 2.4 How big does the accumulator get?

Worst cases: layer 4 adds `32 * 9 = 288` products of at most `15 * 7 = 105`,
which is 30,240. The FC layer adds 512 such products: at most 53,760, the largest
in the network. A 20-bit signed number reaches +/-524,287, so `ACC_W = 20` leaves
a wide margin. The export also checks that the real sums over the test set fit.

### 2.5 The last layer needs no thresholds

The FC output is `score = s_fc * acc` with `s_fc > 0`. Multiplying every score by
the same positive number doesn't change which one is largest, so argmax can run on
the raw integer `acc`. The hardware returns the integer scores; Python multiplies
by `logit_scale` if it wants the real logits.

### 2.6 Who does all this

[`cnn-trainer/src/export_hw.py`](../cnn-trainer/src/export_hw.py) reads the trained
model, computes integer weights and thresholds, and runs a pure-integer copy of
the network in Python (the **golden model**). It checks that model against
Brevitas, then writes everything the hardware needs into
[`hw/mem/`](../hw/mem/). See [Part 6](#part-6-where-the-numbers-come-from-and-how-the-design-is-checked).

---

## Part 3: Hardware ideas and a SystemVerilog primer

### 3.1 Registers and combinational logic

Digital hardware is made of two kinds of things:

- **Combinational logic** (adders, comparators, multiplexers): the output follows
  the inputs after a short delay. No memory.
- **Registers** (flip-flops): they copy their input to their output only on the
  rising edge of the clock, and hold it until the next edge.

SystemVerilog has a separate keyword for each:

```systemverilog
// combinational: describes wires and gates
assign total = a + b;                 // one-line continuous assignment
always_comb  y = (sel) ? a : b;       // a block of combinational logic

// sequential: describes registers updated on the clock edge
always_ff @(posedge clk) q <= d;      // q becomes d at every rising edge
```

Inside `always_ff` you use `<=` (non-blocking assignment): every register
updates **at the same moment**, using the values from *before* the edge. This is
what makes a chain like `b <= a; c <= b;` a two-stage shift register instead of
copying `a` straight into `c`.

Inside `always_comb` you use `=` (blocking): statements run top to bottom like
software, and the last value wins.

### 3.2 Clock speed, critical paths and pipelining

The accelerator runs at 100 MHz, so one clock cycle is 10 ns. Every
combinational path from one register to the next must settle within those 10 ns.
The slowest such path is the **critical path**. **Slack** is how much time is
left over: positive slack means the design meets timing.

If a calculation is too slow for one cycle, you split it with registers in the
middle. That's a **pipeline**. Each piece now has a full cycle, and a new input
can enter every cycle while older ones are still inside, like a car wash with
several stations.

- **Latency** is how many cycles one item takes to go through.
- **Throughput** is how many items finish per cycle.

A pipeline adds latency but keeps throughput at one item per cycle. This design
uses pipelining in several places; [Step 6.5](#65-the-dot-product-dot_productsv)
shows why it was needed.

### 3.3 Block RAM

The FPGA has dedicated memory blocks called **block RAM** (BRAM): 140 blocks of
36 Kbit on this chip. Vivado uses BRAM when your code follows a recognizable
pattern. The most important rule: **the read is registered**. You give an address
in one cycle and get the data in the next one.

Remember this one-cycle delay. Much of the pipeline bookkeeping in this design
exists to line other signals up with it.

### 3.4 Packing all channels of a pixel into one word

The design stores feature maps as **one RAM word per pixel**, with all channels
side by side. For a 16-channel map, each channel is 4 bits, so a word is 64 bits:

```
 bit 63      59      55             7       3       0
     ┌───────┬───────┬─── ... ───┬───────┬───────┐
     │ ch 15 │ ch 14 │           │ ch 1  │ ch 0  │
     └───────┴───────┴─── ... ───┴───────┴───────┘
 channel c lives at bits [4c+3 : 4c]
 pixel (x, y) lives at address y*W + x
```

A single RAM read then delivers all 16 channels of a pixel at once, which is
exactly what the dot product of [1.3](#13-channels) needs.

### 3.5 The shared package (`cnn_pkg.sv`)

A **package** holds constants and types shared between files. Every module that
writes `import cnn_pkg::*;` can use them.

[`hw/rtl/cnn_pkg.sv`](../hw/rtl/cnn_pkg.sv):

```systemverilog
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
```

- `localparam` is a named constant.
- `logic` is SystemVerilog's general-purpose signal type. It replaces Verilog's
  `wire` and `reg`.
- `typedef` gives a type a name: `acc_t` means "20-bit signed number" everywhere.

### 3.6 SystemVerilog syntax used in this design

| Syntax | Meaning |
|---|---|
| `module m #(parameter int N = 4) (...)` | A module with a parameter you can override per instance |
| `logic [7:0] x;` | 8-bit vector, bit 7 is the most significant |
| `logic [7:0] mem [784];` | An array of 784 bytes (a memory) |
| `logic signed [19:0] a;` | Treated as two's complement in arithmetic and comparisons |
| `x[i*4 +: 4]` | 4 bits starting at bit `i*4`: bits `[i*4+3 : i*4]`. The start can be a variable; the width must be constant |
| `$clog2(N)` | Bits needed to count 0..N-1 (e.g. `$clog2(784)` = 10) |
| `10'(x)` | Resize `x` to 10 bits. `FW'(x)` resizes to a parameter width |
| `signed'(x)` / `$signed(x)` | Reinterpret as signed |
| `'0` | All zeros, whatever the width |
| `{a, b}` | Concatenation: `a`'s bits above `b`'s |
| `for (genvar i = 0; i < N; i++) begin : name ... end` | **Generate loop**: makes N copies of hardware. Not a run-time loop |
| `for (int i ...)` inside `always` | Unrolled by synthesis into parallel logic |
| `typedef enum logic [1:0] {A, B, C} state_t;` | Named states for a state machine |
| `typedef struct packed {...} ctl_t;` | Several fields bundled into one vector |
| `$readmemh("file.mem", array)` | Fill an array from a hex text file when the design loads. Vivado uses this to initialize RAM/ROM contents in the bitstream |
| `.clk` in an instance port list | Short for `.clk(clk)` |
| `$fatal(1, "...")` | Stop with an error (used to check parameters) |

### 3.7 Parallelism knobs: SIMD, PE and folds

Two numbers decide how much work each conv layer does per clock cycle:

- **SIMD** ("single instruction, multiple data"): how many *input* channels are
  multiplied in parallel. Here SIMD always equals `IC`, because one RAM word holds
  all input channels.
- **PE** ("processing elements"): how many *output* channels are computed in
  parallel. Each PE has its own dot product unit with its own weights.

If `PE < OC`, the layer computes the output channels in groups of `PE`. Each group
is a **fold**, and there are `FOLDS = OC / PE` of them. For example, layer 3 has
`OC = 32` and `PE = 8`, so it makes 4 passes over each pixel.

Multipliers per layer = `PE * IC`. Cycles per layer = `OUT_H * OUT_W * FOLDS * 9`.
More PE means faster but bigger.

The PE values live in a generated package, [`hw/rtl/cnn_cfg_pkg.sv`](../hw/rtl/cnn_cfg_pkg.sv):

```systemverilog
package cnn_cfg_pkg;
  localparam int PE_CONV1 = 16;
  localparam int PE_CONV2 = 16;
  localparam int PE_CONV3 = 8;
  localparam int PE_CONV4 = 8;
  localparam int NUM_TV   = 10;  // test vectors in hw/mem/tv
endpackage
```

It is generated because the weight files' layout depends on PE (see
[Step 9](#step-9-layers-3-and-4-and-folding)). Change it with
`python src/export_hw.py --pe 16,16,8,8`, never by hand.

| Layer | IC | OC | PE | Folds | Multipliers | Cycles |
|---|---|---|---|---|---|---|
| conv1 | 1 | 16 | 16 | 1 | 16 | 26*26*1*9 = 6,084 |
| conv2 | 16 | 16 | 16 | 1 | 256 | 24*24*1*9 = 5,184 |
| conv3 | 16 | 32 | 8 | 4 | 128 | 10*10*4*9 = 3,600 |
| conv4 | 32 | 32 | 8 | 4 | 256 | 8*8*4*9 = 2,304 |
| fc | 32 | 10 | 1 | | 32 | 10*16 = 160 |

The multipliers are tiny (4 x 4 or 8 x 4 bits), so Vivado builds them from LUTs
instead of using DSP blocks. The design uses 0 DSPs.

---

## Part 4: Following one image through the hardware

### Step 1: Python prepares the image

[`hw/pynq/cnn_pynq.py`](../hw/pynq/cnn_pynq.py) runs on the ARM. It loads the
bitstream and gets a handle to the DMA engine:

```python
self.overlay = Overlay(str(bitfile))
self.dma = self.overlay.dma
```

The image arrives as 784 values from 0 to 255. The network was trained on
`pixel / 255` quantized by the input layer to `clamp(round(x / s_in), -128, 127)`,
with `s_in` about 0.00765. Instead of doing that math per pixel, the export
precomputes a 256-entry **look-up table** (`input_lut` in `model_params.json`):
entry `v` is the int8 value for pixel value `v`. White (255) maps to 127; black
(0) maps to 0.

The simplest way to run the DMA is PYNQ's driver (`predict_pynq()` in the file):

```python
def predict_pynq(self, image_u8):
    in_buf[:] = self.lut[np.asarray(image_u8, dtype=np.uint8).reshape(784)]
    in_buf.flush()
    self.dma.recvchannel.transfer(out_buf)
    self.dma.sendchannel.transfer(in_buf)
    self.dma.sendchannel.wait()
    self.dma.recvchannel.wait()
    out_buf.invalidate()
    return int(out_buf[10]), out_buf[:10].tolist()
```

- `in_buf` and `out_buf` are buffers in DDR that the DMA can reach, created with
  PYNQ's `allocate`.
- `flush()` pushes the CPU's cache out to DDR so the DMA sees the new image.
  `invalidate()` does the opposite for the results.
- The receive transfer is started **first**, so the DMA is already listening when
  the accelerator starts answering.

On the board's 650 MHz ARM this takes about 1,600 µs per image, against about
180 µs for the hardware itself: PYNQ's `transfer` and `wait` calls take 870 µs,
`flush` and `invalidate` 145 µs each, and the numpy look-up and copy 230 µs.
`predict()` does the same work in about 220 µs by doing it more directly:

```python
def predict(self, image_u8):
    self._in[:] = np.asarray(image_u8, dtype=np.uint8).tobytes().translate(self.table)
    regs = self._regs
    regs[S2MM_DA] = self._out_addr
    regs[S2MM_LENGTH] = NOUT * 4      # receive first, so no result word is missed
    regs[MM2S_SA] = self._in_addr
    regs[MM2S_LENGTH] = NPIX          # this starts the transfer
    for _ in range(POLL_LIMIT):
        status = regs[S2MM_DMASR]
        if status & (DMASR_IDLE | DMASR_ERRORS):
            break
    ...
    out = self._out.tolist()
    self.run_cycles, self.stream_cycles = out[11], out[12]
    return out[10], out[:10]
```

- The buffers are allocated with `cacheable=False`. The CPU then reads and writes
  DDR directly, so there is nothing to flush or invalidate.
- The look-up table is applied with `bytes.translate`, which maps every byte
  through a 256-byte table in C.
- `self._regs` is a `memoryview` of the DMA's registers. Writing an address and
  then a length to a channel starts it (the DMA's "simple mode"). The loop waits
  for the receive channel's idle bit, which comes up after the `TLAST` word.
- `memoryview` element access costs about a microsecond on the ARM, several times
  less than indexing a numpy array.

The DMA now streams the 784 bytes, in raster order (row 0 left to right, then
row 1, ...), into the accelerator.

### Step 2: The Verilog wrapper (`cnn_accel.v`)

Vivado's block design editor can't use a SystemVerilog file as a block's top
level, so [`hw/rtl/cnn_accel.v`](../hw/rtl/cnn_accel.v) is a plain Verilog shell
that just passes the ports through to `cnn_axis_top`:

```verilog
module cnn_accel (
  (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
  (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axis:m_axis, ASSOCIATED_RESET aresetn" *)
  input  wire        aclk,
  (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
  (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
  input  wire        aresetn,

  input  wire [7:0]  s_axis_tdata,
  input  wire        s_axis_tvalid,
  output wire        s_axis_tready,
  input  wire        s_axis_tlast,

  output wire [31:0] m_axis_tdata,
  output wire        m_axis_tvalid,
  input  wire        m_axis_tready,
  output wire        m_axis_tlast
);
  cnn_axis_top u_top ( .aclk(aclk), .aresetn(aresetn), ... );
endmodule
```

The `(* ... *)` lines are **attributes**: notes for Vivado, ignored by
simulation. They tell the block design that `aclk` is the clock for both streams
and that `aresetn` is an active-low reset. Vivado recognizes the `s_axis_*` and
`m_axis_*` names as AXI-Stream ports by itself, so you can wire them to the DMA
with one click.

Naming conventions: `s_` means "slave" (this block receives), `m_` means
"master" (this block sends), and a trailing `n` means "active low".

### Step 3: Receiving the image over AXI-Stream (`cnn_axis_top.sv`)

#### The AXI-Stream handshake

AXI-Stream moves one data word per clock cycle using three main signals:

- `TDATA`: the data.
- `TVALID`: driven by the sender: "TDATA holds a word right now".
- `TREADY`: driven by the receiver: "I can take a word right now".

A word moves only in a cycle where **both** are 1. That's the **handshake**.
Either side can stall the other: the sender by lowering `TVALID`, the receiver by
lowering `TREADY`. `TLAST` marks the last word of a packet.

```
 clk      _/‾\_/‾\_/‾\_/‾\_/‾\_/‾\_/‾\_
 TVALID   ___/‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾\___
 TREADY   ‾‾‾‾‾‾‾‾‾‾‾\_______/‾‾‾‾‾‾‾‾‾
 TDATA    ---< A  >< B         >< C >---
 transfer      A               B    C      (B waits two cycles for TREADY)
```

#### The receive state machine

[`hw/rtl/cnn_axis_top.sv`](../hw/rtl/cnn_axis_top.sv) has three states:

```
          784th byte received            core_done
  LOAD ────────────────────────► RUN ────────────────► SEND
   ▲                                                    │
   └──────────────────── 11th word sent ────────────────┘
```

```systemverilog
typedef enum logic [1:0] {LOAD, RUN, SEND} state_t;
state_t state;

logic [9:0] pix_cnt;
logic [3:0] out_idx;
...
wire in_hs  = s_axis_tvalid && s_axis_tready;
wire out_hs = m_axis_tvalid && m_axis_tready;

assign s_axis_tready = (state == LOAD);
assign img_we        = in_hs;
```

- `in_hs` is 1 in each cycle where a byte is actually transferred.
- The block is ready to receive only in `LOAD`. While the network runs, `TREADY`
  is 0 and the DMA simply waits.
- Every transferred byte is written straight into the image RAM: `img_we = in_hs`,
  at address `pix_cnt`. Because pixels arrive in raster order, the count *is* the
  address `y*28 + x`.

```systemverilog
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
      ...
```

Three patterns to notice:

1. **A one-cycle pulse from a default assignment.** `core_start <= 1'b0;` comes
   first, so `core_start` is 0 in every cycle unless a later line sets it to 1.
   A later `<=` to the same register in the same block wins. The result is a
   pulse exactly one cycle long. The same trick appears in almost every module.
2. **Synchronous reset.** The reset is checked inside `always_ff @(posedge aclk)`,
   so it only acts on a clock edge. This is the style Xilinx recommends.
3. **Recovering from bad input.** If `TLAST` arrives before 784 bytes, the
   counter goes back to 0 and the partial image is thrown away. A broken transfer
   can't leave the accelerator permanently out of step.

When the 784th byte arrives, `core_start` pulses and the state becomes `RUN`.

### Step 4: The core and its memories (`cnn_core.sv`, `ram_sdp.sv`)

[`hw/rtl/cnn_core.sv`](../hw/rtl/cnn_core.sv) contains the whole network: five
RAMs, four conv layers, two pooling units, the FC layer and a sequencer.

#### The RAM module

All five feature-map memories are instances of one small module,
[`hw/rtl/ram_sdp.sv`](../hw/rtl/ram_sdp.sv):

```systemverilog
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
```

"SDP" means **simple dual-port**: one port only writes, the other only reads, and
both can work in the same cycle. That's what a layer needs: the previous layer
writes, the next one reads. `rdata <= mem[raddr]` inside `always_ff` is the
registered read from [3.3](#33-block-ram); it's what lets Vivado use block RAM.

#### The five feature-map RAMs

```systemverilog
ram_sdp #(.WIDTH(8),   .DEPTH(784)) u_ram0 (.clk, .we(img_we), .waddr(img_waddr), .wdata(img_wdata), .raddr(r0_raddr), .rdata(r0_rdata));
ram_sdp #(.WIDTH(64),  .DEPTH(676)) u_ram1 (.clk, .we(r1_we),  .waddr(r1_waddr),  .wdata(r1_wdata),  .raddr(r1_raddr), .rdata(r1_rdata));
ram_sdp #(.WIDTH(64),  .DEPTH(144)) u_ram2 (.clk, .we(r2_we),  .waddr(r2_waddr),  .wdata(r2_wdata),  .raddr(r2_raddr), .rdata(r2_rdata));
ram_sdp #(.WIDTH(128), .DEPTH(100)) u_ram3 (.clk, .we(r3_we),  .waddr(r3_waddr),  .wdata(r3_wdata),  .raddr(r3_raddr), .rdata(r3_rdata));
ram_sdp #(.WIDTH(128), .DEPTH(16))  u_ram4 (.clk, .we(r4_we),  .waddr(r4_waddr),  .wdata(r4_wdata),  .raddr(r4_raddr), .rdata(r4_rdata));
```

| RAM | Holds | Pixels (depth) | Bits per pixel (width) | Written by | Read by |
|---|---|---|---|---|---|
| ram0 | input image | 28*28 = 784 | 8 (1 channel, int8) | AXI-Stream | conv1 |
| ram1 | conv1 output | 26*26 = 676 | 64 (16 ch x 4 bits) | conv1 | conv2 |
| ram2 | pool1 output | 12*12 = 144 | 64 (16 ch x 4 bits) | pool1 | conv3 |
| ram3 | conv3 output | 10*10 = 100 | 128 (32 ch x 4 bits) | conv3 | conv4 |
| ram4 | pool2 output | 4*4 = 16 | 128 (32 ch x 4 bits) | pool2 | fc |

conv2 and conv4 have no output RAM of their own. Their output pixels go straight
into a pooling unit, which writes only the pooled result. That saves memory.

Only one layer runs at a time, so each RAM is never written and read by two
layers at once. That makes the design simple. The cost is that most of the
hardware sits idle while another layer works; see
[Part 7](#part-7-experiments-to-try) for the faster alternative.

#### Wiring a layer's output into the next RAM

Each conv layer reports an output pixel with `out_valid`, its coordinates
`out_x`, `out_y`, and the packed channels `out_data`. The core turns the
coordinates into an address:

```systemverilog
assign r1_we    = c1_v;
assign r1_waddr = 10'(c1_y * 26 + c1_x);
assign r1_wdata = c1_d;
```

### Step 5: The sequencer starts layer 1

The bottom of `cnn_core.sv` is a small state machine that runs the layers in
order. Each layer gets a one-cycle `start` pulse and answers with a one-cycle
`done` pulse:

```systemverilog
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
```

The first line clears all six pulses by default: the same pulse pattern as in
[Step 3](#the-receive-state-machine), applied to six signals at once with a
concatenation.

The `core_start` pulse from Step 3 arrives as `start`, the FSM moves to `L1` and
pulses `start1`. Layer 1 begins.

### Step 6: Inside a convolution layer (`conv_layer.sv`)

This is the heart of the design. The same module,
[`hw/rtl/conv_layer.sv`](../hw/rtl/conv_layer.sv), is used for all four conv
layers with different parameters. This step explains it in general; Steps 7 to 9
look at what changes from layer to layer.

#### 6.1 Parameters and ports

```systemverilog
module conv_layer
  import cnn_pkg::*;
#(
  parameter int    IN_W      = 28,
  parameter int    IN_H      = 28,
  parameter int    IC        = 1,
  parameter int    OC        = 16,
  parameter int    PE        = 16,   // output channels computed in parallel; must divide OC
  parameter int    IN_BITS   = 4,
  parameter bit    IN_SIGNED = 0,
  parameter string W_FILE    = "",
  parameter string T_FILE    = ""
) (
  input  logic                         clk,
  input  logic                         rst_n,
  input  logic                         start,     // pulse; ignored while busy
  output logic                         busy,
  output logic                         done,      // pulse after the last pixel
  // read port of the input feature-map RAM (1-cycle read latency)
  output logic [$clog2(IN_W*IN_H)-1:0] rd_addr,
  input  logic [IC*IN_BITS-1:0]        rd_data,
  // output pixels, raster order
  output logic                         out_valid,
  output logic [$clog2(IN_W-2)-1:0]    out_x,
  output logic [$clog2(IN_H-2)-1:0]    out_y,
  output logic [OC*ACT_W-1:0]          out_data
);
```

Notice how the port widths are computed from the parameters. `rd_data` is
`IC*IN_BITS` bits, one full pixel. `out_data` is `OC*4` bits, one full output
pixel. The same code works for a 1-channel 8-bit input and a 32-channel 4-bit
input.

A few derived constants follow:

```systemverilog
localparam int OUT_W   = IN_W - 2;
localparam int OUT_H   = IN_H - 2;
localparam int FOLDS   = OC / PE;
localparam int FW      = (FOLDS > 1) ? $clog2(FOLDS) : 1;
...
localparam int W_WIDTH = PE*IC*WGT_W;
localparam int W_DEPTH = FOLDS*9;

initial begin
  if (OC % PE != 0) $fatal(1, "conv_layer: PE (%0d) must divide OC (%0d)", PE, OC);
end
```

`FW` is the width of the fold counter. `$clog2(1)` is 0, and a 0-bit signal is
illegal, so when there's only one fold the counter is made 1 bit wide anyway. The
`$fatal` check catches a bad PE value when the design is elaborated, instead of
producing silently wrong hardware.

#### 6.2 Weight and threshold memories

```systemverilog
logic [W_WIDTH-1:0] w_rom [W_DEPTH];
acc_t               t_rom [OC*N_THR];

initial begin
  $readmemh(W_FILE, w_rom);
  $readmemh(T_FILE, t_rom);
end
```

These are **ROMs**: arrays that are loaded from a file and never written. The
`initial` block runs in simulation at time 0; in synthesis, Vivado reads the file
and bakes the values into the bitstream.

- **Weight ROM:** one word per (fold, tap). A word holds every weight needed in
  one cycle: `PE` output channels x `IC` input channels x 4 bits. The word for
  fold `f`, tap `(ky, kx)` is at address `f*9 + ky*3 + kx`.
- **Threshold ROM:** 15 thresholds per output channel, one per entry.
  Entry `oc*15 + k` is threshold `k` of output channel `oc`.

#### 6.3 Stage 0: loops become counters

In software, a convolution is five nested loops:

```python
for oy in range(OUT_H):
    for ox in range(OUT_W):
        for fold in range(FOLDS):          # groups of PE output channels
            for ky in range(3):
                for kx in range(3):
                    # one cycle: read pixel (oy+ky, ox+kx), PE dot products
```

In hardware, each loop variable becomes a register, and each cycle advances the
innermost one like the digits of an odometer. When `kx` wraps, `ky` steps; when
`ky` wraps, `fold` steps; and so on:

```systemverilog
wire last_kx   = (kx == 2'd2);
wire last_tap  = last_kx && (ky == 2'd2);
wire last_fold = (fold == FW'(FOLDS-1));
wire last_x    = (ox == XW'(OUT_W-1));
wire last_y    = (oy == YW'(OUT_H-1));

always_ff @(posedge clk) begin
  if (!rst_n) begin
    busy <= 1'b0;
  end else if (!busy) begin
    if (start) begin
      busy <= 1'b1;
      oy <= '0; ox <= '0; fold <= '0; ky <= '0; kx <= '0;
    end
  end else begin
    if (!last_kx) begin
      kx <= kx + 1'b1;
    end else begin
      kx <= '0;
      if (!last_tap) begin
        ky <= ky + 1'b1;
      end else begin
        ky <= '0;
        if (!last_fold) begin
          fold <= fold + 1'b1;
        end else begin
          fold <= '0;
          if (!last_x) begin
            ox <= ox + 1'b1;
          end else begin
            ox <= '0;
            if (!last_y) oy <= oy + 1'b1;
            else         busy <= 1'b0;
          end
        end
      end
    end
  end
end
```

`busy` is high while the counters run. On the very last tap of the very last
pixel, `busy` drops and the counters stop.

Next, the address of the input pixel. This is the `in[oy+ky][ox+kx]` from
[1.2](#12-convolution), turned into a RAM address (`y * width + x`):

```systemverilog
assign rd_addr = AW'((oy + ky) * IN_W + (ox + kx));

wire [WAW-1:0] w_addr = WAW'(fold * 9 + ky * 3 + kx);
logic [W_WIDTH-1:0] w_q;
always_ff @(posedge clk) w_q <= w_rom[w_addr];
```

`rd_addr` goes to the input RAM, whose data comes back one cycle later. The
weight ROM is read with a register too (`w_q`), so **the pixel and its weights
arrive in the same cycle**. That's deliberate: both have the same one-cycle
delay.

`IN_W` is a constant, so `* IN_W` becomes a few shifts and adds, not a real
multiplier.

#### 6.4 Stage 1: a delay line for the control signals

The pixel and weights now enter the dot product, which takes `DOT_LAT = 3`
cycles. When its answer comes out, the logic after it needs to know things about
*that* answer: Is it the first tap (so reset the sum)? The last tap (so the sum is
complete)? Which pixel and fold does it belong to?

The counters have moved on by then, so these facts travel alongside the data in a
**delay line**, a short shift register:

```systemverilog
typedef struct packed {
  logic          v;
  logic          first;   // first tap of a fold: restart the accumulator
  logic          last;    // last tap of a fold: sum is complete
  logic [FW-1:0] fold;
  logic [XW-1:0] x;
  logic [YW-1:0] y;
} ctl_t;

ctl_t ctl [DOT_LAT+1];    // ctl[0] aligned with rd_data, ctl[DOT_LAT] with dot

always_ff @(posedge clk) begin
  ctl[0].v     <= rst_n && busy;
  ctl[0].first <= (ky == 2'd0) && (kx == 2'd0);
  ctl[0].last  <= last_tap;
  ctl[0].fold  <= fold;
  ctl[0].x     <= ox;
  ctl[0].y     <= oy;
  for (int i = 1; i <= DOT_LAT; i++) begin
    ctl[i]   <= ctl[i-1];
    ctl[i].v <= rst_n && ctl[i-1].v;
  end
end

ctl_t ca;
assign ca = ctl[DOT_LAT];
```

- `ctl[0]` is registered once, just like the RAM read, so it lines up with
  `rd_data`.
- Each further stage adds one cycle, so `ctl[3]`, named `ca`, lines up with the
  dot product's output.
- `v` ("valid") says "this slot holds real work". It's forced to 0 during reset so
  no garbage is treated as data.
- The `struct packed` bundles all fields into one vector, so the whole bundle
  shifts with one assignment.

This "carry the control signals beside the data" pattern is the single most
useful pipelining technique in this design. You'll see it again in the FC layer.

#### 6.5 The dot product (`dot_product.sv`)

Each PE has its own dot product unit. A generate loop makes `PE` copies:

```systemverilog
acc_t dot   [PE];
acc_t acc   [PE];
acc_t total [PE];

for (genvar p = 0; p < PE; p++) begin : g_pe
  dot_product #(
    .SIMD(IC), .IN_BITS(IN_BITS), .IN_SIGNED(IN_SIGNED)
  ) u_dot (
    .clk,
    .act(rd_data),
    .wgt(w_q[p*IC*WGT_W +: IC*WGT_W]),
    .sum(dot[p])
  );
  ...
end
```

All PEs get **the same pixel** (`rd_data`) and **different weights**: PE `p` takes
its own `IC*4`-bit slice of the weight word. This is how one RAM read feeds `PE`
output channels at once.

Now inside [`hw/rtl/dot_product.sv`](../hw/rtl/dot_product.sv). Its job:

```
sum = act[0]*wgt[0] + act[1]*wgt[1] + ... + act[SIMD-1]*wgt[SIMD-1]
```

**Part 1: the multipliers.**

```systemverilog
localparam int PW     = IN_BITS + WGT_W + 1;            // signed product width
localparam int LEVELS = (SIMD > 1) ? $clog2(SIMD) : 0;
localparam int NPAD   = 1 << LEVELS;                     // SIMD rounded up to 2^k
localparam int MID    = LEVELS / 2;                      // registered tree level

logic signed [PW-1:0] prod [SIMD];

for (genvar i = 0; i < SIMD; i++) begin : g_mul
  logic signed [IN_BITS:0] a;
  logic signed [WGT_W-1:0] w;
  logic                    a_msb;

  // Sign-extend signed inputs, zero-extend unsigned ones.
  assign a_msb = IN_SIGNED ? act[i*IN_BITS + IN_BITS-1] : 1'b0;
  assign a     = {a_msb, act[i*IN_BITS +: IN_BITS]};
  assign w     = wgt[i*WGT_W +: WGT_W];

  always_ff @(posedge clk) prod[i] <= a * w;
end
```

Why add an extra bit to each activation? Activations here are **unsigned** (0 to
15) and weights are **signed** (-7 to 7). In SystemVerilog, if *any* operand of an
expression is unsigned, the whole expression is computed as unsigned, and a
negative weight would be treated as a big positive number. The fix is to make
both operands signed. To do that without changing the activation's value, we put
a 0 on top: 4-bit `1111` (15) becomes 5-bit signed `01111` (+15). For the signed
8-bit input image of layer 1, we copy the sign bit instead, which keeps a
negative value negative.

The product width: a 5-bit signed times a 4-bit signed number fits in 9 bits.
That's `PW = IN_BITS + WGT_W + 1`.

**Part 2: the adder tree.** The obvious way to add 16 products is a loop:
`sum = sum + prod[i]`. Synthesis turns that into a **chain** of 15 adders, each
waiting for the previous one. The first version of this design did that and
missed 100 MHz by 39 ns: the chain took almost 50 ns.

A **tree** adds pairs, then pairs of pairs:

```
 level 0:  p0  p1  p2  p3  p4  p5  p6  p7  p8  p9  p10 p11 p12 p13 p14 p15   (9 bits)
            \  /    \  /    \  /    \  /    \  /    \  /    \  /    \  /
 level 1:    +       +       +       +       +       +       +       +       (10 bits)
              \     /         \     /         \     /         \     /
 level 2:      +               +               +               +             (11 bits)  ◄── register (MID)
                 \           /                   \           /
 level 3:          +                               +                         (12 bits)
                     \                           /
 level 4:                        +                                           (13 bits)  ◄── register (sum)
```

Only `log2(16) = 4` adders are in series instead of 15. Each level is one bit
wider than the one below, because adding two n-bit numbers needs at most n+1
bits. Narrow adders are fast adders. On top of that, the middle level is
registered, so each half of the tree gets its own clock cycle.

```systemverilog
// g_lvl[l].node holds NPAD >> l partial sums of PW + l bits.
for (genvar l = 0; l <= LEVELS; l++) begin : g_lvl
  logic signed [PW+l-1:0] node [NPAD >> l];
  logic signed [PW+l-1:0] comb [NPAD >> l];

  for (genvar i = 0; i < (NPAD >> l); i++) begin : g_node
    if (l == 0) begin : g_leaf
      if (i < SIMD) begin : g_in
        assign comb[i] = prod[i];
      end else begin : g_pad
        assign comb[i] = '0;
      end
    end else begin : g_add
      assign comb[i] = g_lvl[l-1].node[2*i] + g_lvl[l-1].node[2*i+1];
    end

    if (l == MID) begin : g_reg
      always_ff @(posedge clk) node[i] <= comb[i];
    end else begin : g_wire
      assign node[i] = comb[i];
    end
  end
end

always_ff @(posedge clk) sum <= acc_t'(g_lvl[LEVELS].node[0]);
```

How to read this:

- The outer generate loop makes one block per tree level `l`. Each block declares
  its own arrays, `node` and `comb`, with `NPAD >> l` entries of `PW + l` bits.
  Level 0 has 16 entries, level 1 has 8, and so on.
- Level 0 takes the products. If `SIMD` isn't a power of two, the extra leaves are
  padded with 0.
- Every higher level adds pairs from the level below: `g_lvl[l-1].node[2*i]`
  reaches into the previous level's block by its label. This is why generate
  blocks get names.
- `comb` is the adder output. `node` is what the next level sees: at level `MID`
  it's a register, everywhere else just a wire. Changing `MID` moves the pipeline
  register without rewriting the tree.
- The final sum is registered and widened to `acc_t` (20 bits).

So the latency is 3 cycles: products, the middle register, the output register.
That is `DOT_LAT` in `cnn_pkg`. If you ever change the number of registers
here, change `DOT_LAT` too, and the control delay lines follow automatically.

#### 6.6 Accumulating the 9 taps

The dot product gives the sum over input channels for **one tap**. An output pixel
needs all 9 taps added together. That's the job of `acc`:

```systemverilog
  assign total[p] = (ca.first ? acc_t'(0) : acc[p]) + dot[p];

  always_ff @(posedge clk)
    if (ca.v) acc[p] <= total[p];
```

- On the first tap (`ca.first`), the old sum is ignored and `total` starts from
  0. So `acc` never needs to be cleared separately.
- On every valid cycle the running total is saved.
- After the 9th tap, `total` holds the complete accumulator for this output
  pixel and channel: the `acc` of [Part 2](#22-scales-come-out-of-the-sum).

#### 6.7 Stage 2: capture the finished sums

```systemverilog
always_ff @(posedge clk) begin
  v2 <= rst_n && ca.v && ca.last;
  if (ca.v && ca.last) begin
    fold2 <= ca.fold;
    x2    <= ca.x;
    y2    <= ca.y;
    for (int p = 0; p < PE; p++) sum2[p] <= total[p];
  end
end
```

On the last tap, the `PE` finished sums and their pixel coordinates are copied
into registers. They stay stable while the accumulators already start on the next
pixel. The register also breaks the timing path: the adder for `total` and the
comparators that follow don't have to fit in the same cycle.

#### 6.8 Stage 3: BatchNorm and ReLU as 15 comparisons (`threshold_unit.sv`)

First, fetch the thresholds of the `PE` channels in this fold:

```systemverilog
always_comb
  for (int p = 0; p < PE; p++)
    for (int k = 0; k < N_THR; k++)
      t_q[(p*N_THR + k)*ACC_W +: ACC_W] = t_rom[(fold2*PE + p)*N_THR + k];
```

The output channel handled by PE `p` in fold `fold2` is `fold2*PE + p`, so its 15
thresholds start at entry `(fold2*PE + p)*15`. With one fold, `fold2` is always 0
and this is just wiring. With 4 folds it becomes a 4-way multiplexer per
threshold.

> **A lesson from building this.** The first version stored all thresholds of a
> fold in one 2,400-bit-wide ROM word. Vivado refused to build a memory that
> wide. Storing one 20-bit threshold per entry and selecting them with logic, as
> above, works fine and uses few resources.

Then each PE's sum goes into a threshold unit,
[`hw/rtl/threshold_unit.sv`](../hw/rtl/threshold_unit.sv):

```systemverilog
module threshold_unit
  import cnn_pkg::*;
(
  input  logic                   clk,
  input  acc_t                   acc,
  input  logic [N_THR*ACC_W-1:0] thr,
  output logic [ACT_W-1:0]       q
);

  logic [N_THR-1:0] ge;

  always_ff @(posedge clk)
    for (int k = 0; k < N_THR; k++)
      ge[k] <= (acc >= $signed(thr[k*ACC_W +: ACC_W]));

  always_comb begin
    q = '0;
    for (int k = 0; k < N_THR; k++) q += ACT_W'(ge[k]);
  end

endmodule
```

This is the formula from [2.3](#23-folding-batchnorm-and-relu-into-15-thresholds),
in hardware:

- 15 comparators run in parallel, one per threshold. Each produces 1 bit: "is
  `acc` at least `T_k`?". The 15 bits are registered.
- `q` counts the 1 bits (a **popcount**). That count is the 4-bit activation.

The `$signed(...)` matters: a part-select like `thr[k*ACC_W +: ACC_W]` is always
unsigned in SystemVerilog, even when taken from signed data. Without the cast,
`-174` would be compared as the unsigned number 1,048,402 and the result would be
wrong.

Since the thresholds are sorted, `ge` always looks like `000...0111...1`, and the
count could also be found with a priority encoder. Counting is simpler to write
and just as small.

Stage 3 also delays the pixel information by one cycle so it stays aligned with
`q3`:

```systemverilog
always_ff @(posedge clk) begin
  v3    <= rst_n && v2;
  fold3 <= fold2;
  x3    <= x2;
  y3    <= y2;
end
```

#### 6.9 Stage 4: assembling the output pixel

Each fold produces `PE` of the `OC` output channels. They are collected into
`out_buf` at the right position until the pixel is complete:

```systemverilog
always_comb begin
  next_buf = out_buf;
  next_buf[fold3*PE*ACT_W +: PE*ACT_W] = q3;
end

always_ff @(posedge clk) begin
  out_valid <= 1'b0;
  done      <= 1'b0;
  if (rst_n) begin
    if (v3) begin
      out_buf <= next_buf;
      if (fold3 == FW'(FOLDS-1)) begin
        out_valid <= 1'b1;
        out_data  <= next_buf;
        out_x     <= x3;
        out_y     <= y3;
      end
    end
    done <= out_valid && (out_x == XW'(OUT_W-1)) && (out_y == YW'(OUT_H-1));
  end
end
```

- `next_buf[fold3*PE*ACT_W +: PE*ACT_W] = q3` writes the fold's `PE` channels into
  their slot. Fold 0 fills channels 0 to PE-1, fold 1 the next PE, and so on.
  This is where `+:` with a variable start is handy.
- After the last fold, the full pixel goes out with `out_valid = 1` for one cycle.
- `done` pulses one cycle after the bottom-right pixel was sent out.

#### 6.10 One tap through the pipeline, cycle by cycle

Say the counters point at a tap in cycle `t`:

| Cycle | What happens |
|---|---|
| t | Counters hold the tap. `rd_addr` and `w_addr` are computed |
| t+1 | `rd_data` (pixel) and `w_q` (weights) arrive; `ctl[0]` describes them |
| t+2 | Products registered in every dot product; `ctl[1]` |
| t+3 | Middle of the adder tree registered; `ctl[2]` |
| t+4 | `dot` ready; `ca = ctl[3]`; `total = acc + dot`; `acc` updated |
| t+5 | (last tap only) `sum2` holds the full sums; `v2 = 1` |
| t+6 | Threshold comparisons registered; `q3` ready; `v3 = 1` |
| t+7 | (last fold only) `out_valid = 1`, `out_data` is the finished pixel |

A new tap enters at cycle `t+1`, another at `t+2`, and so on. All stages are busy
at once, so the layer does one tap per cycle, and the pipeline adds only 7 cycles
of latency in total.

### Step 7: Layer 1 in particular (signed 8-bit input)

Layer 1 is instantiated in `cnn_core.sv` like this:

```systemverilog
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
```

What's different from the other layers:

- **One input channel, 8 bits, signed.** `IC = 1`, so each "dot product" has a
  single multiplier (`SIMD = 1`), and the adder tree has zero levels. The
  `IN_SIGNED = 1` setting makes the multiplier sign-extend the pixel, as
  explained in [6.5](#65-the-dot-product-dot_productsv).
- **All 16 output channels in parallel** (`PE = 16`, one fold). Each cycle reads
  one pixel and multiplies it by 16 different weights.
- `{MEM_DIR, "conv1_w.mem"}` concatenates two strings into a file path.

Here are real kernels from [`hw/mem/conv1_w.mem`](../hw/mem/conv1_w.mem). Each of
its 9 lines is one tap, holding 16 weights (one per output channel) as 16 hex
digits. Channel 0 is the rightmost digit of each line. Decoded:

```
 channel 0         channel 1
 -2  -1   3        -3  -1   4
 -1  -7   0         6   3   2
  7  -1  -6        -1  -7  -1
```

The products are 13 bits wide (9-bit signed pixel times 4-bit weight). The
largest possible sum is `9 * 128 * 7 = 8,064`, far inside 20 bits.

The 16 four-bit results are written to ram1 as one 64-bit word per pixel. After
`26 * 26 * 9 = 6,084` cycles plus the pipeline delay, `done1` pulses and the
sequencer starts layer 2.

### Step 8: Layer 2 and max pooling (`maxpool2x2.sv`)

```systemverilog
// conv2: 16x26x26 -> 16x24x24, then 2x2 max pool -> 16x12x12
conv_layer #(
  .IN_W(26), .IN_H(26), .IC(16), .OC(16), .PE(PE_CONV2), .IN_BITS(4), .IN_SIGNED(1'b0),
  .W_FILE({MEM_DIR, "conv2_w.mem"}), .T_FILE({MEM_DIR, "conv2_t.mem"})
) u_conv2 ( ... .rd_addr(r1_raddr), .rd_data(r1_rdata),
            .out_valid(c2_v), .out_x(c2_x), .out_y(c2_y), .out_data(c2_d) );

maxpool2x2 #(.IN_W(24), .IN_H(24), .C(16)) u_pool1 (
  .clk, .rst_n, .in_valid(c2_v), .in_x(c2_x), .in_y(c2_y), .in_data(c2_d),
  .wr_en(r2_we), .wr_addr(r2_waddr), .wr_data(r2_wdata)
);
```

Layer 2 is the biggest: 16 PEs x 16 input channels = 256 multipliers, and a 4-level
adder tree in each PE. Each cycle reads one 64-bit word from ram1 (16 channels of
one pixel) and computes 16 dot products of length 16.

Its output doesn't go to a RAM but into the pooling unit.

#### Pooling on 4-bit codes

Is it correct to pool the 4-bit activation codes instead of real values? Yes. The
real value is `scale * code` with a positive scale, so the largest code belongs
to the largest real value. That's the same argument as for argmax in
[2.5](#25-the-last-layer-needs-no-thresholds).

#### Pooling a stream of pixels

The conv layer emits pixels one at a time in raster order: all of row 0, then all
of row 1. A 2x2 block is spread over two rows: the top two pixels arrive long
before the bottom two. So the pooling unit has to remember things:

- `prev`: the previous pixel (the left half of a horizontal pair).
- `rowbuf`: one entry per output column, holding the max of the top pair.

```
 row y (even):  x even: prev <= pixel
                x odd:  rowbuf[x/2] <= max(prev, pixel)               top pair done
 row y (odd):   x even: prev <= pixel
                x odd:  write max(rowbuf[x/2], prev, pixel)           all four done
                        to address (y/2)*OUT_W + x/2
```

The code:

```systemverilog
function automatic logic [C*ACT_W-1:0] lane_max(input logic [C*ACT_W-1:0] a,
                                                input logic [C*ACT_W-1:0] b);
  logic [C*ACT_W-1:0] r;
  for (int i = 0; i < C; i++)
    r[i*ACT_W +: ACT_W] = (a[i*ACT_W +: ACT_W] > b[i*ACT_W +: ACT_W])
                          ? a[i*ACT_W +: ACT_W] : b[i*ACT_W +: ACT_W];
  return r;
endfunction

logic [C*ACT_W-1:0] prev;
logic [C*ACT_W-1:0] rowbuf [OUT_W];

wire [C*ACT_W-1:0] hmax = lane_max(prev, in_data);
wire [$clog2(IN_W)-1:0] half_x = in_x >> 1;

always_ff @(posedge clk) begin
  wr_en <= 1'b0;
  if (rst_n && in_valid) begin
    if (!in_x[0]) begin
      prev <= in_data;
    end else if (!in_y[0]) begin
      rowbuf[half_x] <= hmax;
    end else begin
      wr_en   <= 1'b1;
      wr_addr <= OAW'((in_y >> 1) * OUT_W + half_x);
      wr_data <= lane_max(rowbuf[half_x], hmax);
    end
  end
end
```

- `lane_max` compares two packed words **channel by channel** (each 4-bit lane
  separately) and keeps the larger of each. A function is a convenient way to
  describe the same combinational logic twice. `automatic` gives each call its own
  local variables.
- `in_x[0]` is the lowest bit of x: 0 for even x, 1 for odd. `in_x >> 1` is x
  divided by 2.
- The output RAM address is computed directly, so pooled pixels go straight into
  ram2.

The row buffer holds only 12 entries, not a whole row of pixels, because it stores
the already-combined pairs.

### Step 9: Layers 3 and 4, and folding

```systemverilog
// conv3: 16x12x12 -> 32x10x10
conv_layer #(
  .IN_W(12), .IN_H(12), .IC(16), .OC(32), .PE(PE_CONV3), .IN_BITS(4), .IN_SIGNED(1'b0),
  ...
assign r3_we    = c3_v;
assign r3_waddr = 7'(c3_y * 10 + c3_x);
assign r3_wdata = c3_d;

// conv4: 32x10x10 -> 32x8x8, then 2x2 max pool -> 32x4x4
conv_layer #(
  .IN_W(10), .IN_H(10), .IC(32), .OC(32), .PE(PE_CONV4), .IN_BITS(4), .IN_SIGNED(1'b0),
  ...
maxpool2x2 #(.IN_W(8), .IN_H(8), .C(32)) u_pool2 ( ... );
```

These layers have 32 output channels but only 8 PEs (the defaults), so they
**fold**: each output pixel takes 4 passes of 9 taps, 8 channels per pass.

```
 output pixel (ox, oy):
   fold 0: 9 cycles → channels 0..7    → out_buf bits [31:0]
   fold 1: 9 cycles → channels 8..15   → out_buf bits [63:32]
   fold 2: 9 cycles → channels 16..23  → out_buf bits [95:64]
   fold 3: 9 cycles → channels 24..31  → out_buf bits [127:96]  → out_valid
```

During each pass the same input pixels are read again, but with different weights.
That's why the weight ROM has `FOLDS * 9` words: one per fold and tap.

The weight word layout, as written by the export:

```
 word address = fold*9 + ky*3 + kx
 within the word, lane (p*IC + i) holds the weight for
    output channel  fold*PE + p
    input channel   i
    tap             (ky, kx)
 at bits [(p*IC + i)*4 +: 4]
```

So PE `p` finds its `IC` weights at bits `[p*IC*4 +: IC*4]`, exactly the slice
taken in [6.5](#65-the-dot-product-dot_productsv). For conv4 a word is
`8 * 32 * 4 = 1,024` bits.

Why fold at all? Layers 3 and 4 have far fewer pixels than layers 1 and 2
(100 and 64 output pixels vs 676 and 576). With full parallelism they would
finish quickly and then sit idle. Compared with `PE = 32`, folding saves 1,152
multipliers there while adding about 4,400 cycles. The goal is to give every layer a similar amount
of work per multiplier.

Why is the fold loop **inside** the pixel loop, not outside it? So that one output
pixel is complete after `FOLDS * 9` cycles and can be written to RAM, or to the
pooling unit, in one piece. With the fold loop outside, each pixel would be
written 4 times, a quarter at a time, which the RAM and the pooling unit can't
easily handle.

### Step 10: The fully connected layer and argmax (`fc_layer.sv`)

After pool 2, ram4 holds 16 pixels (4 x 4), each a 128-bit word with 32 channels.
That's the 512 features.

```systemverilog
// fc: 32x4x4 -> 10
fc_layer #(.NPIX(16), .C(32), .NCLS(10), .W_FILE({MEM_DIR, "fc_w.mem"})) u_fc (
  .clk, .rst_n, .start(start5), .busy(busy5), .done(done5),
  .rd_addr(r4_raddr), .rd_data(r4_rdata),
  .scores, .pred
);
```

#### The loop and the weight layout

The FC layer computes 10 scores, each a sum over 512 features. It does this with
one 32-wide dot product: for each class `j`, it reads the 16 pixels one by one and
multiplies the 32 channels of each with class `j`'s weights for that pixel.
That's `10 * 16 = 160` cycles.

```systemverilog
logic [C*WGT_W-1:0] w_rom [NCLS*NPIX];
initial $readmemh(W_FILE, w_rom);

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
```

The same counter pattern as in the conv layer, with two loops. Word `j*16 + p` of
the ROM holds the 32 weights that connect pixel `p` to class `j`.

Which PyTorch weights go there? `nn.Flatten` orders the 512 features by channel,
then row, then column: feature index `c*16 + p` (with `p = y*4 + x`). So lane `c`
of word `j*16 + p` holds PyTorch's `W[j, c*16 + p]`. Getting a flatten order wrong
is one of the most common bugs in hand-built accelerators, because everything
still runs, it just gives wrong answers.

Why not do all 10 classes in parallel? That would take 320 multipliers instead of
32 to save about 140 cycles out of 17,000. Not worth it.

#### Control delay line and accumulation

The same pattern as the conv layer, written with separate arrays instead of a
struct:

```systemverilog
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
...
dot_product #(.SIMD(C), .IN_BITS(ACT_W), .IN_SIGNED(1'b0)) u_dot (
  .clk, .act(rd_data), .wgt(w_q), .sum(dot)
);

assign total = (firsta ? acc_t'(0) : acc) + dot;
```

#### Storing the scores and finding the maximum

```systemverilog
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
```

- After the 16th pixel of class `j`, the finished score goes into `scores[j]`.
- One cycle later, a separate stage compares it with the best score so far. This
  is a **running argmax**: no need to store the scores and search afterwards.
  Splitting it into its own cycle keeps the long `total` adder and the 20-bit
  comparator out of the same timing path.
- For class 0 (`sj == 0`) the score is taken unconditionally, which resets `best`
  for each new image.
- `>` (not `>=`) means a later class must be strictly better. On a tie the lower
  digit wins, the same rule as PyTorch's `argmax`.
- After class 9, `done` pulses. The sequencer passes it on as `cnn_core`'s `done`.

### Step 11: Sending the answer back

Back in [`cnn_axis_top.sv`](../hw/rtl/cnn_axis_top.sv), `core_done` moves the
state machine from `RUN` to `SEND`:

```systemverilog
      SEND: if (out_hs) begin
        if (out_idx == 4'(NOUT-1)) state <= LOAD;
        else                       out_idx <= out_idx + 1'b1;
      end
...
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
```

- In `SEND`, `TVALID` is held high. Each time the DMA accepts a word (`out_hs`),
  `out_idx` moves to the next one. If the DMA isn't ready, `TREADY` stays low and
  the same word waits. That's the backpressure from [Step 3](#the-axi-stream-handshake).
- Words 0 to 9 are the scores, sign-extended from 20 to 32 bits so Python can read
  them as `int32`. `signed'(...)` marks the value as signed so the resize copies
  the sign bit.
- Word 10 is the predicted digit.
- Words 11 and 12 are two cycle counters, so the board can report how long the
  hardware took. `run_cycles` counts from the core's start to its `done`.
  `stream_cycles` counts from the first pixel accepted, so it also includes the
  time the DMA took to deliver the 784 bytes. Both stop when the results are ready.
- Word 12 comes with `TLAST`. The DMA ends the transfer there.
- After the last word the block returns to `LOAD`, ready for the next image.

### Step 12: Back in Python

The receive channel goes idle once the DMA has written the `TLAST` word. Python
reads word 10 as the digit, words 0 to 9 as the integer scores and words 11 and 12
as the cycle counts (`accel.run_us` and `accel.stream_us` convert them to µs).
Multiplying the scores by `logit_scale` gives the same logits PyTorch would
produce.

---

## Part 5: Where the cycles go

| Stage | Cycles | Share |
|---|---|---|
| conv1 | 6,084 | 35% |
| conv2 + pool1 | 5,184 | 30% |
| conv3 | 3,600 | 21% |
| conv4 + pool2 | 2,304 | 13% |
| fc | 160 | 1% |
| pipeline fill and hand-overs | about 45 | |
| **total, measured in simulation** | **17,377** | about 174 µs at 100 MHz |

Loading the image (784 cycles) and sending 13 words come on top, but they're
small. On the board, the accelerator measures itself: word 11 of its answer is the
cycle count from start to done (17,370; the testbench counts the done cycle too),
and word 12 adds the time the DMA took to deliver the pixels.

Layer 1 is the slowest even though it does the least math: with one input channel
it can use only 16 multipliers. Part 7 has an idea for fixing that.

---

## Part 6: Where the numbers come from and how the design is checked

### The export script

Run it from `cnn-trainer/`:

```
python src/export_hw.py            # options: --pe 16,16,8,8  --num-tv 10  --num-board 1000
```

It does the following:

1. Loads `model_state.pt` into the Brevitas model.
2. Reads the integer weights and scales, and computes the thresholds
   ([Part 2](#part-2-quantization-or-how-to-make-a-cnn-integer-only)).
3. Runs the integer-only golden model on all 10,000 test images and checks it
   against Brevitas, layer by layer.
4. Writes the files in [`hw/mem/`](../hw/mem/):

| File | Contents | Layout |
|---|---|---|
| `conv{1..4}_w.mem` | conv weights | `FOLDS*9` lines of `PE*IC*4` bits ([Step 9](#step-9-layers-3-and-4-and-folding)) |
| `conv{1..4}_t.mem` | thresholds | `OC*15` lines of 20 bits, two's complement (`fff52` = -174) |
| `fc_w.mem` | FC weights | 160 lines of 128 bits ([Step 10](#step-10-the-fully-connected-layer-and-argmax-fc_layersv)) |
| `tv/img{n}_in.mem` | test image n | 784 lines, one byte each |
| `tv/img{n}_l1.mem` .. `_l4.mem` | expected contents of ram1 to ram4 | one packed word per pixel |
| `tv/img{n}_out.mem` | expected scores and digit | 11 lines |

It also writes `hw/rtl/cnn_cfg_pkg.sv` and the board files in `hw/pynq/`.

`.mem` files are plain text: one hex number per line, which is what `$readmemh`
reads.

### The testbenches

A **testbench** is SystemVerilog code that only exists in simulation: it drives the
design's inputs and checks its outputs.

[`hw/tb/tb_cnn_core.sv`](../hw/tb/tb_cnn_core.sv) loads each test image, runs the
core, and then looks **inside** the design with hierarchical names like
`dut.u_ram1.mem` to compare every RAM with the golden model:

```systemverilog
`CHECK_RAM("conv1", dut.u_ram1.mem, exp_l1, 676)
`CHECK_RAM("pool1", dut.u_ram2.mem, exp_l2, 144)
`CHECK_RAM("conv3", dut.u_ram3.mem, exp_l3, 100)
`CHECK_RAM("pool2", dut.u_ram4.mem, exp_l4, 16)
```

Checking every layer, not just the final digit, matters. A small bug in one
layer can still give the right digit for most images; a layer-by-layer check
points at the exact layer and pixel that's wrong.

[`hw/tb/tb_cnn_axis_top.sv`](../hw/tb/tb_cnn_axis_top.sv) tests the AXI-Stream
side. It sends images with random gaps in `TVALID` and receives results with random
gaps in `TREADY`, to make sure the handshakes hold up under stalls.

Run them from PowerShell with Vivado's simulator:

```
hw\sim\run_sim.bat tb_cnn_core
hw\sim\run_sim.bat tb_cnn_axis_top
```

The expected result is one `OK` line per image, then `PASS`.

---

## Part 7: Experiments to try

Each of these teaches something. Re-run the export and both testbenches after each
change.

1. **Change the parallelism.** Run `python src/export_hw.py --pe 4,8,8,16`, then
   simulate. The cycle count printed by `tb_cnn_core` changes, but the results stay
   bit-exact. (The extreme `--pe 1,2,4,32` was used as a regression test: 146,797
   cycles.)
2. **Break the alignment on purpose.** Set `DOT_LAT = 2` in `cnn_pkg.sv` without
   touching `dot_product.sv`, and watch the testbench report mismatches. This
   shows why the delay line must match the pipeline.
3. **Remove `$signed`** in `threshold_unit.sv` and see which channels break: the
   ones with negative thresholds.
4. **Speed up layer 1.** It is the slowest layer, with only 16 multipliers. Since
   it has one input channel, you could read 2 or 3 pixels per cycle (for example
   with a wider image RAM) and process several taps at once.
5. **Overlap images.** Today only one layer is active at a time. With two copies of
   each RAM (**ping-pong buffers**), layer 1 could start on image 2 while layer 2
   works on image 1. Throughput would then be limited by the slowest layer instead
   of the sum of all layers.
6. **Count the bits.** Look at the post-synthesis utilization report in Vivado and
   find which module uses the most LUTs. (Hint: count the multipliers in the table
   in [3.7](#37-parallelism-knobs-simd-pe-and-folds).)

---

## Glossary

| Term | Meaning |
|---|---|
| Accumulator (`acc`) | The integer sum of activation x weight products for one output value |
| Activation | A value flowing between layers; here a 4-bit code 0..15 |
| Argmax | Index of the largest value |
| AXI-Stream | A simple streaming interface with `TDATA`, `TVALID`, `TREADY`, `TLAST` |
| BatchNorm | Per-channel scale and shift; folded into thresholds here |
| BRAM | Block RAM: dedicated memory blocks in the FPGA, with registered reads |
| Channel | One feature map; one of the "layers" of a 3-D activation block |
| Combinational logic | Logic without memory; output follows input |
| Critical path | The slowest register-to-register path; it sets the maximum clock speed |
| DMA | Direct memory access: hardware that copies data without the CPU |
| Dot product | Sum of element-wise products of two vectors |
| Fold | One pass over a group of `PE` output channels |
| Golden model | Trusted reference implementation (here: the Python integer model) |
| Handshake | A transfer that happens only when both valid and ready are high |
| Kernel | The small grid of weights in a convolution (3 x 3 here) |
| Latency | Cycles from input to output |
| MAC | Multiply-accumulate: one multiply and one add |
| Narrow range | Signed integers using -7..7 instead of -8..7 |
| PE | Processing element: hardware for one output channel |
| Pipeline | A computation split into stages by registers, each stage working on a different item |
| PL / PS | Programmable logic (the FPGA) / processing system (the ARM) on a Zynq |
| Popcount | Number of 1 bits in a vector |
| Quantization | Representing numbers as small integers times a scale |
| Register | Flip-flops that update on the clock edge |
| ROM | Read-only memory, here filled from `.mem` files |
| SIMD | How many input channels are multiplied in parallel |
| Slack | Spare time on the critical path; must be positive |
| Tap | One of the 9 positions of a 3 x 3 kernel |
| Threshold | Integer boundary where the 4-bit output steps up by one |
| Valid convolution | Convolution without padding: the output shrinks by kernel size - 1 |
