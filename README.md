# CNN Accelerator FPGA

A 4-bit quantized CNN for MNIST, trained in PyTorch (Brevitas) and run on a
hand-written SystemVerilog accelerator on the PYNQ-Z2 FPGA board.

## Project Structure

```
.
├── cnn-trainer/
│   ├── data/                 # MNIST dataset (downloaded automatically)
│   ├── src/
│   │   ├── model.py          # Quantized CNN (Brevitas, 4-bit)
│   │   ├── data_loader.py    # MNIST data loading
│   │   ├── train.py          # Training script
│   │   ├── evaluate.py       # Single-image inference
│   │   ├── benchmark.py      # Time the model per picture (to compare with the FPGA)
│   │   ├── export_hw.py      # Integer model, ROM files and test vectors for the hardware
│   │   └── utils.py          # Helper functions
│   ├── test_data/            # 100 MNIST test pictures, 28x28 PNG, named <index>_<label>.png
│   └── model_state.pt        # Saved model weights
├── hw/
│   ├── rtl/                  # SystemVerilog accelerator (cnn_accel.v is the Vivado top)
│   ├── tb/                   # Testbenches: tb_cnn_core, tb_cnn_axis_top
│   ├── mem/                  # Weight/threshold ROMs and test vectors (from export_hw.py)
│   ├── sim/run_sim.bat       # Compile and run a testbench with xsim
│   ├── vivado/build.tcl      # Block design and bitstream build
│   └── pynq/                 # Board files: bitstream, driver (cnn_pynq.py), demo notebook
├── media/                    # Timing plots: PC, FPGA before and after the driver rewrite
├── requirements.txt          # Project dependencies
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run from the `cnn-trainer/` directory.

### Train

```bash
python src/train.py [epochs]   # default: 10 epochs
```

Saves weights to `model_state.pt` and the loss curve to `training_loss_curve.png`.

### Predict

```bash
python src/evaluate.py <image_path>
```

Prints the predicted digit and saves `<image>_prediction.png` next to the input.
Images are 28x28 MNIST pictures (light digit on dark background), used as they are,
e.g. `python src/evaluate.py test_data/0000_7.png`.

### Time it

```bash
python src/benchmark.py            # every picture in test_data/; or give folders/files, --device cpu
```

Prints, for each picture, the time to load it and to classify it, then the
mean/median/min/max and the accuracy. The board prints the same table (below).
It also saves a grid of the first 24 pictures with each prediction and its time
to `media/inference_timings_pc.png`, the same layout as the board's notebook
(`--plot <file>` to save it elsewhere, `--show` to open a window).

## FPGA accelerator (PYNQ-Z2)

A hand-written SystemVerilog accelerator runs the quantized network entirely in
on-chip memory. Every layer is the same engine: read one input pixel (all channels
packed in one RAM word), multiply-accumulate against `PE` output channels in
parallel, and compare the sum with 15 per-channel thresholds. Those thresholds
replace BatchNorm and the 4-bit ReLU. The FC layer produces 10 integer scores
and the argmax.

```
image -> conv1 -> RAM -> conv2 -> pool -> RAM -> conv3 -> RAM -> conv4 -> pool -> RAM -> fc -> digit
```

| | |
|---|---|
| Test accuracy (Brevitas = integer model = hardware) | 99.35% |
| Latency | 17,370 cycles/image (about 174 µs at 100 MHz) |
| Resources (xc7z020, out-of-context, after routing) | 30.2k LUT (57%), 13.5k FF, 31.5 BRAM36, 0 DSP |
| Resources (full overlay with PS, DMA and interconnect) | 31.5k LUT (59%), 15.5k FF, 33.5 BRAM36, 0 DSP |
| Timing at 100 MHz (after routing) | +0.71 ns slack |

### 1. Export the integer model

```bash
cd cnn-trainer
python src/export_hw.py            # optional: --pe 16,16,8,8 --num-tv 10
```

Checks that the integer-only model matches Brevitas on the MNIST test set, then
writes the ROM files and test vectors to `hw/mem/`, `hw/rtl/cnn_cfg_pkg.sv`
(parallelism per layer), and the board files in `hw/pynq/`.

### 2. Simulate (Vivado xsim)

```bat
hw\sim\run_sim.bat tb_cnn_core       & rem every layer's RAM vs the Python model
hw\sim\run_sim.bat tb_cnn_axis_top   & rem AXI-Stream top with random back-pressure
```

Set `VIVADO_BIN` if Vivado is not in `C:\AMDDesignTools\2026.2\Vivado\bin`.

### 3. Build the bitstream

```bash
vivado -mode batch -source hw/vivado/build.tcl
```

Needs the PYNQ-Z2 board files (Vivado > Tools > Vivado Store > Boards).
Writes `hw/pynq/cnn_accel.bit` and `cnn_accel.hwh`. The Vivado project goes to
`hw/vivado/build/`; set `CNN_BUILD_DIR` to put it elsewhere (for example when that
project is open in the Vivado GUI, or to keep it out of a OneDrive folder).

### 4. Run on the board

Connect the board to the PC with Ethernet. With Windows connection sharing on
the PC's Ethernet port the board gets an address such as `192.168.137.14`
(see `Get-NetNeighbor -InterfaceAlias Ethernet`); otherwise it is `192.168.2.99`
and the PC needs an address like `192.168.2.1`. Copy `hw/pynq/` and the test
pictures to it (password `xilinx`):

```bash
scp -r hw/pynq xilinx@<board>:/home/xilinx/jupyter_notebooks/cnn
scp -r cnn-trainer/test_data xilinx@<board>:/home/xilinx/jupyter_notebooks/cnn/test_data
```

- **In the browser:** open Jupyter at `http://<board>:9090` (password `xilinx`),
  open `cnn/cnn_demo.ipynb` and run all cells. It checks the hardware on the saved
  MNIST test images, times every picture in `test_data/`, shows them with the
  FPGA's answers, and lets you upload pictures to see the prediction, the
  confidence for each digit and the time taken.
- **On the command line** (`ssh xilinx@<board>`, then `cd ~/jupyter_notebooks/cnn`):
  `sudo python3 cnn_pynq.py` is the hardware check; `sudo python3 cnn_pynq.py test_data`
  times every picture.

### PC vs FPGA

`benchmark.py` on the PC and `cnn_pynq.py test_data` on the board time the same
pictures with the same function (`time_pictures` in `cnn_pynq.py`):

| column | what it measures |
|---|---|
| load  | read the PNG into a 28x28 array |
| infer | array -> digit. PC: PyTorch forward pass. FPGA: Python + DMA + accelerator |
| total | load + infer: from the file to the recognised digit |

The accelerator itself takes 17,370 clock cycles per picture (174 µs at 100 MHz),
read from its own cycle counter (`tb_cnn_core` prints 17,371 because it also
counts the `done` cycle). The rest of the FPGA's *infer* time is Python and DMA
set-up on the board's ARM CPU.

Measured on the 100 pictures in `test_data/` (mean per picture, 100% correct on both):

| | load | infer | total | accelerator alone |
|---|---|---|---|---|
| PC, PyTorch on the CPU (Intel, 16 threads) | 458 µs | 3,276 µs | 3,735 µs | |
| FPGA, `predict()` (DMA registers written directly) | 2,384 µs | 293 µs | 2,677 µs | 174 µs |
| FPGA, `predict_pynq()` (PYNQ's DMA driver) | | about 1,610 µs | | 174 µs |

With the pixel transfer included the accelerator takes 18,154 cycles (182 µs): the
DMA delivers one byte per clock. Loading the PNG is slow on the board's 650 MHz
ARM, so from file to answer the FPGA is about 1.4x faster than the PC, and
inference alone is about 11x faster.

PC (`benchmark.py`, PyTorch on the CPU, about 2.5–3.5 ms per picture):

![PC predictions on test_data with the time each forward pass took](media/inference_timings_pc.png)

FPGA (`predict()`, about 0.29 ms per picture):

![FPGA predictions on test_data with the time each predict() call took](media/inference_timings_fpga_new.png)

### Before and after: removing the software overhead

The first board version used PYNQ's Python DMA driver (`dma.sendchannel.transfer()`
and `wait()`) with cached buffers. Those buffers had to be flushed before every
send and invalidated after every receive. Each picture took about 1.7–2.1 ms, and
less than 0.2 ms of that was the accelerator:

![Old FPGA timings, PYNQ's DMA driver: about 1.7-2.1 ms per picture](media/inference_timings_fpga_old.png)

Two changes brought it down:

- **A cycle counter in the RTL.** `cnn_axis_top` counts the clock cycles of each
  run and sends them back after the scores and the digit (word 11: the network
  alone; word 12: from the first pixel in to the result out). The accelerator's
  time is now measured on the board instead of taken from simulation. It showed
  that the hardware takes 174 µs, so almost all of the 1.7 ms was software.
- **Direct DMA register access.** `predict()` writes the buffer addresses and
  lengths straight into the AXI DMA's MM2S (send) and S2MM (receive) registers and
  polls their status registers until both channels are idle. It skips PYNQ's
  driver layer entirely. The buffers are uncached, so there is no flush or
  invalidate, and the input pixels are prepared with a single `bytes.translate`
  lookup instead of NumPy calls.

| | old: PYNQ driver (`predict_pynq()`) | new: direct registers (`predict()`) |
|---|---|---|
| infer per picture, 1,000-image hardware check | 1,610 µs | 263 µs |
| infer per picture, `test_data/` plot | 1,720–2,100 µs | 285–395 µs (mean 293) |
| accelerator alone (cycle counter) | 174 µs | 174 µs |
| software overhead | about 1,440 µs | about 90–120 µs |

That makes each picture about 6x faster. The remaining ~0.1 ms is the Python call
itself, a handful of register writes and reads, and unpacking the 13 output words.
Both drivers are still in `cnn_pynq.py`. `sudo python3 cnn_pynq.py` runs both on
the 1,000 saved MNIST test images: both get 99.10% right, and both give the same
answers as the PC's integer model.

## Features

- Quantized CNN (4-bit weights and activations) trained with Brevitas
  quantization-aware training
- MNIST dataset support
- Model checkpointing and evaluation
- Custom SystemVerilog accelerator for the PYNQ-Z2, bit-exact with the integer model
