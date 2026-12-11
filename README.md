# CNN Accelerator FPGA

A convolutional neural network (CNN) implementation with FPGA acceleration capabilities.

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
│   │   └── utils.py          # Helper functions
│   └── model_state.pt        # Saved model weights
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
Images should be dark digits on a light background; they are inverted to match MNIST.

## FPGA accelerator (PYNQ-Z2)

A hand-written SystemVerilog accelerator runs the quantized network entirely in
on-chip memory. Every layer is the same engine: read one input pixel (all channels
packed in one RAM word), multiply-accumulate against `PE` output channels in
parallel, and compare the sum with 15 per-channel thresholds. Those thresholds
replace BatchNorm and the 4-bit ReLU. The FC layer produces 10 integer scores
and the argmax.

For a beginner-friendly walk-through of every module, from input to output,
see [docs/accelerator_tutorial.md](docs/accelerator_tutorial.md).

```
image -> conv1 -> RAM -> conv2 -> pool -> RAM -> conv3 -> RAM -> conv4 -> pool -> RAM -> fc -> digit
```

| | |
|---|---|
| Test accuracy (Brevitas = integer model = hardware) | 99.35% |
| Latency | 17,377 cycles/image (about 174 µs at 100 MHz) |
| Resources (xc7z020, out-of-context, after routing) | 30.2k LUT (57%), 13.5k FF, 31.5 BRAM36, 0 DSP |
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
Writes `hw/pynq/cnn_accel.bit` and `cnn_accel.hwh`.

### 4. Run on the board

Copy `hw/pynq/` to the PYNQ-Z2 and run `sudo python3 cnn_pynq.py`. It runs the
saved MNIST test images and reports accuracy, or classifies one image with
`sudo python3 cnn_pynq.py digit.png`.

## Features

- Quantized CNN (4-bit weights and activations) trained with Brevitas
  quantization-aware training
- MNIST dataset support
- Model checkpointing and evaluation
- Custom SystemVerilog accelerator for the PYNQ-Z2, bit-exact with the integer model
