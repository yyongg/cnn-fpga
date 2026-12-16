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
│   │   ├── benchmark.py      # Time the model per picture (to compare with the FPGA)
│   │   └── utils.py          # Helper functions
│   ├── test_data/            # 100 MNIST test pictures, 28x28 PNG, named <index>_<label>.png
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
Images are 28x28 MNIST pictures (light digit on dark background), used as they are,
e.g. `python src/evaluate.py test_data/0000_7.png`.

### Time it

```bash
python src/benchmark.py            # every picture in test_data/; or give folders/files, --device cpu
```

Prints, for each picture, the time to load it and to classify it, then the
mean/median/min/max and the accuracy. The board prints the same table (below).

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

The accelerator itself takes 17,371 clock cycles per picture (174 us at 100 MHz,
from simulation); the rest of the FPGA's *infer* time is Python and DMA set-up on
the board's ARM CPU.

## Features

- Quantized CNN (4-bit weights and activations) trained with Brevitas
  quantization-aware training
- MNIST dataset support
- Model checkpointing and evaluation
- Custom SystemVerilog accelerator for the PYNQ-Z2, bit-exact with the integer model
