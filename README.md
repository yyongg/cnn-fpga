# CNN Accelerator FPGA

A 4-bit quantized CNN for MNIST, trained in PyTorch (Brevitas) and run on a
hand-written SystemVerilog accelerator on the PYNQ-Z2 FPGA board.

| | |
|---|---|
| Test accuracy (PyTorch = integer model = hardware) | 99.35% |
| Accelerator latency | 17,370 cycles/image (174 µs at 100 MHz) |
| Resources (xc7z020, full overlay) | 31.5k LUT (59%), 15.5k FF, 33.5 BRAM36, 0 DSP |

## How it works

Every layer runs on the same engine. It reads one input pixel per cycle (all
channels packed in one RAM word) and computes several output channels in
parallel. BatchNorm and the 4-bit ReLU become 15 integer thresholds per channel,
so the hardware only adds and compares. Everything stays in on-chip memory:

```
image -> conv1 -> conv2 -> pool -> conv3 -> conv4 -> pool -> fc -> digit
```

## Project structure

```
cnn-trainer/
  src/            model, training, prediction, PC benchmark, hardware export
  test_data/      100 MNIST test pictures, named <index>_<label>.png
  model_state.pt  trained weights
hw/
  rtl/            SystemVerilog accelerator (cnn_accel.v is the Vivado top)
  tb/             testbenches
  mem/            weight/threshold ROMs and test vectors (from export_hw.py)
  sim/            run_sim.bat: run a testbench with xsim
  vivado/         build.tcl: block design and bitstream
  pynq/           board files: bitstream, driver (cnn_pynq.py), demo notebook
media/            timing plots
```

## Usage

```bash
pip install -r requirements.txt
cd cnn-trainer
```

| Step | Command |
|---|---|
| Train | `python src/train.py [epochs]` |
| Predict one picture | `python src/evaluate.py test_data/0000_7.png` |
| Time on the PC | `python src/benchmark.py` |
| Export to hardware | `python src/export_hw.py` |

Pictures are 28x28 MNIST images (light digit on dark background).
`export_hw.py` checks the integer model against PyTorch, then writes the ROMs and
test vectors to `hw/mem/` and the board files to `hw/pynq/`.

### Simulate and build (Vivado)

```bat
hw\sim\run_sim.bat tb_cnn_core        & rem every layer vs the Python model
hw\sim\run_sim.bat tb_cnn_axis_top    & rem AXI-Stream top with back-pressure
vivado -mode batch -source hw/vivado/build.tcl
```

The build needs the PYNQ-Z2 board files (Vivado > Tools > Vivado Store > Boards)
and writes `hw/pynq/cnn_accel.bit` and `.hwh`. Set `VIVADO_BIN` if Vivado is not
in `C:\AMDDesignTools\2026.2\Vivado\bin`, and `CNN_BUILD_DIR` to build outside
`hw/vivado/build/`.

### Run on the board

Copy the board files and test pictures over (password `xilinx`):

```bash
scp -r hw/pynq xilinx@<board>:/home/xilinx/jupyter_notebooks/cnn
scp -r cnn-trainer/test_data xilinx@<board>:/home/xilinx/jupyter_notebooks/cnn/test_data
```

- **Jupyter:** open `http://<board>:9090`, then run `cnn/cnn_demo.ipynb`. It
  checks the hardware, times the test pictures, and lets you upload your own.
- **SSH:** in `~/jupyter_notebooks/cnn`, run `sudo python3 cnn_pynq.py` for the
  hardware check, or `sudo python3 cnn_pynq.py test_data` to time every picture.

## PC vs FPGA

`benchmark.py` on the PC and `cnn_pynq.py` on the board time the same 100
pictures with the same code. Mean per picture (both 100% correct):

| | load PNG | infer | total |
|---|---|---|---|
| PC: PyTorch, Intel CPU (16 threads) | 458 µs | 3,276 µs | 3,735 µs |
| FPGA: PYNQ-Z2 (accelerator alone: 174 µs) | 2,384 µs | 293 µs | 2,677 µs |

Inference is about **11x faster** on the FPGA. From file to answer it is about
1.4x faster, because loading the PNG is slow on the board's 650 MHz ARM CPU.

| PC | FPGA |
|---|---|
| ![PC predictions and timings](media/inference_timings_pc.png) | ![FPGA predictions and timings](media/inference_timings_fpga_new.png) |
