# CNN Accelerator FPGA

A convolutional neural network (CNN) implementation with FPGA acceleration capabilities.

## Project Structure

```
.
├── cnn-trainer/
│   ├── data/                 # MNIST dataset (downloaded automatically)
│   ├── src/
│   │   ├── model.py          # Quantized CNN (Brevitas, 4-bit) for FINN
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

## Features

- Quantized CNN (4-bit weights and activations) trained with Brevitas
  quantization-aware training, laid out for FINN compilation to FPGA
- MNIST dataset support
- Model checkpointing and evaluation
- FPGA acceleration ready
