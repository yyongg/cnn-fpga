# CNN Accelerator FPGA

A convolutional neural network (CNN) implementation with FPGA acceleration capabilities for computer architecture coursework.

## Project Structure

```
.
├── train_data/           # MNIST dataset (downloaded automatically)
├── test_data/            # Directory to store test images
├── src/
│   ├── model.py          # CNN model definition
│   ├── data_loader.py    # Data loading logic
│   ├── train.py          # Model training script
│   ├── evaluate.py       # Model evaluation and inference
│   └── utils.py          # Helper functions
├── model_state.pt        # Saved model weights
├── requirements.txt      # Project dependencies
└── README.md             # Project documentation
```

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training the Model
```bash
python src/train.py
```

### Evaluating the Model
```bash
python src/evaluate.py
```

## Features

- CNN-based image classification
- MNIST dataset support
- Model checkpointing and evaluation
- FPGA acceleration ready
