# Implementation Report: Plain CNN vs Residual CNN on CIFAR-10

## Objective

The assignment asks for two image classification models trained and evaluated fairly on CIFAR-10:

1. A **plain CNN** without residual connections.
2. A **CNN with hand-written residual blocks**, not an imported pretrained ResNet.

The purpose is not just accuracy. The goal is to understand whether shortcut connections make a deeper CNN easier to optimize.

## Design Choice

I implemented a CIFAR-style 20-layer network inspired by the ResNet paper’s CIFAR-10 setup:

```text
stem:   3×3 conv, 16 channels
stage1: 3 blocks, 16 channels, 32×32 feature maps
stage2: 3 blocks, 32 channels, 16×16 feature maps
stage3: 3 blocks, 64 channels, 8×8 feature maps
head:   global average pooling + linear classifier
```

The plain and residual models use the same depth, channel widths, classifier head, preprocessing, and training setup.

## Model 1: Plain CNN

The plain block is:

```text
3×3 Conv -> BatchNorm -> ReLU -> 3×3 Conv -> BatchNorm -> ReLU
```

There is no shortcut path. Each block must learn the complete transformation from input to output.

Source: `src/models.py`

## Model 2: Residual CNN

The residual block is:

```text
residual = Conv3×3 -> BatchNorm -> ReLU -> Conv3×3 -> BatchNorm
output   = ReLU(residual + shortcut(input))
```

When shapes match, the shortcut is the identity. When spatial size changes and channels increase, the implementation uses **Option A** from the CIFAR-10 ResNet paper setup: stride slicing plus zero-padding. This keeps the shortcut parameter-free.

That is why both models have exactly the same number of trainable parameters.

![Residual block](../assets/diagrams/original_residual_block.png)

## Tensor Shape Trace

Both models transform CIFAR-10 images as follows:

| Layer | Output shape |
|---|---|
| Input | `N × 3 × 32 × 32` |
| Stem | `N × 16 × 32 × 32` |
| Stage 1 | `N × 16 × 32 × 32` |
| Stage 2 | `N × 32 × 16 × 16` |
| Stage 3 | `N × 64 × 8 × 8` |
| Global average pool | `N × 64 × 1 × 1` |
| Classifier | `N × 10` |

![Tensor shape change](../assets/diagrams/tensor_shape_change.png)

## Fair Experimental Setup

| Setting | Value |
|---|---|
| Dataset | CIFAR-10 |
| Train/validation split | 45,000 / 5,000 |
| Test set | 10,000 official CIFAR-10 test images |
| Preprocessing | Normalize by CIFAR-10 mean/std |
| Augmentation | Random crop after 4-pixel reflection padding + random horizontal flip |
| Batch size | 256 |
| Optimizer | SGD with Nesterov momentum |
| Momentum | 0.9 |
| Weight decay | 0.0001 |
| Initial learning rate | 0.1 |
| Epochs | 3 verified CPU benchmark epochs |
| Device | CPU-only PyTorch in this environment |
| Random seed | 42 |

For GPU training, the same code can run longer with `--epochs 20` or more.

## Final Results

| Model | Trainable parameters | Best validation accuracy | Test accuracy | Training time |
|---|---:|---:|---:|---:|
| Plain CNN-20 | 269,722 | 54.38% | 55.15% | 16m 1s |
| Residual CNN-20 | 269,722 | 63.42% | 64.55% | 13m 18s |

The residual model improves test accuracy by:

```text
64.55% - 55.15% = 9.40 percentage points
```

This is a strong result because both models have the same trainable parameter count.

## Training Curves

![Accuracy curves](../assets/results/accuracy_curves.png)

![Loss curves](../assets/results/loss_curves.png)

The residual model learns faster from the first epoch and maintains a higher validation accuracy. This mirrors the paper’s main observation: shortcut connections make the deeper model easier to optimize.

## Parameter Count

![Parameter count](../assets/results/parameter_counts.png)

Both models have:

```text
269,722 trainable parameters
```

The equality is intentional. Since the residual model uses parameter-free Option-A shortcuts, its gain is not caused by having more weights.

## Confusion Matrices

### Plain CNN

![Plain confusion matrix](../assets/results/confusion_matrix_plain.png)

### Residual CNN

![Residual confusion matrix](../assets/results/confusion_matrix_residual.png)

The residual model improves the diagonal strength of the confusion matrix, meaning more examples are correctly classified. The hardest classes remain visually similar categories such as cats/dogs and birds/deer, which is expected for CIFAR-10.

## Important Code Walkthrough

### Data Pipeline

`src/cifar10_data.py` handles:

- CIFAR-10 loading
- train/validation splitting
- normalization
- random crop and horizontal flip augmentation
- PyTorch `DataLoader` creation

The augmentation mirrors the original paper’s CIFAR-10 strategy: pad by 4 pixels, crop back to `32×32`, and randomly flip.

### Residual Block

`src/models.py` contains `BasicResidualBlock`. The core idea is:

```python
residual = self.relu(self.bn1(self.conv1(x)))
residual = self.bn2(self.conv2(residual))
out = residual + self.shortcut(x)
return self.relu(out)
```

This implements:

```text
y = F(x) + x
```

or, when dimensions change:

```text
y = F(x) + shortcut(x)
```

### Option-A Shortcut

For CIFAR-10, the original paper uses parameter-free shortcuts. In this project, `OptionAShortcut` downsamples spatial dimensions by slicing and pads missing channels with zeros.

That means the shortcut matches the residual branch shape without adding trainable parameters.

### Training Loop

`src/train.py` trains both models with the same configuration. It saves:

- training histories
- checkpoints
- final test accuracy
- confusion matrices
- loss and accuracy curves
- parameter comparison plot
- Markdown comparison table

### Tests

`tests/test_models.py` checks model behavior before training:

- output shape is correct
- residual downsampling shape is correct
- zero residual branch behaves like identity for nonnegative inputs
- plain and residual models have equal parameter counts

## How to Run

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run tests:

```bash
python3 -m pytest -q
```

Train both models:

```bash
python3 -m src.train --epochs 3 --batch-size 256 --output-dir runs/cifar10_cpu_benchmark
```

Run a stronger GPU experiment:

```bash
python3 -m src.train --epochs 20 --batch-size 128 --output-dir runs/cifar10_gpu_20_epochs
```

## Conclusion

The experiment supports the ResNet paper’s main claim. The residual model is not better because it has more parameters; it has the same parameter count as the plain model. It is better because the shortcut path changes the optimization problem. Instead of forcing every block to learn a full transformation, the residual block learns a correction around an identity path.

