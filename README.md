# CNN vs ResNet on CIFAR-10

This project answers the **CNN and ResNet Training** assignment with a from-scratch PyTorch implementation of:

- a plain CNN with no shortcut connections
- a residual CNN using a hand-written residual block

The experiment uses CIFAR-10, the same preprocessing, the same augmentation, the same optimizer, and the same epoch count for both models.

## Project Structure

```text
.
├── assets/
│   ├── diagrams/          # original diagrams made for the report
│   ├── results/           # verified experiment plots
│   └── source_figures/    # page screenshots from the supplied PDFs
├── docs/                  # learning notes, ignored by git as requested
├── scripts/
│   └── generate_report_assets.py
├── src/
│   ├── cifar10_data.py
│   ├── models.py
│   ├── train.py
│   ├── utils.py
│   └── visualize.py
├── submission/            # Markdown files to submit/read
├── tests/
│   └── test_models.py
└── requirements.txt
```

## Quick Start

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 -m src.train --epochs 3 --batch-size 256 --output-dir runs/cifar10_cpu_benchmark
```

The dataset is loaded from `data/cifar-10-batches-py` if already present. If it is missing, the script downloads CIFAR-10 from configured mirrors.

## Reproduce the Submitted Run

```bash
python3 -m src.train \
  --epochs 3 \
  --batch-size 256 \
  --lr 0.1 \
  --num-workers 2 \
  --output-dir runs/cifar10_cpu_benchmark
```

Verified on this machine with CPU-only PyTorch:

| Model | Parameters | Best validation accuracy | Test accuracy | Training time |
|---|---:|---:|---:|---:|
| Plain CNN-20 | 269,722 | 54.38% | 55.15% | 16m 1s |
| Residual CNN-20 | 269,722 | 63.42% | 64.55% | 13m 18s |

For a stronger accuracy run on GPU, increase `--epochs` to `20` or more.

## Main Deliverables

- `submission/paper_review.md` — paper review answering all assignment questions.
- `submission/implementation_report.md` — model design, setup, results, curves, confusion matrices.
- `submission/presentation_guide.md` — beginner-friendly presentation script and Q&A prep.
- `docs/` — deeper private learning notes, ignored by git as requested.

## Validation

```bash
python3 -m pytest -q
```

The tests verify:

- both models produce `N × 10` logits for CIFAR-10
- the residual block handles downsampling correctly
- a zero residual branch preserves the identity path for nonnegative inputs
- the plain and Option-A residual models have the same trainable parameter count

