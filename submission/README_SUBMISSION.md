# Submission Index

Use these Markdown files as the final submission package.

| File | Purpose |
|---|---|
| `submission/paper_review.md` | 2–3 page review of *Deep Residual Learning for Image Recognition*. |
| `submission/implementation_report.md` | CIFAR-10 implementation, fair comparison, plots, confusion matrices, and metrics. |
| `submission/presentation_guide.md` | Speaking notes, slide flow, and likely questions. |
| `README.md` | How to install, run, test, and reproduce the experiment. |

## Verified Experiment Snapshot

| Model | Parameters | Best validation accuracy | Test accuracy | Training time |
|---|---:|---:|---:|---:|
| Plain CNN-20 | 269,722 | 54.38% | 55.15% | 16m 1s |
| Residual CNN-20 | 269,722 | 63.42% | 64.55% | 13m 18s |

All results came from the same CIFAR-10 split, augmentation, optimizer, learning-rate schedule, batch size, and number of epochs.

