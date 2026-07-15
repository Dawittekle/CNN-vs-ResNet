# Presentation Guide: CNNs, ResNet, and My Experiment

## 1. Opening Hook

Start with this question:

> If a deeper neural network can represent everything a shallower one can, why can the deeper one perform worse?

That is the puzzle ResNet solves.

## 2. Slide Flow

### Slide 1 — Assignment Goal

Explain that the task has two parts:

- understand the ResNet paper
- implement and compare a plain CNN with a residual CNN on CIFAR-10

### Slide 2 — CNN Basics

Use a beginner-friendly explanation:

- A convolution is a small learnable filter sliding over an image.
- Early filters learn edges and colors.
- Deeper filters learn textures, object parts, and object-level patterns.
- Pooling or stride reduces spatial size while channels usually increase.

Reference the supplied CNN article here: it explains convolution, channels, stride, padding, pooling, flattening, and activations.

### Slide 3 — The Depth Problem

Explain:

- More layers should mean more power.
- But the ResNet paper showed that deeper plain CNNs can have higher training error.
- This is degradation, not just overfitting.

Use this line:

> Overfitting means the model does too well on training and poorly on testing. Degradation means the deeper model does worse even on training.

### Slide 4 — Residual Learning

Show the residual equation:

```text
H(x) = F(x) + x
```

Explain:

- `H(x)` is what we want the block to output.
- `x` is the input.
- `F(x)` is the difference the block learns.
- If no change is needed, `F(x)` can become close to zero.

Use `assets/diagrams/original_residual_block.png`.

### Slide 5 — Shortcut Connections

Say:

> A shortcut gives the signal a clean path forward and gives gradients a clean path backward.

Mention:

- identity shortcut: no parameters
- projection shortcut: `1×1` convolution when dimensions do not match

### Slide 6 — Paper Evidence

Use the important paper evidence:

- Figure 4: plain 34-layer network trains worse than plain 18-layer network.
- Table 2: 34-layer ResNet beats 18-layer ResNet.
- Figure 6: CIFAR-10 shows the same pattern.
- Table 6: ResNet-110 performs strongly on CIFAR-10.

Use:

- `assets/source_figures/he_paper_page-5.png`
- `assets/source_figures/he_paper_page-7.png`

### Slide 7 — My Implementation

Explain the two models:

- Plain CNN-20: stacked convolution blocks.
- Residual CNN-20: same structure, but residual blocks add shortcut connections.

Important standout point:

> Both models have exactly 269,722 trainable parameters.

This makes the comparison fair.

### Slide 8 — Results

Show the table:

| Model | Parameters | Test accuracy |
|---|---:|---:|
| Plain CNN-20 | 269,722 | 55.15% |
| Residual CNN-20 | 269,722 | 64.55% |

Then say:

> The residual model improved test accuracy by 9.40 percentage points under the same setup.

Use:

- `assets/results/accuracy_curves.png`
- `assets/results/loss_curves.png`

### Slide 9 — Confusion Matrix

Show both confusion matrices:

- `assets/results/confusion_matrix_plain.png`
- `assets/results/confusion_matrix_residual.png`

Explain:

- The diagonal means correct predictions.
- Residual CNN has a stronger diagonal.
- Confusions remain between visually similar classes.

### Slide 10 — Final Takeaway

End with:

> ResNet’s breakthrough was not simply making networks deeper. It made depth trainable by making identity mappings easy.

## 3. Likely Questions and Answers

### Q1. Did you import pretrained ResNet?

No. The residual block was implemented manually in `src/models.py`.

### Q2. Why are the parameter counts the same?

Because the residual model uses Option-A shortcuts for CIFAR-10. The shortcut downsamples and pads without trainable weights.

### Q3. Is degradation the same as overfitting?

No. Overfitting has low training error and high test error. Degradation has worse training error after adding depth.

### Q4. Why does the shortcut help gradients?

The output is `F(x) + x`, so the derivative includes a direct path from output back to input. This reduces the chance that all gradient information must pass through many nonlinear layers.

### Q5. Why is your accuracy lower than the paper’s CIFAR-10 result?

The verified run here used only 3 CPU epochs to prove the end-to-end pipeline. The paper trains much longer with a carefully tuned schedule. The code supports longer GPU runs with the same command structure.

### Q6. What is the most important evidence from your experiment?

The residual CNN achieved higher accuracy with the same number of parameters, same data, same optimizer, and same training duration.

## 4. One-Minute Summary

ResNet solves a training problem in deep CNNs. Plain deep networks can degrade, meaning adding layers makes training error worse. Residual learning changes each block from learning a full mapping `H(x)` to learning a correction `F(x)` around the input, so `H(x) = F(x) + x`. This makes identity mappings easy and improves gradient flow. In my CIFAR-10 experiment, the residual CNN and plain CNN had the same 269,722 parameters, but the residual model reached 64.55% test accuracy compared with 55.15% for the plain model.

