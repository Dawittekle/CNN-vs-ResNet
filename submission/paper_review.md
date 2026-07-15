# Paper Review: Deep Residual Learning for Image Recognition

**Paper:** Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun, *Deep Residual Learning for Image Recognition*, CVPR 2016.

![Original residual block diagram](../assets/diagrams/original_residual_block.png)

## 1. What Problem Were the Authors Trying to Solve?

Before ResNet, CNN progress was strongly tied to depth: AlexNet was deeper than older systems, VGG went deeper, and GoogLeNet went deeper again. The obvious question was: **if depth helps, why not keep stacking layers?**

The authors showed that this simple strategy eventually breaks. A deeper plain CNN can have **higher training error** than a shallower plain CNN. That is surprising because, in theory, the deeper model could copy the shallow model and make the extra layers behave like identity mappings. If that happened, the deeper model should perform at least as well as the shallower model.

The paper’s central problem is therefore not “how do we add more layers?” but:

> How do we make very deep networks easy enough for gradient descent to optimize?

The authors call the failure mode the **degradation problem**.

## 2. Why Simply Making CNNs Deeper Stops Improving Performance

Adding layers increases representational power, but it also makes the optimization landscape harder. In a plain CNN, every block must learn the full mapping from its input to its output. If the best transformation for a block is close to “just pass the input forward,” the model still has to discover that identity mapping using stacked convolutions, batch normalization, nonlinearities, and gradient descent.

ResNet changes the default behavior. Instead of forcing the layers to learn the full mapping, it gives the input a shortcut path and asks the block to learn only the correction.

That is why the paper is important: it identifies that deeper plain networks were not merely too large; they were **poorly parameterized for optimization**.

## 3. Vanishing Gradients vs. Overfitting vs. Degradation

| Concept | What it means | What you would observe |
|---|---|---|
| Vanishing gradients | Gradients become extremely small as they move backward through many layers. | Early layers learn slowly or not at all. |
| Overfitting | The model memorizes training data but generalizes poorly. | Low training error, high validation/test error. |
| Degradation problem | A deeper model trains worse than a shallower model even on the training set. | Higher training error and higher test error after adding layers. |

The key distinction is that **degradation is not overfitting**. If it were overfitting, the deeper model would fit the training set very well and fail mainly on unseen data. In the paper, the deeper plain model often has worse training error too.

The authors also argue that degradation is not simply vanishing gradients, because they use modern training tools such as batch normalization and careful initialization. The networks do learn, just not as well as the shallower counterparts.

![Trainer guide page on degradation](../assets/source_figures/guide_page-09.png)

## 4. What Is Residual Learning?

Residual learning means learning the difference between the desired output and the input.

Let:

- `x` be the input to a block
- `H(x)` be the ideal mapping the block should produce
- `F(x)` be the residual function learned by the stacked layers

Instead of directly learning:

```text
H(x)
```

ResNet learns:

```text
F(x) = H(x) - x
```

Then the block reconstructs the desired mapping with:

```text
H(x) = F(x) + x
```

In plain language: the block does not need to rebuild the whole signal. It only needs to learn what should change.

## 5. The Residual Equation

The paper defines the residual block as:

```text
y = F(x, {Wi}) + x
```

Where:

- `x` is the input activation tensor
- `F(x, {Wi})` is the residual branch, usually two or three convolutional layers
- `{Wi}` are the learned weights
- `+ x` is the shortcut connection
- `y` is the output before or after the final activation, depending on the block design

The shortcut is powerful because if the best thing for the block to do is “nothing,” then the residual branch can move toward zero:

```text
F(x) ≈ 0  ->  y ≈ x
```

So the identity mapping becomes easy by construction.

## 6. How Shortcut Connections Work

A shortcut connection carries the input around one or more weight layers and adds it to the output of those layers. In the simplest case, it has no trainable parameters.

The two paths are:

1. **Residual branch:** applies convolutions and learns `F(x)`.
2. **Shortcut branch:** passes `x` directly forward.

Then the block adds them:

```text
output = residual_branch(x) + shortcut(x)
```

This also improves gradient flow. During backpropagation, the gradient can move through the shortcut without passing through every nonlinear transformation in the residual branch.

## 7. Plain Blocks, Residual Blocks, Shortcuts, and Block Types

| Term | Meaning |
|---|---|
| Plain CNN block | A stack of convolution, normalization, and activation layers with no skip path. |
| Residual block | A block where the learned transformation is added to a shortcut path. |
| Identity shortcut | A parameter-free shortcut where `shortcut(x) = x`. |
| Projection shortcut | A learned `1×1` convolution used when shapes do not match. |
| Basic block | A residual block with two `3×3` convolutions, used in ResNet-18/34. |
| Bottleneck block | A `1×1 -> 3×3 -> 1×1` block that reduces and restores channels, used in ResNet-50/101/152. |

![Tensor shape change through a residual block](../assets/diagrams/tensor_shape_change.png)

Example shape change:

```text
input:            N × 16 × 32 × 32
residual conv 1:  N × 32 × 16 × 16   stride 2 halves width/height
residual conv 2:  N × 32 × 16 × 16
shortcut path:    N × 32 × 16 × 16   downsample + pad or projection
output:           N × 32 × 16 × 16
```

The addition is legal only when the residual path and shortcut path have the same shape.

## 8. Experiments in the Paper

The paper evaluates ResNet on several levels:

### ImageNet Classification

The authors compare plain networks and residual networks at similar depth and complexity. The most important comparison is in **Figure 4** and **Table 2**:

- 18-layer plain network: 27.94% top-1 validation error
- 34-layer plain network: 28.54% top-1 validation error
- 18-layer ResNet: 27.88% top-1 validation error
- 34-layer ResNet: 25.03% top-1 validation error

This is the “aha” result. Without residual connections, adding depth hurts. With residual connections, adding depth helps.

![Paper page with ImageNet comparison](../assets/source_figures/he_paper_page-5.png)

### Deeper ImageNet Models

The authors then scale to ResNet-50, ResNet-101, and ResNet-152 using bottleneck blocks. In **Table 3** and **Table 4**, deeper residual networks continue to improve validation error. The 152-layer single model reaches 4.49% top-5 validation error, and the ensemble reaches 3.57% top-5 test error in **Table 5**.

### CIFAR-10 Analysis

For CIFAR-10, the paper uses small residual networks with `6n + 2` weighted layers. It tests 20, 32, 44, 56, 110, and 1202-layer residual networks. In **Figure 6**, deeper plain networks degrade, while deeper residual networks train successfully. In **Table 6**, ResNet-110 reaches 6.43% CIFAR-10 error.

![Paper page with CIFAR-10 comparison](../assets/source_figures/he_paper_page-7.png)

### Object Detection

The paper also replaces VGG-style backbones with ResNet backbones in detection systems. On COCO, ResNet-101 improves detection performance substantially, showing that residual representations transfer beyond classification.

## 9. Evidence That the Method Works

The strongest evidence is the controlled comparison: same general architecture style, but one version has residual shortcuts. The residual version trains better and generalizes better.

For me, the convincing evidence is:

1. **Training error improves**, not only validation error. That means ResNet fixes optimization, not just regularization.
2. **The deeper residual model beats the shallower residual model**, while the deeper plain model loses to the shallower plain model.
3. **The effect appears on both ImageNet and CIFAR-10**, so it is not just a dataset accident.
4. **The residual block adds almost no cost** when using identity shortcuts.
5. **The idea transfers to detection**, not only classification.

## 10. Limitations and Open Questions

The paper leaves several questions open:

- It does not fully explain the exact optimization geometry that makes residual learning easier.
- Extremely deep models can still overfit small datasets; the 1202-layer CIFAR-10 model trains well but performs worse than ResNet-110.
- It focuses mostly on supervised vision tasks.
- It does not explore modern regularization, augmentation, or optimizer variants that later became common.
- It shows that residual functions often have smaller responses, but does not prove this must always happen.

## Short Reflection

The most surprising part is that the deeper plain network can be worse on the **training set**. Before reading the paper, it is tempting to think that a bigger model should at least memorize better. ResNet shows that representation power is not enough. The model must also be arranged so gradient descent can find useful solutions.

The cleverness is that the fix is small: add the input back. But conceptually, that addition changes the learning problem from “learn the whole function” to “learn the useful difference.” That idea now appears everywhere, including Transformers.

![Concept mindmap](../assets/diagrams/resnet_concept_mindmap.png)

## References

- He, Zhang, Ren, and Sun. *Deep Residual Learning for Image Recognition*, CVPR 2016.
- Nathanael C. *ResNet: A Trainer’s Guide*, supplied training material, July 10, 2026.
- TheDeepHub. “Convolutional Neural Networks: A Comprehensive Guide.” Medium.
