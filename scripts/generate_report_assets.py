from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
DIAGRAMS = ROOT / "assets" / "diagrams"
SOURCE_FIGURES = ROOT / "assets" / "source_figures"


def box(ax, xy, width, height, text, color="#EAF2FF"):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.03,rounding_size=0.05",
        facecolor=color,
        edgecolor="#2F4B7C",
        linewidth=1.6,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", fontsize=11)


def arrow(ax, start, end, color="#334E68", connectionstyle="arc3,rad=0.0"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=1.7,
            color=color,
            connectionstyle=connectionstyle,
        )
    )


def residual_block_diagram() -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    box(ax, (0.4, 2.0), 1.0, 0.8, "x\ninput", "#FFF4E5")
    box(ax, (2.0, 2.0), 1.4, 0.8, "3×3 Conv\nBN + ReLU")
    box(ax, (4.1, 2.0), 1.4, 0.8, "3×3 Conv\nBN")
    box(ax, (6.2, 2.0), 0.9, 0.8, "+", "#E6FFFA")
    box(ax, (7.7, 2.0), 1.1, 0.8, "ReLU")
    box(ax, (9.2, 2.0), 0.6, 0.8, "y", "#FFF4E5")
    arrow(ax, (1.4, 2.4), (2.0, 2.4))
    arrow(ax, (3.4, 2.4), (4.1, 2.4))
    arrow(ax, (5.5, 2.4), (6.2, 2.4))
    arrow(ax, (7.1, 2.4), (7.7, 2.4))
    arrow(ax, (8.8, 2.4), (9.2, 2.4))
    arrow(ax, (1.0, 2.85), (6.65, 2.85), color="#D1495B", connectionstyle="arc3,rad=-0.35")
    ax.text(3.6, 4.2, "identity shortcut: passes x around the residual branch", ha="center", color="#B83242", fontsize=11)
    ax.text(4.0, 1.2, "Residual branch learns F(x)", ha="center", fontsize=12, fontweight="bold")
    ax.text(6.65, 1.45, "y = F(x) + x", ha="center", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(DIAGRAMS / "original_residual_block.png", dpi=180)
    plt.close(fig)


def shape_change_diagram() -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    entries = [
        ((0.3, 2.0), "Input\nN×16×32×32", "#FFF4E5"),
        ((2.1, 2.0), "Conv stride 2\nN×32×16×16", "#EAF2FF"),
        ((4.2, 2.0), "Conv stride 1\nN×32×16×16", "#EAF2FF"),
        ((6.3, 2.0), "Shortcut A\nslice + zero-pad\nN×32×16×16", "#F0FFF4"),
        ((8.3, 2.0), "Add + ReLU\nN×32×16×16", "#E6FFFA"),
    ]
    for xy, text, color in entries:
        box(ax, xy, 1.4, 0.95, text, color)
    for start_x, end_x in [(1.7, 2.1), (3.5, 4.2), (5.6, 6.3), (7.7, 8.3)]:
        arrow(ax, (start_x, 2.48), (end_x, 2.48))
    ax.text(5.0, 3.8, "Downsampling residual block: spatial size halves, channels double", ha="center", fontsize=13, fontweight="bold")
    ax.text(5.0, 1.25, "The two paths must end with the same shape before element-wise addition.", ha="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(DIAGRAMS / "tensor_shape_change.png", dpi=180)
    plt.close(fig)


def concept_mindmap() -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")
    edges = [
        ((5.0, 3.5), (1.45, 5.85)),
        ((5.0, 3.5), (1.65, 3.35)),
        ((5.0, 3.5), (4.75, 0.95)),
        ((5.0, 3.5), (8.45, 3.35)),
        ((5.0, 3.5), (8.15, 5.85)),
    ]
    for start, end in edges:
        ax.plot([start[0], end[0]], [start[1], end[1]], color="#334E68", linewidth=1.7, alpha=0.65, zorder=0)
    box(ax, (4.0, 3.0), 2.0, 1.0, "ResNet\ncore idea", "#E6FFFA")
    nodes = [
        ((0.5, 5.4), "Problem\nDegradation", "#FFE8E8"),
        ((0.7, 2.9), "Reframe\nlearn F(x)", "#FFF4E5"),
        ((3.8, 0.5), "Shortcut\nidentity path", "#F0FFF4"),
        ((7.5, 2.9), "Training\nbetter gradients", "#EAF2FF"),
        ((7.2, 5.4), "Evidence\nFigure 4, 6\nTables 2, 6", "#F4E8FF"),
    ]
    for xy, text, color in nodes:
        box(ax, xy, 1.9, 0.9, text, color)
    ax.text(5.0, 6.65, "Concept Map: Why residual learning matters", ha="center", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(DIAGRAMS / "resnet_concept_mindmap.png", dpi=180)
    plt.close(fig)


def export_pdf_pages() -> None:
    SOURCE_FIGURES.mkdir(parents=True, exist_ok=True)
    commands = [
        [
            "pdftoppm",
            "-png",
            "-r",
            "140",
            "-f",
            "1",
            "-l",
            "1",
            str(ROOT / "He_Deep_Residual_Learning_CVPR_2016_paper (2).pdf"),
            str(SOURCE_FIGURES / "he_paper_page"),
        ],
        [
            "pdftoppm",
            "-png",
            "-r",
            "140",
            "-f",
            "5",
            "-l",
            "8",
            str(ROOT / "He_Deep_Residual_Learning_CVPR_2016_paper (2).pdf"),
            str(SOURCE_FIGURES / "he_paper_page"),
        ],
        [
            "pdftoppm",
            "-png",
            "-r",
            "140",
            "-f",
            "9",
            "-l",
            "12",
            str(ROOT / "resnet_trainers_guide.pdf"),
            str(SOURCE_FIGURES / "guide_page"),
        ],
    ]
    for command in commands:
        subprocess.run(command, check=True)


def main() -> None:
    DIAGRAMS.mkdir(parents=True, exist_ok=True)
    residual_block_diagram()
    shape_change_diagram()
    concept_mindmap()
    export_pdf_pages()


if __name__ == "__main__":
    main()
