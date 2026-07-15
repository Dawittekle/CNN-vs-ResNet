from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .cifar10_data import CIFAR10_CLASSES, DataConfig, build_dataloaders
from .models import MODEL_SPECS, build_model, shape_trace
from .utils import Timer, count_trainable_parameters, ensure_dir, format_seconds, resolve_device, save_json, set_seed
from .visualize import plot_confusion_matrix, plot_metric_curves, plot_parameter_bar


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 20
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 1e-4
    val_size: int = 5_000
    seed: int = 42
    num_workers: int = 2
    blocks_per_stage: int = 3
    base_channels: int = 16
    shortcut: str = "A"
    data_dir: Path = Path("data")
    output_dir: Path = Path("runs/cifar10_experiment")
    device: str = "auto"
    limit_train: int | None = None
    limit_val: int | None = None
    limit_test: int | None = None


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> int:
    predictions = logits.argmax(dim=1)
    return int((predictions == labels).sum().item())


def run_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    desc: str = "",
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    progress = tqdm(loader, desc=desc, leave=False)
    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += accuracy_from_logits(logits.detach(), labels)
        total_examples += batch_size
        progress.set_postfix(loss=total_loss / total_examples, acc=total_correct / total_examples)

    return total_loss / total_examples, total_correct / total_examples


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for images, labels in tqdm(loader, desc="test", leave=False):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(labels.numpy())
    return np.concatenate(predictions), np.concatenate(targets)


def train_one_model(
    model_name: str,
    loaders: dict[str, DataLoader[tuple[torch.Tensor, int]]],
    config: TrainConfig,
    device: torch.device,
) -> dict[str, object]:
    set_seed(config.seed)
    model = build_model(
        model_name,
        blocks_per_stage=config.blocks_per_stage,
        base_channels=config.base_channels,
        shortcut=config.shortcut,  # type: ignore[arg-type]
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
        nesterov=True,
    )
    milestones = sorted({max(1, int(config.epochs * 0.5)), max(1, int(config.epochs * 0.75))})
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)

    best_state = copy.deepcopy(model.state_dict())
    best_val_accuracy = 0.0
    history: list[dict[str, float]] = []
    trainable_parameters = count_trainable_parameters(model)

    with Timer() as timer:
        for epoch in range(1, config.epochs + 1):
            train_loss, train_accuracy = run_epoch(
                model,
                loaders["train"],
                criterion,
                device,
                optimizer=optimizer,
                desc=f"{model_name} epoch {epoch}/{config.epochs}",
            )
            val_loss, val_accuracy = run_epoch(
                model,
                loaders["val"],
                criterion,
                device,
                optimizer=None,
                desc=f"{model_name} val {epoch}/{config.epochs}",
            )
            scheduler.step()
            entry = {
                "epoch": float(epoch),
                "learning_rate": float(scheduler.get_last_lr()[0]),
                "train_loss": float(train_loss),
                "train_accuracy": float(train_accuracy),
                "val_loss": float(val_loss),
                "val_accuracy": float(val_accuracy),
            }
            history.append(entry)
            print(
                f"{model_name:8s} epoch {epoch:02d}: "
                f"train loss={train_loss:.4f} acc={train_accuracy:.3f} | "
                f"val loss={val_loss:.4f} acc={val_accuracy:.3f}"
            )
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_predictions, test_targets = predict(model, loaders["test"], device)
    test_accuracy = float((test_predictions == test_targets).mean())
    matrix = confusion_matrix(test_targets, test_predictions, labels=list(range(len(CIFAR10_CLASSES))))

    checkpoint_dir = ensure_dir(config.output_dir / "checkpoints")
    checkpoint_path = checkpoint_dir / f"{model_name}_best.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "model_name": model_name,
            "config": asdict(config),
            "classes": CIFAR10_CLASSES,
        },
        checkpoint_path,
    )

    return {
        "model_name": model_name,
        "description": MODEL_SPECS[model_name].description,
        "trainable_parameters": trainable_parameters,
        "history": history,
        "best_val_accuracy": float(best_val_accuracy),
        "test_accuracy": test_accuracy,
        "training_time_seconds": float(timer.elapsed),
        "training_time_human": format_seconds(timer.elapsed),
        "confusion_matrix": matrix,
        "checkpoint_path": str(checkpoint_path),
        "shape_trace": shape_trace(model),
    }


def write_comparison_markdown(summary: dict[str, dict[str, object]], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    lines = [
        "# CNN vs ResNet CIFAR-10 Comparison",
        "",
        "| Model | Trainable parameters | Best validation accuracy | Test accuracy | Training time |",
        "|---|---:|---:|---:|---:|",
    ]
    for model_name, result in summary.items():
        lines.append(
            "| {model} | {params:,} | {val:.2%} | {test:.2%} | {time} |".format(
                model=model_name,
                params=int(result["trainable_parameters"]),
                val=float(result["best_val_accuracy"]),
                test=float(result["test_accuracy"]),
                time=result["training_time_human"],
            )
        )
    lines.extend(
        [
            "",
            "Both models used the same CIFAR-10 split, preprocessing, augmentation, optimizer, learning rate schedule, batch size, and epoch count.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fair plain CNN and residual CNN baselines on CIFAR-10.")
    parser.add_argument("--models", default="plain,residual", help="Comma-separated model list: plain,residual")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--blocks-per-stage", type=int, default=3)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--shortcut", choices=["A", "B"], default="A")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/cifar10_experiment"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--limit-test", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        val_size=args.val_size,
        seed=args.seed,
        num_workers=args.num_workers,
        blocks_per_stage=args.blocks_per_stage,
        base_channels=args.base_channels,
        shortcut=args.shortcut,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device=args.device,
        limit_train=args.limit_train,
        limit_val=args.limit_val,
        limit_test=args.limit_test,
    )
    set_seed(config.seed)
    device = resolve_device(config.device)
    print(f"Using device: {device}")

    loaders = build_dataloaders(
        DataConfig(
            data_dir=config.data_dir,
            batch_size=config.batch_size,
            val_size=config.val_size,
            num_workers=config.num_workers,
            seed=config.seed,
            limit_train=config.limit_train,
            limit_val=config.limit_val,
            limit_test=config.limit_test,
        )
    )
    ensure_dir(config.output_dir)
    save_json(asdict(config), config.output_dir / "config.json")

    requested_models = [name.strip() for name in args.models.split(",") if name.strip()]
    invalid = [name for name in requested_models if name not in MODEL_SPECS]
    if invalid:
        raise SystemExit(f"Unknown model(s): {', '.join(invalid)}")

    raw_results = {}
    histories = {}
    summary = {}
    for model_name in requested_models:
        result = train_one_model(model_name, loaders, config, device)
        raw_results[model_name] = result
        histories[model_name] = result["history"]
        summary[model_name] = {
            key: value
            for key, value in result.items()
            if key not in {"history", "confusion_matrix"}
        }
        save_json(result["history"], config.output_dir / f"{model_name}_history.json")
        plot_confusion_matrix(
            result["confusion_matrix"],  # type: ignore[arg-type]
            f"{model_name.title()} confusion matrix",
            config.output_dir / f"confusion_matrix_{model_name}.png",
        )

    plot_metric_curves(histories, config.output_dir)
    plot_parameter_bar(summary, config.output_dir / "parameter_counts.png")
    save_json(summary, config.output_dir / "metrics_summary.json")
    write_comparison_markdown(summary, config.output_dir / "comparison_table.md")
    print(f"Finished. Results saved in {config.output_dir}")


if __name__ == "__main__":
    main()

