#****************************************************************************
# train.py - Function Boundary Training Driver
#
# Boise State University CS 440
# Porter Goldman
# Final Project
#
# This file loads labeled instruction windows, creates PalmTree embeddings,
# trains a bidirectional LSTM classifier, evaluates it, and saves the model
# checkpoint and machine-readable metrics.
#
# Run python train.py --help for all command-line options.
#----------------------------------------------------------------------------


import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_utils import load_samples
from model import FunctionBoundaryModel
from palmtree_embedder import PalmTreeEmbedder


DEFAULT_TRAINING_PATH = Path("Data/demo/train.jsonl")
DEFAULT_VALIDATION_PATH = Path("Data/demo/validation.jsonl")
DEFAULT_OUTPUT_DIRECTORY = Path("output")
DEFAULT_EPOCHS = 8
DEFAULT_BATCH_SIZE = 16
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_SEED = 440


class MetricCounts:
    """Accumulates binary-classification outcomes across batches."""

    def __init__(self) -> None:
        """Initializes every outcome count to zero."""
        self.true_positives = 0
        self.true_negatives = 0
        self.false_positives = 0
        self.false_negatives = 0



    def update(self, predictions: torch.Tensor, labels: torch.Tensor) -> None:
        """Adds the outcomes from one batch to the running counts."""
        self.true_positives += int(
            torch.sum((labels == 1) & (predictions == 1)).item()
        )

        self.true_negatives += int(
            torch.sum((labels == 0) & (predictions == 0)).item()
        )

        self.false_positives += int(
            torch.sum((labels == 0) & (predictions == 1)).item()
        )

        self.false_negatives += int(
            torch.sum((labels == 1) & (predictions == 0)).item()
        )



    def as_dictionary(self) -> dict[str, float | int]:
        """Calculates precision, recall, F1, and accuracy."""
        precision = _safe_divide(
            self.true_positives,
            self.true_positives + self.false_positives,
        )

        recall = _safe_divide(
            self.true_positives,
            self.true_positives + self.false_negatives,
        )

        f1_score = _safe_divide(2 * precision * recall, precision + recall)

        correct = self.true_positives + self.true_negatives
        total = correct + self.false_positives + self.false_negatives

        return {
            "accuracy": _safe_divide(correct, total),
            "precision": precision,
            "recall": recall,
            "f1": f1_score,
            "true_positives": self.true_positives,
            "true_negatives": self.true_negatives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
        }



def main() -> None:
    """Runs the complete embedding, training, evaluation, and output workflow."""
    arguments = _parse_arguments()
    device = _select_device(arguments.device)

    _set_random_seed(arguments.seed)

    print(f"Using device: {device}")

    training_sequences, training_labels = load_samples(arguments.training_data)
    validation_sequences, validation_labels = load_samples(
        arguments.validation_data
    )

    print(f"Loaded {len(training_sequences)} training samples.")
    print(f"Loaded {len(validation_sequences)} validation samples.")

    embedder = PalmTreeEmbedder(device=device)

    print("Creating PalmTree embeddings for the training data.")
    training_embeddings = embedder.encode_sequences(training_sequences)

    print("Creating PalmTree embeddings for the validation data.")
    validation_embeddings = embedder.encode_sequences(validation_sequences)

    training_label_tensor = torch.tensor(training_labels, dtype=torch.long)
    validation_label_tensor = torch.tensor(validation_labels, dtype=torch.long)

    training_loader = _create_data_loader(
        training_embeddings,
        training_label_tensor,
        arguments.batch_size,
        shuffle=True,
        seed=arguments.seed,
    )

    validation_loader = _create_data_loader(
        validation_embeddings,
        validation_label_tensor,
        arguments.batch_size,
        shuffle=False,
        seed=arguments.seed,
    )

    model = FunctionBoundaryModel().to(device)
    class_weights = _calculate_class_weights(training_label_tensor).to(device)
    loss_function = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=arguments.learning_rate,
    )

    final_training_metrics: dict[str, float | int] = {}
    final_validation_metrics: dict[str, float | int] = {}

    for epoch in range(1, arguments.epochs + 1):
        training_loss, final_training_metrics = _run_epoch(
            model,
            training_loader,
            loss_function,
            device,
            optimizer,
        )

        validation_loss, final_validation_metrics = _run_epoch(
            model,
            validation_loader,
            loss_function,
            device,
            optimizer=None,
        )

        print(
            f"Epoch {epoch:02d}/{arguments.epochs}: "
            f"train loss={training_loss:.4f}, "
            f"train F1={final_training_metrics['f1']:.4f}, "
            f"validation loss={validation_loss:.4f}, "
            f"validation F1={final_validation_metrics['f1']:.4f}"
        )

    arguments.output_directory.mkdir(parents=True, exist_ok=True)

    checkpoint_path = arguments.output_directory / "function_boundary_model.pt"
    metrics_path = arguments.output_directory / "metrics.json"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "embedding_size": model.embedding_size,
            "hidden_size": model.hidden_size,
            "class_count": model.class_count,
            "seed": arguments.seed,
        },
        checkpoint_path,
    )

    metrics_document = {
        "scope": (
            "Fixed-seed demonstration data; not a reproduction of published "
            "research metrics."
        ),
        "training_samples": len(training_sequences),
        "validation_samples": len(validation_sequences),
        "epochs": arguments.epochs,
        "seed": arguments.seed,
        "training": final_training_metrics,
        "validation": final_validation_metrics,
    }

    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics_document, metrics_file, indent=4)
        metrics_file.write("\n")

    print(f"Saved model checkpoint: {checkpoint_path}")
    print(f"Saved evaluation metrics: {metrics_path}")



def _parse_arguments() -> argparse.Namespace:
    """Parses and validates the training command-line options."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate the function-boundary demonstration."
    )

    parser.add_argument(
        "--training-data",
        type=Path,
        default=DEFAULT_TRAINING_PATH,
        help=f"Training JSON Lines file (default: {DEFAULT_TRAINING_PATH}).",
    )

    parser.add_argument(
        "--validation-data",
        type=Path,
        default=DEFAULT_VALIDATION_PATH,
        help=f"Validation JSON Lines file (default: {DEFAULT_VALIDATION_PATH}).",
    )

    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIRECTORY}).",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Training epoch count (default: {DEFAULT_EPOCHS}).",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Samples per batch (default: {DEFAULT_BATCH_SIZE}).",
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help=f"Adam learning rate (default: {DEFAULT_LEARNING_RATE}).",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED}).",
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="cpu",
        help="Training device (default: cpu).",
    )

    arguments = parser.parse_args()

    if arguments.epochs < 1:
        parser.error("--epochs must be at least 1.")

    if arguments.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

    if arguments.learning_rate <= 0:
        parser.error("--learning-rate must be greater than 0.")

    return arguments



def _select_device(device_name: str) -> torch.device:
    """
    - Selects the requested PyTorch device and validates availability.

    Args:
        device_name: Requested auto, CPU, CUDA, or MPS device.

    Returns:
        A validated PyTorch device.
    """
    if device_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is not available.")

    if device_name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested, but MPS is not available.")

    return torch.device(device_name)



def _set_random_seed(seed: int) -> None:
    """Applies a fixed seed to the Python and PyTorch random generators."""
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



def _create_data_loader(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    """Creates a deterministic tensor data loader."""
    dataset = TensorDataset(embeddings, labels)
    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )



def _calculate_class_weights(labels: torch.Tensor) -> torch.Tensor:
    """Calculates weights that reduce the effect of class imbalance."""
    positive_count = int(torch.sum(labels == 1).item())
    negative_count = int(torch.sum(labels == 0).item())

    if positive_count == 0 or negative_count == 0:
        raise ValueError("Training data must contain both boundary classes.")

    positive_weight = negative_count / positive_count

    return torch.tensor([1.0, positive_weight], dtype=torch.float32)



def _run_epoch(
    model: FunctionBoundaryModel,
    data_loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, dict[str, float | int]]:
    """Trains or evaluates one complete pass through a data loader."""
    is_training = optimizer is not None

    if is_training:
        model.train()

    else:
        model.eval()

    total_loss = 0.0
    batch_count = 0
    metric_counts = MetricCounts()

    for embeddings, labels in data_loader:
        embeddings = embeddings.to(device)
        labels = labels.to(device)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            logits = model(embeddings)
            loss = loss_function(
                logits.reshape(-1, model.class_count),
                labels.reshape(-1),
            )

            if is_training:
                loss.backward()
                optimizer.step()

        predictions = torch.argmax(logits.detach(), dim=-1)
        metric_counts.update(predictions, labels)

        total_loss += float(loss.item())
        batch_count += 1

    return total_loss / batch_count, metric_counts.as_dictionary()



def _safe_divide(numerator: float, denominator: float) -> float:
    """Divides two numeric values while handling an empty denominator."""
    if denominator == 0:
        return 0.0

    return numerator / denominator


if __name__ == "__main__":
    main()
