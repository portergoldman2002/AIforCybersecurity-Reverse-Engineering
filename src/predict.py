#****************************************************************************
# predict.py - Function Boundary Prediction Driver
#
# Boise State University CS 440
# Porter Goldman
# Final Project
#
# This file loads a saved classifier checkpoint and predicts function-boundary
# positions for one instruction window from a JSON Lines dataset.
#
# Run python predict.py --help for all command-line options.
#----------------------------------------------------------------------------


import argparse
from pathlib import Path

import torch

from data_utils import load_samples
from model import FunctionBoundaryModel
from palmtree_embedder import PalmTreeEmbedder


DEFAULT_CHECKPOINT_PATH = Path("output/function_boundary_model.pt")
DEFAULT_INPUT_PATH = Path("Data/demo/validation.jsonl")


def main() -> None:
    """Loads one sample, performs inference, and displays the predictions."""
    arguments = _parse_arguments()
    device = torch.device(arguments.device)

    sequences, labels = load_samples(arguments.input)

    if arguments.sample_index >= len(sequences):
        raise IndexError(
            f"Sample index {arguments.sample_index} is outside the dataset, "
            f"which contains {len(sequences)} samples."
        )

    sequence = sequences[arguments.sample_index]
    expected_labels = labels[arguments.sample_index]

    checkpoint = torch.load(
        arguments.checkpoint,
        map_location=device,
        weights_only=True,
    )

    model = FunctionBoundaryModel(
        embedding_size=checkpoint["embedding_size"],
        hidden_size=checkpoint["hidden_size"],
        class_count=checkpoint["class_count"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    embedder = PalmTreeEmbedder(device=device)
    embeddings = embedder.encode_sequences([sequence]).to(device)

    with torch.no_grad():
        logits = model(embeddings)
        probabilities = torch.softmax(logits, dim=-1)[0, :, 1].cpu()
        predictions = torch.argmax(logits, dim=-1)[0].cpu()

    print("Index  Predicted  Expected  Boundary Probability  Instruction")
    print("-----  ---------  --------  --------------------  -----------")

    for index, instruction in enumerate(sequence):
        print(
            f"{index:>5}  "
            f"{int(predictions[index]):>9}  "
            f"{expected_labels[index]:>8}  "
            f"{float(probabilities[index]):>20.4f}  "
            f"{instruction}"
        )



def _parse_arguments() -> argparse.Namespace:
    """Parses and validates the prediction command-line options."""
    parser = argparse.ArgumentParser(
        description="Predict boundaries for one demonstration instruction window."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help=f"Saved classifier checkpoint (default: {DEFAULT_CHECKPOINT_PATH}).",
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Input JSON Lines dataset (default: {DEFAULT_INPUT_PATH}).",
    )

    parser.add_argument(
        "--sample-index",
        type=int,
        default=1,
        help="Zero-based sample index (default: 1, a positive sample).",
    )

    parser.add_argument(
        "--device",
        choices=("cpu",),
        default="cpu",
        help="Inference device (default: cpu).",
    )

    arguments = parser.parse_args()

    if arguments.sample_index < 0:
        parser.error("--sample-index cannot be negative.")

    if not arguments.checkpoint.is_file():
        parser.error(
            f"Checkpoint was not found: {arguments.checkpoint}. Run train.py first."
        )

    return arguments


if __name__ == "__main__":
    main()
