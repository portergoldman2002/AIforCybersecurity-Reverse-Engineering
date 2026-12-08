#****************************************************************************
# data_utils.py - Function Boundary Data Utilities
#
# Boise State University CS 440
# Porter Goldman
# Final Project
#
# This file loads and validates labeled instruction windows used by the
# function-boundary training demonstration.
#
# Each JSON Lines record contains instructions and one label per position.
#----------------------------------------------------------------------------


import json
from pathlib import Path


SEQUENCE_LENGTH = 20


def load_samples(data_path: Path) -> tuple[list[list[str]], list[list[int]]]:
    """
    - Loads instruction windows from a JSON Lines file.
    - Validates every record before returning it to the training pipeline.

    Args:
        data_path: JSON Lines file containing instruction windows.

    Returns:
        Instruction sequences and their corresponding labels.
    """
    sequences: list[list[str]] = []
    labels: list[list[int]] = []

    if not data_path.is_file():
        raise FileNotFoundError(
            f"Dataset file was not found: {data_path}. "
            "Run generate_demo_data.py first."
        )

    with data_path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            instructions = record.get("instructions")
            record_labels = record.get("labels")

            _validate_record(
                instructions,
                record_labels,
                data_path,
                line_number,
            )

            sequences.append(instructions)
            labels.append(record_labels)

    if not sequences:
        raise ValueError(f"Dataset contains no samples: {data_path}")

    return sequences, labels



def _validate_record(
    instructions: object,
    labels: object,
    data_path: Path,
    line_number: int,
) -> None:
    """
    - Validates the structure and values of one dataset record.

    Args:
        instructions: Assembly instructions for one window.
        labels: Boundary label for each instruction.
        data_path: Input file used for helpful error messages.
        line_number: Record location within the input file.
    """
    location = f"{data_path}:{line_number}"

    if not isinstance(instructions, list) or not isinstance(labels, list):
        raise TypeError(
            f"{location} must contain instruction and label lists."
        )

    if len(instructions) != SEQUENCE_LENGTH:
        raise ValueError(
            f"{location} contains {len(instructions)} instructions; "
            f"expected {SEQUENCE_LENGTH}."
        )

    if len(labels) != SEQUENCE_LENGTH:
        raise ValueError(
            f"{location} contains {len(labels)} labels; "
            f"expected {SEQUENCE_LENGTH}."
        )

    if not all(isinstance(instruction, str) for instruction in instructions):
        raise ValueError(f"{location} contains a non-string instruction.")

    if not all(label in (0, 1) for label in labels):
        raise ValueError(f"{location} contains a label other than 0 or 1.")
