#****************************************************************************
# generate_demo_data.py - Function Boundary Demonstration Data
#
# Boise State University CS 440
# Porter Goldman
# Final Project
#
# This file creates a small, fixed-seed dataset of x86 instruction windows.
# The dataset verifies the complete training pipeline without claiming to
# reproduce the research paper's full corpus or published measurements.
#
# Options control the output directory, sample counts, and random seed.
#----------------------------------------------------------------------------


import argparse
import json
import random
from pathlib import Path

from data_utils import SEQUENCE_LENGTH


DEFAULT_OUTPUT_DIRECTORY = Path("Data/demo")
DEFAULT_TRAINING_SAMPLES = 160
DEFAULT_VALIDATION_SAMPLES = 40
DEFAULT_SEED = 440


BODY_INSTRUCTIONS = [
    "add eax ebx",
    "add rsp 0x8",
    "cmp eax 0x0",
    "dec ecx",
    "inc eax",
    "lea rax [ rbp - 0x8 ]",
    "mov eax dword [ rbp - 0x4 ]",
    "mov ebx eax",
    "mov qword [ rbp - 0x8 ] rax",
    "nop",
    "sub eax ecx",
    "test eax eax",
    "xor edx edx",
]

FUNCTION_PROLOGUES = [
    ["push rbp", "mov rbp rsp", "sub rsp 0x10"],
    ["push rbp", "mov rbp rsp", "push rbx"],
    ["endbr64", "push rbp", "mov rbp rsp"],
    ["sub rsp 0x18", "mov qword [ rsp + 0x8 ] rbx", "xor eax eax"],
]

FUNCTION_EPILOGUES = [
    ["leave", "ret"],
    ["pop rbp", "ret"],
    ["add rsp 0x10", "pop rbp", "ret"],
    ["mov rsp rbp", "pop rbp", "ret"],
]


def main() -> None:
    """Parses options and writes deterministic demonstration datasets."""
    arguments = _parse_arguments()
    random_generator = random.Random(arguments.seed)

    arguments.output_directory.mkdir(parents=True, exist_ok=True)

    training_path = arguments.output_directory / "train.jsonl"
    validation_path = arguments.output_directory / "validation.jsonl"

    _write_dataset(
        training_path,
        arguments.training_samples,
        random_generator,
    )

    _write_dataset(
        validation_path,
        arguments.validation_samples,
        random_generator,
    )

    print(f"Created {arguments.training_samples} training samples: {training_path}")
    print(
        f"Created {arguments.validation_samples} validation samples: "
        f"{validation_path}"
    )



def _parse_arguments() -> argparse.Namespace:
    """Parses and validates the command-line options."""
    parser = argparse.ArgumentParser(
        description="Generate the fixed-seed function-boundary demo dataset."
    )

    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help=f"Dataset directory (default: {DEFAULT_OUTPUT_DIRECTORY}).",
    )

    parser.add_argument(
        "--training-samples",
        type=int,
        default=DEFAULT_TRAINING_SAMPLES,
        help=f"Training sample count (default: {DEFAULT_TRAINING_SAMPLES}).",
    )

    parser.add_argument(
        "--validation-samples",
        type=int,
        default=DEFAULT_VALIDATION_SAMPLES,
        help=f"Validation sample count (default: {DEFAULT_VALIDATION_SAMPLES}).",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED}).",
    )

    arguments = parser.parse_args()

    if arguments.training_samples < 1:
        parser.error("--training-samples must be at least 1.")

    if arguments.validation_samples < 1:
        parser.error("--validation-samples must be at least 1.")

    return arguments



def _write_dataset(
    output_path: Path,
    sample_count: int,
    random_generator: random.Random,
) -> None:
    """
    - Writes the requested number of labeled instruction windows.

    Args:
        output_path: JSON Lines file to create.
        sample_count: Number of records to write.
        random_generator: Deterministic source for random choices.
    """
    with output_path.open("w", encoding="utf-8") as output_file:
        for sample_index in range(sample_count):
            include_boundary = sample_index % 4 != 0
            instructions, labels = _create_sample(
                random_generator,
                include_boundary,
            )

            record = {
                "instructions": instructions,
                "labels": labels,
            }

            output_file.write(json.dumps(record) + "\n")



def _create_sample(
    random_generator: random.Random,
    include_boundary: bool,
) -> tuple[list[str], list[int]]:
    """
    - Creates one 20-instruction window with or without a function boundary.

    Args:
        random_generator: Deterministic source for random choices.
        include_boundary: Whether the sample receives a positive label.

    Returns:
        A complete instruction window and its position labels.
    """
    if not include_boundary:
        instructions = [
            random_generator.choice(BODY_INSTRUCTIONS)
            for _ in range(SEQUENCE_LENGTH)
        ]

        return instructions, [0] * SEQUENCE_LENGTH

    boundary_index = random_generator.randint(6, 14)
    epilogue = random_generator.choice(FUNCTION_EPILOGUES)
    prologue = random_generator.choice(FUNCTION_PROLOGUES)

    prefix_length = boundary_index - len(epilogue)
    suffix_length = SEQUENCE_LENGTH - boundary_index - len(prologue)

    instructions = [
        random_generator.choice(BODY_INSTRUCTIONS)
        for _ in range(prefix_length)
    ]

    instructions.extend(epilogue)
    instructions.extend(prologue)
    instructions.extend(
        random_generator.choice(BODY_INSTRUCTIONS)
        for _ in range(suffix_length)
    )

    labels = [0] * SEQUENCE_LENGTH
    labels[boundary_index] = 1

    return instructions, labels


if __name__ == "__main__":
    main()
