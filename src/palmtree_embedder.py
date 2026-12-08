#****************************************************************************
# palmtree_embedder.py - PalmTree Instruction Embeddings
#
# Boise State University CS 440
# Porter Goldman
# Final Project
#
# This file loads the bundled PalmTree vocabulary and trusted pretrained
# checkpoint, then converts assembly instructions into 128-value embeddings.
#
# The checkpoint and vocabulary paths may be changed with constructor options.
#----------------------------------------------------------------------------


import hashlib
from pathlib import Path

import torch

import vocab


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_PATH = PROJECT_DIRECTORY / "models/transformer.ep19"
DEFAULT_VOCABULARY_PATH = PROJECT_DIRECTORY / "models/vocab"

EXPECTED_MODEL_SHA256 = (
    "c3973d381e076e71e1110fb7497245a7e7ff3c4fd6ad9c7a791f84466756f62a"
)

EXPECTED_VOCABULARY_SHA256 = (
    "f6b99891c8eb462d43cb6b577651dc5a00cda935df4465af39cb3df248934c20"
)


class PalmTreeEmbedder:
    """Converts assembly instruction strings into PalmTree embeddings."""

    def __init__(
        self,
        device: torch.device,
        model_path: Path = DEFAULT_MODEL_PATH,
        vocabulary_path: Path = DEFAULT_VOCABULARY_PATH,
    ) -> None:
        """Loads and verifies the bundled PalmTree artifacts."""
        self.device = device
        self.model_path = model_path
        self.vocabulary_path = vocabulary_path

        _verify_artifact(model_path, EXPECTED_MODEL_SHA256)
        _verify_artifact(vocabulary_path, EXPECTED_VOCABULARY_SHA256)

        print(f"Loading PalmTree vocabulary: {vocabulary_path}")
        self.vocabulary = vocab.WordVocab.load_vocab(str(vocabulary_path))

        print(f"Loading trusted PalmTree checkpoint: {model_path}")

        # The upstream checkpoint stores a complete Python model. The checksum
        # is verified before disabling weights-only loading for this known file.
        self.model = torch.load(
            model_path,
            map_location=device,
            weights_only=False,
        )

        self.model.to(device)
        self.model.eval()



    def encode_sequences(
        self,
        sequences: list[list[str]],
        chunk_size: int = 256,
    ) -> torch.Tensor:
        """Returns embeddings shaped as sample, instruction, and embedding."""
        if not sequences:
            raise ValueError("At least one instruction sequence is required.")

        sequence_length = len(sequences[0])
        flattened_instructions = [
            instruction
            for sequence in sequences
            for instruction in sequence
        ]

        embedded_chunks: list[torch.Tensor] = []

        with torch.no_grad():
            for start_index in range(0, len(flattened_instructions), chunk_size):
                instruction_chunk = flattened_instructions[
                    start_index:start_index + chunk_size
                ]

                token_tensor, segment_tensor = self._tokenize(instruction_chunk)
                encoded = self.model.forward(token_tensor, segment_tensor)
                embedded_chunks.append(torch.mean(encoded, dim=1).cpu())

        embeddings = torch.cat(embedded_chunks, dim=0)

        return embeddings.view(len(sequences), sequence_length, -1)



    def _tokenize(
        self,
        instructions: list[str],
        maximum_tokens: int = 20,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Converts instruction strings into PalmTree token tensors."""
        sequences: list[list[int]] = []
        segment_labels: list[list[int]] = []

        for instruction in instructions:
            instruction_tokens = self.vocabulary.to_seq(instruction)
            token_ids = [3] + instruction_tokens + [2]
            token_ids = token_ids[:maximum_tokens]

            padding_length = maximum_tokens - len(token_ids)
            sequences.append(token_ids + ([0] * padding_length))
            segment_labels.append(
                ([1] * len(token_ids)) + ([0] * padding_length)
            )

        return (
            torch.tensor(sequences, dtype=torch.long, device=self.device),
            torch.tensor(segment_labels, dtype=torch.long, device=self.device),
        )



def _verify_artifact(artifact_path: Path, expected_hash: str) -> None:
    """
    - Verifies that a serialized model artifact matches the reviewed file.

    Args:
        artifact_path: Artifact to verify.
        expected_hash: Approved SHA-256 value.
    """
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Required PalmTree artifact is missing: {artifact_path}")

    hash_builder = hashlib.sha256()

    with artifact_path.open("rb") as artifact_file:
        for chunk in iter(lambda: artifact_file.read(1024 * 1024), b""):
            hash_builder.update(chunk)

    observed_hash = hash_builder.hexdigest()

    if observed_hash != expected_hash:
        raise ValueError(
            f"PalmTree artifact checksum mismatch for {artifact_path}. "
            f"Expected {expected_hash}, observed {observed_hash}."
        )
