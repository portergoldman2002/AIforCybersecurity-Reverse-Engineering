#****************************************************************************
# test_pipeline.py - Function Boundary Pipeline Tests
#
# Boise State University CS 440
# Porter Goldman
# Final Project
#
# This file tests the demonstration data shape, model output shape, evaluation
# metrics, and the integrity-checked PalmTree embedding path.
#
# Run with python -m unittest discover -s tests -v.
#----------------------------------------------------------------------------


import random
import sys
import unittest
from pathlib import Path

import torch


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORY = PROJECT_DIRECTORY / "src"

sys.path.insert(0, str(SOURCE_DIRECTORY))


from data_utils import SEQUENCE_LENGTH  # noqa: E402
from generate_demo_data import _create_sample  # noqa: E402
from model import FunctionBoundaryModel  # noqa: E402
from palmtree_embedder import PalmTreeEmbedder  # noqa: E402
from train import MetricCounts  # noqa: E402


class FunctionBoundaryPipelineTests(unittest.TestCase):
    """Tests the core components used by the runnable demonstration."""

    def test_generated_boundary_sample_has_expected_shape(self) -> None:
        """A positive sample contains 20 positions and one boundary label."""
        instructions, labels = _create_sample(random.Random(440), True)

        self.assertEqual(SEQUENCE_LENGTH, len(instructions))
        self.assertEqual(SEQUENCE_LENGTH, len(labels))
        self.assertEqual(1, sum(labels))



    def test_model_returns_two_logits_per_instruction(self) -> None:
        """The classifier preserves the batch and sequence dimensions."""
        model = FunctionBoundaryModel()
        embeddings = torch.zeros((2, SEQUENCE_LENGTH, 128))

        logits = model(embeddings)

        self.assertEqual((2, SEQUENCE_LENGTH, 2), tuple(logits.shape))



    def test_metric_counts_calculate_expected_values(self) -> None:
        """The metric accumulator reports expected binary outcomes."""
        counts = MetricCounts()
        predictions = torch.tensor([[0, 1, 1, 0]])
        labels = torch.tensor([[0, 1, 0, 1]])

        counts.update(predictions, labels)
        metrics = counts.as_dictionary()

        self.assertEqual(1, metrics["true_positives"])
        self.assertEqual(1, metrics["true_negatives"])
        self.assertEqual(1, metrics["false_positives"])
        self.assertEqual(1, metrics["false_negatives"])
        self.assertAlmostEqual(0.5, metrics["f1"])



    def test_palmtree_creates_128_value_embeddings(self) -> None:
        """The reviewed PalmTree checkpoint embeds a full instruction window."""
        embedder = PalmTreeEmbedder(
            device=torch.device("cpu"),
            model_path=PROJECT_DIRECTORY / "models/transformer.ep19",
            vocabulary_path=PROJECT_DIRECTORY / "models/vocab",
        )

        sequence = [["nop"] * SEQUENCE_LENGTH]
        embeddings = embedder.encode_sequences(sequence)

        self.assertEqual((1, SEQUENCE_LENGTH, 128), tuple(embeddings.shape))


if __name__ == "__main__":
    unittest.main()
