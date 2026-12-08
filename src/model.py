#****************************************************************************
# model.py - Function Boundary Classifier
#
# Boise State University CS 440
# Porter Goldman
# Final Project
#
# This file defines the bidirectional LSTM classifier used to label each
# instruction position as an ordinary instruction or a function boundary.
#
# The model accepts batches shaped as batch, sequence, and embedding.
#----------------------------------------------------------------------------


import torch
from torch import nn


class FunctionBoundaryModel(nn.Module):
    """Bidirectional LSTM classifier for instruction-level boundary labels."""

    def __init__(
        self,
        embedding_size: int = 128,
        hidden_size: int = 64,
        class_count: int = 2,
    ) -> None:
        """Initializes the recurrent and classification layers."""
        super().__init__()

        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.class_count = class_count

        self.recurrent_layer = nn.LSTM(
            input_size=embedding_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )

        self.output_layer = nn.Linear(hidden_size * 2, class_count)



    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Returns one pair of classification logits per instruction."""
        recurrent_output, _ = self.recurrent_layer(embeddings)

        return self.output_layer(recurrent_output)
