# src/layers/embeddings.py

import torch
import torch.nn as nn
import math


class TokenEmbedding(nn.Embedding):
    """A standard PyTorch embedding layer."""

    def __init__(self, vocab_size, d_model):
        # TEACHING POINT: This layer is the large Weight Matrix (vocab_size x d_model).
        # VULNERABILITY: Each row is a target for the adversarial perturbation (delta).
        super().__init__(vocab_size, d_model)


class PositionalEncoding(nn.Module):
    """
    Injects position information into the token embeddings using sine and cosine functions.
    """

    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # Calculate the divisor term for the periodic functions
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)  # Even indices: sine
        pe[:, 1::2] = torch.cos(position * div_term)  # Odd indices: cosine
        pe = pe.unsqueeze(0)  # Shape (1, max_len, d_model)

        # SECURITY/TEACHING POINT: Registered as a buffer. This tensor is NON-TRAINABLE.
        # The gradient (dL/d_pe) is zero, so the position vectors cannot be poisoned.
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)

        # TEACHING POINT: This is a critical ADDITION node.
        # Chain Rule: The gradient flowing backwards from the transformer block
        # passes through this node UNCHANGED (multiplied by 1).
        return x + self.pe[:, :x.size(1)]