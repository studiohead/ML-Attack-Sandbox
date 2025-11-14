# src/layers/attention.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    """
    Implements the Scaled Dot-Product Attention mechanism with multiple heads.
    This is the core component for self-attention in the decoder block.
    """
    def __init__(self, d_model, n_heads, dropout_rate=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.d_model = d_model

        # Linear projections for Q, K, V and the final output
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)

        def transform(x, linear_layer):
            # Project, reshape to (B, Seq, H, Dk), then transpose to (B, H, Seq, Dk)
            return linear_layer(x).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        Q = transform(q, self.query)
        K = transform(k, self.key)
        V = transform(v, self.value)

        # 1. Compute attention scores (B, H, Seq, Seq)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 2. Apply causal mask (if provided)
        if mask is not None:
            # Fill masked positions with a very low value so softmax makes them near zero
            scores = scores.masked_fill(mask == 0, -1e9)

        # 3. Apply softmax and dropout
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # 4. Multiply weights by V (B, H, Seq, Dk)
        context = torch.matmul(attention_weights, V)

        # 5. Concatenate heads and apply final linear layer
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        output = self.out(context)
        return output
