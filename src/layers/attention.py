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
    # TEACHING POINT: This layer is the primary location for computational scaling and quadratic complexity (O(N^2)).
    def __init__(self, d_model, n_head, dropout_rate=0.1):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_heads"

        self.d_k = d_model // n_head
        self.n_head = n_head
        self.d_model = d_model

        # Linear projections for Q, K, V and the final output
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)

        # TEACHING POINT: The transform function encapsulates the split-and-transpose step
        # that allows for parallel computation across attention heads.
        def transform(x, linear_layer):
            # Project, reshape to (B, Seq, H, Dk), then transpose to (B, H, Seq, Dk)
            return linear_layer(x).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)

        Q = transform(q, self.query)
        K = transform(k, self.key)
        V = transform(v, self.value)

        # 1. Compute attention scores (B, H, Seq, Seq)
        # VULNERABILITY: Integer Overflow Risk (DDoS/DoS). If the sequence length (Seq)
        # is extremely large and 'd_k' is small, the inner product could cause
        # precision issues or overflow in custom/mixed-precision hardware implementations.
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        # VULNERABILITY: Side-Channel Timing. The matrix multiplication latency is data-dependent,
        # potentially creating a side channel, though highly theoretical for this layer.

        # 2. Apply causal mask (if provided)
        if mask is not None:
            # Fill masked positions with a very low value so softmax makes them near zero
            # TEACHING POINT: Using -1e9 or similar large negative number ensures numerical stability
            # in softmax without causing immediate underflow/overflow errors in PyTorch.
            scores = scores.masked_fill(mask == 0, -1e9)
            # VULNERABILITY: Inference Time Attack. The causal mask is the mechanism
            # that prevents the model from looking ahead. A failure or bypass of this
            # mask (e.g., in a custom CUDA kernel) could lead to information leakage or
            # non-causal generation (a major architectural failure).

        # 3. Apply softmax and dropout
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        # TEACHING POINT: Dropout is disabled during inference (model.eval()), but is crucial
        # for training regularization.

        # 4. Multiply weights by V (B, H, Seq, Dk)
        context = torch.matmul(attention_weights, V)

        # 5. Concatenate heads and apply final linear layer
        # TEACHING POINT: The .contiguous() call is necessary before view() to ensure the tensor
        # memory layout matches the expected shape, improving efficiency.
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        output = self.out(context)
        return output