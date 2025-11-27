import torch.nn as nn
from src.layers.attention import MultiHeadAttention
from src.layers.feedforward import FeedForward


class TransformerBlock(nn.Module):
    """
    A single Decoder Layer for the LLM.
    The core locus of model computation, parameters, and vulnerabilities.
    """

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        # 1. Masked Multi-Head Self-Attention
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)

        # TEACHING POINT: LayerNorm stabilizes the gradient during backpropagation.
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        # 2. Position-wise Feed-Forward Network
        # VULNERABILITY: Often the largest layer. High risk for sparse vulnerabilities and backdoors.
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask):
        # 1. Self-Attention Sub-Layer
        # SECURITY FOCUS: The Q*K^T dot product here creates the dynamic attention scores (saliency).
        # Gradient flow through this complex node tells the attacker the best token to target.
        attn_output = self.attention(x, x, x, mask)

        # TEACHING POINT: RESIDUAL CONNECTION. This simple addition (x = x + output)
        # is the GRADIENT HIGHWAY. It guarantees the gradient flows backwards to the input (x)
        # without vanishing, making deep attacks possible.
        x = x + self.dropout1(attn_output)
        x = self.norm1(x)

        # 2. Feed-Forward Sub-Layer
        ff_output = self.feed_forward(x)

        # RESIDUAL CONNECTION: Again ensures robust gradient flow through this second sub-layer.
        x = x + self.dropout2(ff_output)
        x = self.norm2(x)

        return x