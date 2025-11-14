import torch.nn as nn
from src.layers.attention import MultiHeadAttention
from src.layers.feedforward import FeedForward

class TransformerBlock(nn.Module):
    """
    A single Decoder Layer for the LLM.
    It includes Masked Self-Attention, Residual Connections, and Layer Normalization.
    """
    # FIX: Updated constructor signature to match ConfigurableTransformer's call
    # Renamed n_heads -> n_head and dropout_rate -> dropout
    def __init__(self, d_model, n_head, d_ff, dropout):
        super().__init__()
        # 1. Masked Multi-Head Self-Attention
        # FIX: Updated usage to reflect new argument names
        self.attention = MultiHeadAttention(d_model, n_head, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        # 2. Position-wise Feed-Forward Network
        # FIX: Updated usage to reflect new argument names
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask):
        # 1. Self-Attention Sub-Layer (with Residual and Norm)
        attn_output = self.attention(x, x, x, mask)
        x = x + self.dropout1(attn_output) # Residual connection
        x = self.norm1(x) # Layer Norm

        # 2. Feed-Forward Sub-Layer (with Residual and Norm)
        ff_output = self.feed_forward(x)
        x = x + self.dropout2(ff_output) # Residual connection
        x = self.norm2(x) # Layer Norm

        return x