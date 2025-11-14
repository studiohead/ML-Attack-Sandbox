import torch.nn as nn

class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network: Two linear layers with GELU activation.
    Separated for easy implementation of alternatives like SwiGLU.
    """
    # FIX: Renamed dropout_rate -> dropout to match configuration standards
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        # FIX: Updated usage of dropout
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(), # Using GELU, a common choice in modern LLMs
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.net(x)