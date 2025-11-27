# src/layers/feedforward.py

import torch.nn as nn


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network: Two linear layers with GELU activation.
    This module is the primary knowledge store and a major source of sparse weight vulnerabilities.
    """

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()

        # TEACHING POINT: nn.Sequential clearly shows the forward computational graph for backprop.
        self.net = nn.Sequential(
            # 1. EXPAND LAYER: Matrix Multiplication (Dot Product). High parameter count.
            nn.Linear(d_model, d_ff),

            # 2. NON-LINEARITY: GELU. Must compute its specific derivative (Local Gradient)
            # during backpropagation (Chain Rule) for error signal flow to continue.
            nn.GELU(),

            # 3. GRADIENT INTERRUPTION: Dropout sets the gradient to zero for some paths during training.
            nn.Dropout(dropout),

            # 4. CONTRACT LAYER: Final Matrix Multiplication (Dot Product).
            # VULNERABILITY: Both linear layers are primary targets for backdoor insertion and poisoning.
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.net(x)