# /src/attacks/logistic_regression.py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple
from src.data_handling.generate_data import map_to_higher_dimension  # Import the transformer


# --- 1. MODEL CLASS ---

class LogisticRegressionModel(nn.Module):
    """
    A simple Logistic Regression model built using PyTorch's nn.Module.
    The output is the raw logit (z = Wx + b).
    """

    def __init__(self, input_dim: int):
        super().__init__()
        # nn.Linear performs the core linear transformation
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns raw logits for use with nn.BCEWithLogitsLoss
        return self.linear(x)


# --- 2. TRAINING FUNCTION ---

def train_logistic_regression(X_data: np.ndarray, y_data: np.ndarray, epochs: int = 1000, lr: float = 0.01,
                              is_nonlinear: bool = False) -> LogisticRegressionModel:
    """
    Trains the Logistic Regression model.
    """
    # Apply transformation if needed
    if is_nonlinear:
        X = map_to_higher_dimension(X_data)  # [N, 3] tensor
    else:
        X = torch.tensor(X_data, dtype=torch.float32)  # [N, 2] tensor

    y = torch.tensor(y_data, dtype=torch.float32).unsqueeze(1)

    input_dim = X.shape[1]
    model = LogisticRegressionModel(input_dim)

    # Loss: Binary Cross Entropy Loss combined with Sigmoid (numerically stable)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)

    print(f"Starting training (Input Dim: {input_dim}) for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        # Forward pass
        outputs = model(X)
        loss = criterion(outputs, y)

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % (epochs // 10) == 0:
            print(f"Epoch [{epoch}/{epochs}], Loss: {loss.item():.4f}")

    print("Training complete.")
    return model