# /src/data_handling/generate_data.py (Updated)

import numpy as np
from sklearn.datasets import make_blobs, make_circles
import torch


def create_logistic_data(n_samples=200, n_features=2, data_type='blobs', random_state=42):
    """Generates linear ('blobs') or non-linear ('circles') dataset."""

    if data_type == 'blobs':
        X, y = make_blobs(
            n_samples=n_samples,
            n_features=n_features,
            centers=2,
            cluster_std=1.5,
            random_state=random_state
        )
    elif data_type == 'circles':
        # Non-linear dataset: concentric circles
        X, y = make_circles(
            n_samples=n_samples,
            noise=0.05,  # Add a little noise to make it realistic
            factor=0.5,
            random_state=random_state
        )
    else:
        raise ValueError("Unknown data_type. Use 'blobs' or 'circles'.")

    # Ensure labels are 0 or 1
    y = np.where(y > 0, 1, 0)
    return X, y


def map_to_higher_dimension(X_data: np.ndarray) -> torch.Tensor:
    """
    Applies a non-linear feature transformation (Kernel Trick) to map
    2D data (x1, x2) to 3D space (x1, x2, x1^2, x2^2, x1*x2, etc.).

    For circles, mapping to a polar/quadratic space is often sufficient.
    We'll use a simple quadratic map: (x1, x2) -> (x1, x2, x1^2 + x2^2).
    """
    X = torch.tensor(X_data, dtype=torch.float32)
    x1 = X[:, 0].unsqueeze(1)
    x2 = X[:, 1].unsqueeze(1)

    # Quadratic feature: Radial distance from origin (x1^2 + x2^2)
    r_squared = (x1 ** 2 + x2 ** 2)

    # New features: [x1, x2, r^2]
    X_transformed = torch.cat((x1, x2, r_squared), dim=1)

    # This transforms the input dimension from 2 to 3!
    return X_transformed