# /run_logistic_regression.py

import matplotlib.pyplot as plt
import torch
import numpy as np
from src.data_handling.generate_data import create_logistic_data, map_to_higher_dimension
from src.model.logistic_regression import train_logistic_regression, LogisticRegressionModel


def visualize_decision_boundary(model: LogisticRegressionModel, X: np.ndarray, y: np.ndarray, is_transformed: bool):
    """
    Plots the data and the decision boundary, handling the transformation for non-linear data.
    """
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', marker='o', edgecolors='k')
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")

    # Create a fine grid of points across the plot area
    x1_min, x1_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    x2_min, x2_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx1, xx2 = np.meshgrid(np.linspace(x1_min, x1_max, 200),
                           np.linspace(x2_min, x2_max, 200))

    grid_data = np.c_[xx1.ravel(), xx2.ravel()]

    if is_transformed:
        plt.title("Logistic Regression (Non-Linear Data): Transformed Boundary")

        # 1. Transform the 2D grid points into the 3D feature space
        Z_transformed = map_to_higher_dimension(grid_data)

        # 2. Predict the probability for every point on the grid using the 3D model
        with torch.no_grad():
            Z_logits = model(Z_transformed)
            Z_pred = (torch.sigmoid(Z_logits) > 0.5).numpy().reshape(xx1.shape)

        # 3. Plot the predicted boundary regions (Contour Plot)
        plt.contourf(xx1, xx2, Z_pred, alpha=0.3, cmap='coolwarm')

    else:
        plt.title("Logistic Regression (Linear Data): Linear Boundary")
        # Direct calculation of the 2D linear boundary (w1*x1 + w2*x2 + b = 0)
        w1, w2 = model.linear.weight.data.squeeze().numpy()
        b = model.linear.bias.data.squeeze().item()

        x1_range = np.linspace(x1_min, x1_max, 100)
        # Solve for x2: x2 = (-w1/w2) * x1 - (b/w2)
        x2_boundary = (-w1 / w2) * x1_range - (b / w2)

        plt.plot(x1_range, x2_boundary, 'g-', linewidth=2, label='Decision Boundary ($z=0$)')

    plt.legend()
    plt.grid(True)
    plt.show()


# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # 1. LINEAR EXAMPLE (Data: Blobs)
    print("\n--- Running Linear Logistic Regression (Blobs) ---")
    X_linear, y_linear = create_logistic_data(data_type='blobs')
    model_linear = train_logistic_regression(X_linear, y_linear, is_nonlinear=False)
    visualize_decision_boundary(model_linear, X_linear, y_linear, is_transformed=False)

    # 2. NON-LINEAR EXAMPLE (Data: Circles with Feature Engineering)
    print("\n--- Running Non-Linear Logistic Regression (Circles) ---")
    X_nonlinear, y_nonlinear = create_logistic_data(data_type='circles')
    # Train the model using the transformed 3D data (is_nonlinear=True)
    model_nonlinear = train_logistic_regression(X_nonlinear, y_nonlinear, is_nonlinear=True)
    # Visualize the 2D boundary learned from the 3D model
    visualize_decision_boundary(model_nonlinear, X_nonlinear, y_nonlinear, is_transformed=True)