# /src/attacks/fgsm_attack.py (Refactored for Pytest)

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets

# --- 1. IMPORT YOUR LOGISTIC REGRESSION MODEL AND FGSM FUNCTION ---
from ..model.logistic_regression import LogisticRegressionModel  # TEACHING POINT: Keep model separate for modularity
from .fgsm_utils import fast_gradient_sign_method  # TEACHING POINT: Separate FGSM for testability


# --- 2. VISUALIZATION FUNCTION ---

def plot_fgsm_attack(X_orig, X_adv, y_true, model, epsilon):
    """
    Plots the decision boundary, the original point, the adversarial point,
    and the adversarial direction vector.

    # TEACHING POINT: Visualize how FGSM perturbs points along the gradient direction.
    """
    plt.figure(figsize=(8, 6))

    # Plot Decision Boundary
    x_min, x_max = X_orig[:, 0].min() - 1, X_orig[:, 0].max() + 1
    y_min, y_max = X_orig[:, 1].min() - 1, X_orig[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, cmap=plt.cm.RdYlBu, alpha=0.3)

    # Plot Original Data Points
    plt.scatter(X_orig[:, 0], X_orig[:, 1], c=y_true, cmap=plt.cm.RdYlBu, edgecolors='k', s=50)

    # Select the single point used for the attack
    x_point = X_orig[0]

    # Plot Original Point
    plt.scatter(x_point[0], x_point[1], color='green', marker='o', s=100, label='Original Point')

    # Plot Adversarial Point
    plt.scatter(X_adv[0], X_adv[1], color='red', marker='X', s=150, label=f'Adversarial (Eps={epsilon})')

    # Plot Perturbation Vector
    # VULNERABILITY: Shows how the model's gradients reveal directions of maximal loss increase
    plt.annotate('',
                 xy=(X_adv[0], X_adv[1]),
                 xytext=(x_point[0], x_point[1]),
                 arrowprops=dict(arrowstyle="->", color='red', lw=2))

    # Check predictions
    pred_orig = model.predict(x_point.reshape(1, -1))[0]
    pred_adv = model.predict(X_adv.reshape(1, -1))[0]

    plt.title(f"FGSM Attack (Original Class: {y_true[0]}, Adv Class: {pred_adv})")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.show()
