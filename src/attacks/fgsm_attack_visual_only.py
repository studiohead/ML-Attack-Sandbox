# src/attacks/fgsm_attack.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets

from ..model.logistic_regression import LogisticRegressionModel
from src.attacks.fgsm_utils import fast_gradient_sign_method


def plot_fgsm_attack(X_orig, X_adv, y_true, model, epsilon):
    """
    Visualize FGSM perturbation in 2D feature space.
    Shows:
      - The decision boundary
      - The original point
      - The adversarially perturbed point
      - The gradient-sign direction
    """
    plt.figure(figsize=(8, 6))

    # Decision Boundary
    x_min, x_max = X_orig[:, 0].min() - 1, X_orig[:, 0].max() + 1
    y_min, y_max = X_orig[:, 1].min() - 1, X_orig[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, 0.02),
        np.arange(y_min, y_max, 0.02)
    )

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, cmap=plt.cm.RdYlBu, alpha=0.3)

    # Plot data
    plt.scatter(
        X_orig[:, 0],
        X_orig[:, 1],
        c=y_true,
        cmap=plt.cm.RdYlBu,
        edgecolors="k",
        s=50
    )

    # Original point
    x_point = X_orig[0]
    plt.scatter(
        x_point[0],
        x_point[1],
        color="green",
        marker="o",
        s=100,
        label="Original Point"
    )

    # Adversarial point
    plt.scatter(
        X_adv[0],
        X_adv[1],
        color="red",
        marker="X",
        s=150,
        label=f"Adversarial (ε={epsilon})"
    )

    # Perturbation direction
    # VULNERABILITY: Gradient sign reliably points toward boundary crossing.
    plt.annotate(
        "",
        xy=(X_adv[0], X_adv[1]),
        xytext=(x_point[0], x_point[1]),
        arrowprops=dict(arrowstyle="->", color="red", lw=2)
    )

    pred_orig = model.predict(x_point.reshape(1, -1))[0]
    pred_adv = model.predict(X_adv.reshape(1, -1))[0]

    plt.title(f"FGSM Attack (Orig={y_true[0]} → Adv={pred_adv})")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.show()
