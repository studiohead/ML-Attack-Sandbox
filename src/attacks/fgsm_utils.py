# src/attacks/fgsm_utils.py

import numpy as np
from ..model.logistic_regression import LogisticRegressionModel


def fast_gradient_sign_method(model, X, y_true, epsilon):
    """
    Generates adversarial examples for any model with forward/backward.
    Works for MLP, LogisticRegression, etc.

    Args:
        model: The target model with `forward` and `backward`.
        X: Single input sample (shape [1, features]).
        y_true: True label (scalar or array).
        epsilon: Perturbation magnitude.

    Returns:
        X_adv: Adversarial example.
        grad_sign: Sign of gradient w.r.t. input.
    """
    # 1. Forward pass to get logits
    logits = model.forward(X)

    # 2. Compute loss gradient w.r.t. logits (simple cross-entropy for one-hot label)
    num_classes = logits.shape[1]
    y_onehot = np.zeros_like(logits)
    y_onehot[0, y_true[0]] = 1

    # Cross-entropy derivative
    grad_logits = (logits - y_onehot) / 1.0  # scalar batch of 1

    # 3. Backward pass to compute gradient w.r.t. input
    grad_input = model.backward(grad_logits)

    # 4. Create adversarial example
    grad_sign = np.sign(grad_input)
    X_adv = X + epsilon * grad_sign

    return X_adv, grad_sign
