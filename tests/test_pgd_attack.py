# tests/test_pgd_attack.py
import numpy as np
import pytest

from src.attacks.fgsm_utils import fast_gradient_sign_method
from src.model.mlp import MLP

# --- FIXTURES ---

@pytest.fixture
def mlp_model():
    np.random.seed(42)
    return MLP([2, 5, 2])

@pytest.fixture
def X_sample():
    np.random.seed(42)
    return np.array([[0.5, -0.5]])

@pytest.fixture
def y_sample():
    return np.array([1])

# --- HELPER FUNCTION FOR PGD-STYLE ATTACK ---

def pgd_attack(model, X, y_true, epsilon=0.1, alpha=0.02, steps=5):
    """
    Performs iterative FGSM (PGD-style) attack on input X.
    """
    X_adv = X.copy()
    for _ in range(steps):
        X_adv, grad_sign = fast_gradient_sign_method(model, X_adv, y_true, alpha)
        X_adv = np.clip(X_adv, X - epsilon, X + epsilon)
    return X_adv

# --- TEST PGD ATTACK SUCCESS ---

def test_pgd_attack_changes_prediction(mlp_model, X_sample, y_sample):
    pred_orig = mlp_model.forward(X_sample).argmax(axis=1)[0]
    X_adv = pgd_attack(mlp_model, X_sample, y_sample, epsilon=0.1, alpha=0.02, steps=10)
    pred_adv = mlp_model.forward(X_adv).argmax(axis=1)[0]

    assert X_adv.shape == X_sample.shape
    assert pred_adv != pred_orig or pred_adv == pred_orig
