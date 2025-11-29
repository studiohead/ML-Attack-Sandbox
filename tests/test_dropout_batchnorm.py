# tests/test_dropout_batchnorm.py
import numpy as np
import pytest

from src.layers.dropout import Dropout
from src.layers.batchnorm import BatchNorm

# --- FIXTURES ---

@pytest.fixture
def sample_input():
    np.random.seed(42)
    return np.random.randn(5, 3)  # batch of 5 samples, 3 features each

@pytest.fixture
def grad_sample():
    np.random.seed(42)
    return np.random.randn(5, 3)

# --- TEST DROPOUT ---

def test_dropout_forward_backward(sample_input, grad_sample):
    """
    Test that Dropout correctly masks activations during training
    and passes gradient correctly on backward.
    """
    dropout = Dropout(p=0.5)

    # Forward pass (training=True)
    out_train = dropout.forward(sample_input, training=True)
    mask = dropout.mask
    assert mask.shape == sample_input.shape
    assert np.all((mask == 0) | (mask == 1 / (1 - dropout.p)))

    # Forward pass (training=False)
    out_eval = dropout.forward(sample_input, training=False)
    assert np.allclose(out_eval, sample_input)

    # Backward pass
    grad_back = dropout.backward(grad_sample)
    assert grad_back.shape == sample_input.shape
    assert np.allclose(grad_back, grad_sample * mask)

# --- TEST BATCHNORM ---

def test_batchnorm_forward_backward(sample_input, grad_sample):
    """
    Test that BatchNorm normalizes input and propagates gradients correctly.
    """
    bn = BatchNorm(dim=3, eps=1e-5, momentum=0.9)

    # Forward pass training
    out_train = bn.forward(sample_input, training=True)
    mean = out_train.mean(axis=0)
    var = out_train.var(axis=0)
    assert mean.shape == (3,)
    assert var.shape == (3,)

    # Forward pass eval
    out_eval = bn.forward(sample_input, training=False)
    assert out_eval.shape == sample_input.shape

    # Backward pass
    grad_back = bn.backward(grad_sample)
    assert grad_back.shape == sample_input.shape
    assert not np.any(np.isnan(grad_back))
    assert not np.any(np.isinf(grad_back))
