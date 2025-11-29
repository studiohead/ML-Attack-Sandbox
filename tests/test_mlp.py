# tests/test_mlp.py
import numpy as np
import pytest
from src.model.mlp import MLP

# --- FIXTURES ---

@pytest.fixture
def sample_input():
    np.random.seed(42)
    return np.random.randn(4, 3)  # batch of 4 samples, 3 features each

@pytest.fixture
def grad_sample():
    np.random.seed(42)
    return np.random.randn(4, 2)  # gradient for final output (2 neurons)

# --- TEST MLP FORWARD PASS ---

def test_mlp_forward_pass(sample_input):
    """
    Test that MLP forward pass produces outputs of expected shape and type.
    """
    mlp = MLP([3, 5, 2])
    out = mlp.forward(sample_input)

    assert out.shape == (4, 2)
    assert isinstance(out, np.ndarray)
    assert not np.any(np.isnan(out))
    assert not np.any(np.isinf(out))

# --- TEST MLP BACKWARD PASS ---

def test_mlp_backward_pass(sample_input, grad_sample):
    """
    Test that MLP backward pass propagates gradient through all layers.
    """
    mlp = MLP([3, 5, 2])
    _ = mlp.forward(sample_input)
    grad_in = mlp.backward(grad_sample)

    assert grad_in.shape == sample_input.shape
    assert not np.any(np.isnan(grad_in))
    assert not np.any(np.isinf(grad_in))

# --- TEST GRADIENT FLOW WITH RELU ---

def test_relu_gradient_flow():
    """
    Test that ReLU within MLP properly blocks negative gradients.
    """
    mlp = MLP([2, 3, 1])
    X = np.array([[1.0, -2.0]])
    grad_out = np.array([[1.0]])

    mlp.forward(X)
    grad_in = mlp.backward(grad_out)

    assert grad_in.shape == X.shape
    assert np.isclose(grad_in[0, 1], 0.0, atol=1e-3)
    assert grad_in[0, 0] != 0

# --- TEST MULTI-LAYER MLP SHAPE CONSISTENCY ---

def test_mlp_multiple_layers_shapes():
    layer_sizes = [3, 8, 5, 2]
    mlp = MLP(layer_sizes)
    X = np.random.randn(6, 3)

    out = mlp.forward(X)
    grad_sample = np.random.randn(6, 2)
    grad_in = mlp.backward(grad_sample)

    assert out.shape == (6, 2)
    assert grad_in.shape == (6, 3)
