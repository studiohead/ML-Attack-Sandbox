# /tests/test_custom_autodiff.py

import pytest
import numpy as np
import torch
# We will use the custom engine and PyTorch (for sanity checks)
from src.data_handling.tensor_engine import Value
from pathlib import Path


# NOTE: The test_qk_dot_product_gradient and attention_arrays fixture
# are assumed to be defined above this section.

# --- Verification Test for Non-Linearities ---

@pytest.mark.autodiff
def test_relu_gradient():
    """
    Verifies the ReLU gradient calculation for both positive and negative inputs.
    d(ReLU)/dx = 1 if x > 0, 0 otherwise.
    """
    # Create input data with positive, zero, and negative values
    input_data = np.array([-2.0, 0.0, 3.0, 5.0, -1.0])

    # --- CUSTOM AUTODIFF ---
    X = Value(input_data, label='X')
    R = X.relu()  # R = [0.0, 0.0, 3.0, 5.0, 0.0]

    # Backpropagate: dL/dR = 1.0 everywhere
    L = R
    L.grad = np.ones_like(L.data)

    # # TEACHING POINT: The backward() call traverses the graph and calculates the gradient.
    L.backward()

    custom_grad = X.grad

    # --- EXPECTED GRADIENT (Manual Calculation) ---
    # Expected: [0.0, 0.0, 1.0, 1.0, 0.0]
    # The gradient should only be 1 where the input data was > 0
    expected_grad = np.array([0.0, 0.0, 1.0, 1.0, 0.0])

    # # VULNERABILITY: Dead Neuron Detection
    # # TEACHING POINT: This test implicitly checks for the 'Dead ReLU' phenomenon. If
    # # the gradient calculation was faulty, a negative input might incorrectly contribute
    # # a non-zero gradient, causing instability. The expected zeros confirm neuron 'death'.
    assert np.array_equal(custom_grad, expected_grad), \
        f"🔴 ReLU gradient failed.\nExpected: {expected_grad}\nGot: {custom_grad}"

    print("✅ Custom Autodiff: ReLU gradient verified.")


@pytest.mark.autodiff
def test_exp_and_pow_gradients():
    """
    Verifies the Exp (e^x) and Pow (x^p) gradients, which are key for Softmax and Scaling.
    """
    # Input Data
    x_data = np.array([2.0, 3.0])

    # --- 1. EXPONENTIATION (e^x) VERIFICATION ---
    X_exp = Value(x_data, label='X_exp')
    E = X_exp.exp()  # E = [e^2, e^3]

    # Backpropagate: dL/dE = [1, 1]
    L_exp = E
    L_exp.grad = np.ones_like(L_exp.data)
    L_exp.backward()

    custom_grad_exp = X_exp.grad

    # Expected Gradient: dL/dx = dL/dE * dE/dx = 1 * e^x = E.data
    # # TEACHING POINT: The simplicity of the e^x derivative is leveraged here to confirm
    # # the mathematical correctness of the Softmax base operation.
    expected_grad_exp = L_exp.data  # [7.389..., 20.085...]

    assert np.allclose(custom_grad_exp, expected_grad_exp, atol=1e-5), \
        f"🔴 Exp gradient failed.\nExpected: {expected_grad_exp}\nGot: {custom_grad_exp}"

    # --- 2. POWER FUNCTION (x^p) VERIFICATION ---
    power = 0.5  # Used for sqrt(d_k) scaling
    X_pow = Value(x_data, label='X_pow')
    P = X_pow.pow(power)  # P = [2^0.5, 3^0.5]

    # Backpropagate: dL/dP = [1, 1]
    L_pow = P
    L_pow.grad = np.ones_like(L_pow.data)
    L_pow.backward()

    custom_grad_pow = X_pow.grad

    # Expected Gradient: dL/dx = dL/dP * dP/dx = 1 * p * x^(p-1)
    # 0.5 * [2^(0.5 - 1), 3^(0.5 - 1)] = 0.5 * [2^(-0.5), 3^(-0.5)]
    # # TEACHING POINT: This verifies the gradient of the Attention Score scaling factor,
    # # which is critical for preventing gradients from exploding or vanishing in the Attention block.
    expected_grad_pow = power * (x_data ** (power - 1))

    # # VULNERABILITY: Numerical Precision
    # # TEACHING POINT: Using np.allclose instead of np.array_equal acknowledges that floating-point
    # # errors are inevitable when dealing with custom and library-based mathematical implementations.
    assert np.allclose(custom_grad_pow, expected_grad_pow, atol=1e-5), \
        f"🔴 Pow gradient failed.\nExpected: {expected_grad_pow}\nGot: {custom_grad_pow}"

    print("✅ Custom Autodiff: Exp and Pow gradients verified.")