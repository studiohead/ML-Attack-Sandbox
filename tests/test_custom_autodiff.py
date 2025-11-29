# /tests/test_custom_autodiff.py
import pytest
import numpy as np
from src.data_handling.tensor_engine import Value

# --- Verification Test for Non-Linearities ---

@pytest.mark.autodiff
def test_relu_gradient():
    """
    Verifies the ReLU gradient calculation for both positive and negative inputs.
    d(ReLU)/dx = 1 if x > 0, 0 otherwise.
    """
    input_data = np.array([-2.0, 0.0, 3.0, 5.0, -1.0])
    X = Value(input_data, label='X')
    R = X.relu()
    L = R
    L.grad = np.ones_like(L.data)
    L.backward()

    custom_grad = X.grad
    expected_grad = np.array([0.0, 0.0, 1.0, 1.0, 0.0])

    assert np.array_equal(custom_grad, expected_grad), \
        f"🔴 ReLU gradient failed.\nExpected: {expected_grad}\nGot: {custom_grad}"
    print("✅ Custom Autodiff: ReLU gradient verified.")


@pytest.mark.autodiff
def test_exp_and_pow_gradients():
    """
    Verifies the Exp (e^x) and Pow (x^p) gradients, which are key for Softmax and Scaling.
    """
    x_data = np.array([2.0, 3.0])

    # --- Exponentiation ---
    X_exp = Value(x_data, label='X_exp')
    E = X_exp.exp()
    L_exp = E
    L_exp.grad = np.ones_like(L_exp.data)
    L_exp.backward()

    custom_grad_exp = X_exp.grad
    expected_grad_exp = L_exp.data
    assert np.allclose(custom_grad_exp, expected_grad_exp, atol=1e-5), \
        f"🔴 Exp gradient failed.\nExpected: {expected_grad_exp}\nGot: {custom_grad_exp}"

    # --- Power function ---
    power = 0.5
    X_pow = Value(x_data, label='X_pow')
    P = X_pow.pow(power)
    L_pow = P
    L_pow.grad = np.ones_like(L_pow.data)
    L_pow.backward()

    custom_grad_pow = X_pow.grad
    expected_grad_pow = power * (x_data ** (power - 1))
    assert np.allclose(custom_grad_pow, expected_grad_pow, atol=1e-5), \
        f"Pow gradient failed.\nExpected: {expected_grad_pow}\nGot: {custom_grad_pow}"

    print("✅ Custom Autodiff: Exp and Pow gradients verified.")
