# /tests/test_unit_math.py

import pytest
import torch
import torch.nn as nn


# --- 1. TEST LINEAR ALGEBRA (Dot Product) ---

@pytest.mark.math
def test_matrix_multiplication_dot_product():
    """
    Verifies the accuracy of a matrix multiplication (dot product),
    the fundamental operation in every layer (Attention, FFN).
    """
    # Simple input tensor (2x3)
    A = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    # Simple weight tensor (3x2)
    B = torch.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])

    # Expected result calculated manually:
    # Row 1: (1*7 + 2*9 + 3*11) = 58.0
    # Row 2: (4*7 + 5*9 + 6*11) = 139.0
    expected_output = torch.tensor([[58.0, 64.0], [139.0, 154.0]])

    # Calculate the actual matrix multiplication
    C = torch.matmul(A, B)

    # ASSERTION MUST BE INSIDE THE FUNCTION
    assert torch.allclose(C, expected_output), "Matrix multiplication (Dot Product) is incorrect."
    # The print statement must also be inside the function
    print("✅ Dot Product (Matrix Multiplication) confirmed to be accurate.")


# -------------------------------------------------------------------

## 2. TEST GRADIENT FLOW (The Chain Rule) ---

@pytest.mark.math
@pytest.mark.gradient
def test_simple_chain_rule_flow():
    """
    Verifies that the gradient (dL/dx) is correctly calculated and flows backward
    through a simple two-step computational chain (Multiplication + Addition).
    This confirms the core principle of the Chain Rule needed for FGSM.
    """
    # 1. Setup Input: x = 2.0, requires gradient tracking
    x = torch.tensor([2.0], requires_grad=True)

    # Define a target value for the scalar constant (c)
    c = torch.tensor([5.0])

    # --- FORWARD PASS (The Computational Chain) ---
    # Step 1 (Multiplication): y = x * c
    y = x * c

    # Step 2 (Addition): z = y + 10.0
    z = y + 10.0

    # Step 3 (Loss Function): L = z^2
    L = z.pow(2)

    # --- BACKWARD PASS (The Chain Rule in action) ---
    L.backward()

    # Total Gradient (Chain Rule): dL/dX = 200.0
    expected_grad = torch.tensor([200.0])

    # ASSERTION MUST BE INSIDE THE FUNCTION
    assert torch.allclose(x.grad, expected_grad), \
        f"Gradient (Chain Rule) calculation is incorrect. Expected {expected_grad.item()}, got {x.grad.item()}"
    print(f"✅ Simple Gradient Flow (Chain Rule) confirmed to be correct: {x.grad.item()}")


# -------------------------------------------------------------------

## 3. TEST ADVERSARIAL PERTURBATION INPUT (The `_forward_from_embeddings` Path) ---

@pytest.mark.math
@pytest.mark.gradient
def test_forward_from_embeddings_requires_grad(loaded_llm_model):
    """
    Verifies that the `_forward_from_embeddings` helper method preserves
    the necessary gradient tracking for the input vector (x_embed).
    This is CRITICAL for the FGSM test to work.
    """
    model = loaded_llm_model
    model.zero_grad()

    # Create a dummy input embedding tensor, explicitly requiring gradient
    x_embed = torch.rand(1, 10, model.d_model, requires_grad=True)

    # Run the custom forward pass
    output = model._forward_from_embeddings(x_embed)

    # The output should have a gradient function (grad_fn), meaning it is part
    # of the computational graph that leads back to x_embed.
    assert output.grad_fn is not None, "Output does not track history. Gradient cannot flow back."

    # Force a backward pass with a dummy loss to confirm the gradient is calculated
    dummy_loss = output.sum()
    dummy_loss.backward()

    # Check if the gradient was computed on the input tensor
    assert x_embed.grad is not None, "Backward pass failed to compute gradient on x_embed."
    print("✅ `_forward_from_embeddings` successfully tracks and computes input gradients.")