import numpy as np


class Linear:
    """
    Fully connected (dense) layer implementing forward and backward passes.

    TEACHING POINTS:
    - Forward: Linear transformation z = xW + b maps input features to output neurons.
    - Backward: Gradients are computed via chain rule, enabling weight updates during training.
    - Vulnerability: If weights are poorly initialized or gradients explode/vanish,
      the network may be highly sensitive to adversarial perturbations.
    """

    def __init__(self, in_dim, out_dim):
        # Initialize weights small to prevent exploding outputs early on
        self.W = np.random.randn(in_dim, out_dim) * 0.01
        # Initialize biases to zero
        self.b = np.zeros(out_dim)

    def forward(self, x):
        """
        Forward pass: computes the linear transformation.
        """
        self.x = x  # Store input for backprop
        # TEACHING POINT: This is the main affine transformation in neural nets
        z = x @ self.W + self.b
        return z

    def backward(self, grad):
        """
        Backward pass: computes gradients w.r.t. weights, biases, and input.
        """
        # Gradient w.r.t weights
        self.dW = self.x.T @ grad
        # Gradient w.r.t biases
        self.db = grad.sum(axis=0)
        # Gradient w.r.t input to propagate backward
        dx = grad @ self.W.T

        # VULNERABILITY: These gradients can be exploited by adversarial attacks
        # because they reveal directions in input space that change the output maximally.
        return dx
