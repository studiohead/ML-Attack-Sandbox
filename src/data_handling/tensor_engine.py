# src/data_handling/tensor_autodiff.py

import numpy as np


class Value:
    """
    Represents a tensor (NumPy array) value, maintains its computational history,
    and handles backpropagation via the Chain Rule.
    """

    def __init__(self, data, _children=(), _op='', label=''):
        # Data and grad are NumPy arrays
        self.data = np.array(data) if not isinstance(data, np.ndarray) else data
        self.grad = np.zeros_like(self.data)
        self._prev = set(_children)
        self._op = _op
        self.label = label
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data.shape={self.data.shape}, grad.shape={self.grad.shape}, op='{self._op}', label='{self.label}')"

    # --- ARITHMETIC OPERATIONS (Element-wise) ---

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            # Addition: Local gradient is 1. We must handle broadcasting (TODO: advanced logic needed here)
            # For now, we assume simple, non-broadcasted addition or rely on NumPy's automatic broadcasting.
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')  # Hadamard product

        def _backward():
            # Multiplication: dL/da = dL/dout * b, dL/db = dL/dout * a
            self.grad += out.grad * other.data
            other.grad += out.grad * self.data

        out._backward = _backward
        return out

    # --- MATRIX OPERATION (CRITICAL for LLM) ---

    def matmul(self, other):
        """ Implements Matrix Multiplication (Dot Product). """
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data @ other.data, (self, other), '@')

        def _backward():
            # Gradient w.r.t 'self': dL/d(self) = dL/d(out) @ other.T
            self_grad = out.grad @ other.data.T
            # Gradient w.r.t 'other': dL/d(other) = self.T @ dL/d(out)
            other_grad = self.data.T @ out.grad

            self.grad += self_grad
            other.grad += other_grad

        out._backward = _backward
        return out

    # --- NON-LINEARITIES AND SCALING ---

    def relu(self):
        """ Implements the Rectified Linear Unit (ReLU). """
        out = Value(np.maximum(0, self.data), (self,), 'ReLU')

        def _backward():
            # Local Gradient: 1 where input > 0, 0 otherwise
            relu_mask = (self.data > 0)
            self.grad += out.grad * relu_mask

        out._backward = _backward
        return out

    def exp(self):
        """ Implements the Exponential function (e^x), used in Softmax. """
        out = Value(np.exp(self.data), (self,), 'exp')

        def _backward():
            # Local Gradient: d(e^x)/dx = e^x, which is out.data
            self.grad += out.grad * out.data

        out._backward = _backward
        return out

    def pow(self, power):
        """ Implements the Power function (x^p), used for scaling. """
        assert isinstance(power, (int, float)), "Power must be a constant scalar."
        out = Value(self.data ** power, (self,), f'**{power}')

        def _backward():
            # Local Gradient: d(x^p)/dx = p * x^(p-1)
            grad_factor = power * (self.data ** (power - 1))
            self.grad += out.grad * grad_factor

        out._backward = _backward
        return out

    # --- Operator Wrappers ---
    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    # --- BACKWARD PASS ---

    def backward(self):
        """
        Runs the backpropagation algorithm by traversing the graph topologically.
        """
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # Initialize the final loss gradient dL/dL = 1.0 (as a matrix of ones)
        self.grad = np.ones_like(self.data)

        # Iterate backward and accumulate gradients via the Chain Rule
        for v in reversed(topo):
            v._backward()