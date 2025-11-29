import numpy as np
from src.layers.linear import Linear
from src.layers.activations import ReLU


class MLP:
    """
    Multi-Layer Perceptron (MLP) with arbitrary layer sizes.

    TEACHING POINTS:
    - Forward Pass: Input propagates through each layer; ReLU adds nonlinearity.
    - Backward Pass: Gradients propagate backward layer by layer, enabling training via gradient descent.
    - Vulnerability: Deep networks amplify gradient information, making them sensitive to adversarial attacks like FGSM or PGD.
    """

    def __init__(self, layer_sizes):
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            # Add a Linear (dense) layer
            self.layers.append(Linear(layer_sizes[i], layer_sizes[i + 1]))
            # Add ReLU activation for all layers except the output
            if i < len(layer_sizes) - 2:
                self.layers.append(ReLU())

    def forward(self, x):
        """
        Forward pass through all layers.
        """
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        """
        Backward pass through all layers in reverse order.
        """
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        # TEACHING POINT: This accumulates gradients for all parameters in all layers.
        # VULNERABILITY: Reveals directions in input space that maximize loss, exploitable by gradient-based attacks.
        return grad

    def predict_proba(self, X):
        logits = self.forward(X)
        # Convert to probabilities using softmax
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    def predict(self, X):
        probs = self.predict_proba(X)
        return probs.argmax(axis=1)
