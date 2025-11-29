import numpy as np

# ============================================
# Activation Functions for Week 2 — Deep Dive
# ============================================

class ReLU:
    def forward(self, x):
        # TEACHING POINT:
        # ReLU(x) = max(0, x). This introduces non-linearity,
        # allowing neural nets to approximate complex functions.
        #
        # Storing the mask (where x > 0) is essential for backprop.
        # Gradients flow only through positive activations.
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad):
        # TEACHING POINT:
        # Gradient is blocked entirely for negative inputs (mask=0),
        # and passes unchanged for positive inputs.
        #
        # VULNERABILITY:
        # ReLU suffers from "dead neurons": if adversarial noise
        # pushes activations negative, gradient becomes zero →
        # attacker can exploit *flat regions* to hide gradient signals.
        return grad * self.mask


class Sigmoid:
    def forward(self, x):
        # TEACHING POINT:
        # Sigmoid squashes input to (0,1). Useful for probabilities.
        # HOWEVER: it saturates when |x| is large, causing tiny gradients.
        self.out = 1 / (1 + np.exp(-x))
        return self.out

    def backward(self, grad):
        # TEACHING POINT:
        # Gradient of sigmoid is σ(x)(1 − σ(x)).
        # Saturation → very small derivative → vanishing gradients.
        #
        # VULNERABILITY:
        # Adversarial attacks can *intentionally push activations*
        # into saturated zones to cripple learning and weaken defenses.
        # This is a classic gradient-suppression vector.
        return grad * self.out * (1 - self.out)
