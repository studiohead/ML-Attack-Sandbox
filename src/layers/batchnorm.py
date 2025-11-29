import numpy as np

# ============================================================
# Batch Normalization — Deep Dive (with adversarial context)
# ============================================================

class BatchNorm:
    def __init__(self, dim, eps=1e-5, momentum=0.9):
        # TEACHING POINT:
        # gamma, beta → learnable affine parameters.
        # running_mean, running_var → used for inference stability.
        self.gamma = np.ones(dim)
        self.beta = np.zeros(dim)

        self.running_mean = np.zeros(dim)
        self.running_var = np.ones(dim)

        self.eps = eps               # numerical stability
        self.momentum = momentum     # EMA decay for stats

    def forward(self, x, training=True):
        # TEACHING POINT:
        # BatchNorm normalizes feature distributions so gradients
        # remain stable across layers → faster, deeper training.
        #
        # x_norm = (x - μ_batch) / sqrt(var_batch + eps)
        # y = γ * x_norm + β

        if training:
            mu = x.mean(axis=0)
            var = x.var(axis=0)

            self.x_centered = x - mu
            self.std_inv = 1 / np.sqrt(var + self.eps)

            # Update EMA stats
            self.running_mean = (
                self.momentum * self.running_mean +
                (1 - self.momentum) * mu
            )
            self.running_var = (
                self.momentum * self.running_var +
                (1 - self.momentum) * var
            )
        else:
            # TEACHING POINT:
            # In eval mode, use *running statistics* for stability.
            mu = self.running_mean
            self.std_inv = 1 / np.sqrt(self.running_var + self.eps)
            self.x_centered = x - mu

        # Normalization + learned scaling
        self.x_norm = self.x_centered * self.std_inv
        return self.gamma * self.x_norm + self.beta

    def backward(self, grad):
        # TEACHING POINT:
        # The backward pass for BatchNorm is famously tricky.
        # Full derivative involves:
        #   - dgamma: gradient through scaling
        #   - dbeta: shift parameter
        #   - dx: chain rule through normalization, variance, mean

        N = grad.shape[0]

        # Parameter grads
        dgamma = np.sum(grad * self.x_norm, axis=0)
        dbeta = grad.sum(axis=0)

        # TEACHING POINT:
        # dx_norm: undo affine transform
        dx_norm = grad * self.gamma

        # dvar: gradient through sqrt(var + eps)
        dvar = np.sum(dx_norm * self.x_centered * -0.5 * self.std_inv**3, axis=0)

        # dmu: gradient through mean shift
        dmu = (
            np.sum(dx_norm * -self.std_inv, axis=0) +
            dvar * np.mean(-2 * self.x_centered, axis=0)
        )

        # Final gradient wrt x
        dx = (
            dx_norm * self.std_inv +
            dvar * 2 * self.x_centered / N +
            dmu / N
        )

        # VULNERABILITY:
        # BatchNorm’s dependency on batch statistics allows
        # adversaries to:
        #
        #   1. Poison a batch so μ, σ² shift dramatically.
        #      → causes extreme activation scaling downstream.
        #
        #   2. Manipulate per-batch variance to amplify certain
        #      gradient directions (useful in PGD/white-box setups).
        #
        #   3. During inference, BN is deterministic, but during
        #      training, *batch composition itself becomes an attack
        #      surface*. This is a known phenomenon in “BN poisoning”.
        #
        # In short: BatchNorm stabilizes training but adds a subtle
        # side-channel via batch statistics that adversaries can push.
        return dx
