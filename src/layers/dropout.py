import numpy as np

# ============================================================
# Dropout — Deep Dive (with adversarial vulnerability notes)
# ============================================================

class Dropout:
    def __init__(self, p=0.5):
        # TEACHING POINT:
        # p = probability of dropping a unit.
        # Keep-probability = (1 - p).
        # Dropout is a regularizer — it disrupts co-adaptation
        # so the network can't rely on single fragile paths.
        self.p = p

    def forward(self, x, training=True):
        # TEACHING POINT:
        # During training:
        #   - randomly zero out activations with probability p
        #   - rescale survivors by 1 / (1 - p) so expectation stays consistent
        #
        # During inference:
        #   - do nothing; use the full network deterministically
        if training:
            # mask ∈ {0, 1/(1-p)} with probability p and (1-p)
            self.mask = (np.random.rand(*x.shape) > self.p) / (1 - self.p)
            return x * self.mask

        return x  # inference mode (no randomness)

    def backward(self, grad):
        # TEACHING POINT:
        # Same mask applies to the gradient (chain rule).
        # Dropped activations contribute no gradient backward.
        return grad * self.mask

        # VULNERABILITY:
        # Dropout *seems* like it should help against attacks,
        # but several problems exist:
        #
        # 1. **Dropout does nothing at inference**, where attacks occur.
        #    → Model is deterministic during evaluation. No defense.
        #
        # 2. **Gradient masking illusion:**
        #    - During training, noise disrupts gradients slightly.
        #    - But at inference, there's no masking.
        #    - So white-box attackers simply compute gradients normally.
        #
        # 3. **Adaptive attackers bypass it effortlessly:**
        #    - PGD / FGSM uses the true inference graph.
        #    - Dropout is bypassed because it’s not active.
        #
        # 4. **Stochastic defenses are breakable:**
        #    - Expectation Over Transformation (EOT) allows attackers to
        #      average gradients across many dropout masks.
        #    - This removes the randomness completely.
        #
        # Summary:
        # Dropout regularizes training, but is NOT an adversarial defense.
        # Adding it thinking you are safer is classic *gradient masking*,
        # which gives a false sense of security and predictable failure.
