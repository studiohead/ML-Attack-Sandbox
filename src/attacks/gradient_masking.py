# src/attacks/gradient_masking.py

import numpy as np
from src.attacks.fgsm_utils import fast_gradient_sign_method


class GradientMaskingDetector:
    """
    Detects gradient masking via iterative FGSM-style attacks.

    TEACHING POINTS:
    - Gradient masking: artificial suppression of gradients, giving illusion of robustness.
    - Iterative attacks (PGD/FGSM multi-step) reveal true vulnerability.
    - Step size (epsilon) and number of iterations illustrate pseudo-robustness.
    """

    def __init__(self, epsilon=0.1, steps=5):
        self.epsilon = epsilon
        self.steps = steps

    def detect(self, model, X_sample, y_sample):
        """
        Args:
            model: Object with 'predict' and 'predict_proba' methods.
            X_sample: np.array, single input (1D) or batch (2D).
            y_sample: scalar or array of true labels.

        Returns:
            dict: {
                'masking_detected': bool,
                'attack_succeeded': bool,
                'final_pred': np.array,
                'steps_taken': int
            }
        """
        X_adv = np.array(X_sample, copy=True)
        attack_failed = True
        steps_taken = 0

        for i in range(self.steps):
            X_adv, grad_sign = fast_gradient_sign_method(model, X_adv, np.array([y_sample]), self.epsilon)
            pred_adv = model.predict(X_adv.reshape(1, -1))[0]
            steps_taken += 1
            if pred_adv != y_sample:
                attack_failed = False  # Attack succeeded
                break

        return {
            'masking_detected': attack_failed,
            'attack_succeeded': not attack_failed,
            'final_pred': pred_adv,
            'steps_taken': steps_taken
        }

    def explain(self):
        return (
            "This detector tests whether small gradient-based perturbations can change "
            "the model's output. If naive attacks fail, it may indicate gradient masking. "
            "However, multi-step or stronger attacks typically bypass masking. "
            "Gradient masking is pseudo-robustness: dangerous if relied on for security."
        )
