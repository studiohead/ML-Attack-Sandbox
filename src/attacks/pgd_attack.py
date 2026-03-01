# src/attacks/pgd_attack.py

import numpy as np

def pgd_attack(model, x, y, eps=0.1, alpha=0.01, steps=40):
    x_adv = x.copy()

    for _ in range(steps):
        logits = model.forward(x_adv)
        grad = logits - y  # placeholder loss grad
        grad = model.backward(grad)

        x_adv = x_adv + alpha * np.sign(grad)
        x_adv = np.clip(x_adv, x - eps, x + eps)

    return x_adv
