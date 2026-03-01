# ML Attack Sandbox

ML Attack Sandbox is an educational framework designed to explore **machine learning model vulnerabilities**.  
It provides tools, models, and experiments to **teach and demonstrate adversarial attacks, gradient masking, and white-box testing**.

---

## Features

- **Multi-Layer Perceptron (MLP)** and **Transformer models** with full forward/backward access  
- **Adversarial Attacks**: FGSM, PGD, and other gradient-based perturbations  
- **Gradient Masking Detection** to illustrate pseudo-robustness  
- **Visualization tools** to plot adversarial perturbations and decision boundaries  
- **Configurable datasets** and synthetic data generators for experimentation  

---

## Installation

1. Clone the repository:

   git clone git@github.com:studiohead/ml_attack_sandbox.git

2. Create a virtual environment and activate it:

   python -m venv .venv
   source .venv/bin/activate   # Linux/macOS
   .venv\Scripts\activate      # Windows

3. Install dependencies:

   pip install -r requirements.txt

---

## Usage

### Training / Experimenting

Run experiments using the included scripts:

- **MLP training & testing**:

      python run_logistic_regression.py

- **Custom models & attacks**:

      python main.py

### Visualization

- Use `src/models/fgsm_attack.py` functions to visualize FGSM perturbations.
- Gradient masking and iterative attacks can be explored via `src/models/gradient_masking.py` and `src/models/pgd_attack.py`.

---

## Teaching Points

- Forward and backward propagation in neural networks  
- How adversarial attacks exploit gradients  
- Gradient masking and its dangers  
- How perturbations reveal sensitive directions in input space  

---

## Folder Structure
```commandline
src/
├── layers/ # Linear, activations, attention, embeddings
├── model/ # MLP, Transformer, configurable models
├── attacks/ # Attack implementations and utilities
├── tokenizer/ # Tokenization utilities
├── utils/ # Embedding helpers, propagation utils
└── data/ # Sample datasets and processors
```
---

## License

Distributed under the **MIT License**. See `LICENSE` for details.

---

**Note:** This project is for **educational purposes only**. Do not use it for unauthorized attacks on external systems.