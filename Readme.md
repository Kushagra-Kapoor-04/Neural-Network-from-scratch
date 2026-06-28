# Neural Network from Scratch

A 2-layer neural network trained on MNIST handwritten digits using **nothing but NumPy**. Every component — forward pass, activation functions, loss computation, backpropagation, and weight updates — implemented manually without any ML framework.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-only-013243?style=flat&logo=numpy&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-97.97%25-2ea44f?style=flat)

---

## Why build from scratch?

Every ML framework (PyTorch, TensorFlow, JAX) calls `model.backward()` and the gradients appear. This project implements what that call actually does — matrix multiplications, chain rule derivatives, and weight updates written by hand. Understanding this is what separates engineers who use deep learning from engineers who understand it.

---

## Architecture

```
Input (784) → Hidden (128, ReLU) → Output (10, Softmax)
```

| Layer | Size | Activation | Parameters |
|---|---|---|---|
| Input | 784 | — | — |
| Hidden | 128 | ReLU | 784×128 + 128 = 100,480 |
| Output | 10 | Softmax | 128×10 + 10 = 1,290 |
| **Total** | | | **101,770** |

---

## Project structure

```
neural-network-from-scratch/
│
├── src/
│   ├── activations.py  # ReLU, Softmax and their derivatives
│   ├── loss.py         # Cross-entropy loss + one-hot encoding
│   ├── network.py      # NeuralNetwork class (forward + backward + update)
│   ├── train.py        # Mini-batch training loop + MNIST loader
│   └── evaluate.py     # Accuracy, confusion matrix, sample predictions
│
├── outputs/            # Committed — proof of work
│   ├── training_curves.png
│   └── sample_predictions.png
│
├── data/               # Gitignored — downloaded on first run
├── main.py
└── requirements.txt
```

---

## Quickstart

```bash
git clone https://github.com/Kushagra-Kapoor-04/neural-network-from-scratch.git
cd neural-network-from-scratch

pip install -r requirements.txt

# Download MNIST (~55MB, saved locally as .npy files)
python -c "
from sklearn.datasets import fetch_openml
import numpy as np, os
os.makedirs('data', exist_ok=True)
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
np.save('data/X.npy', X)
np.save('data/y.npy', y)
print('Done. Shape:', X.shape)
"

# Train and evaluate
python main.py
```

Training takes ~5–10 minutes on CPU. Plots are saved to `outputs/`.

---

## The math — implemented by hand

### Forward pass
```
Z1 = X · W1 + b1          # linear combination  (n, 784) @ (784, 128) = (n, 128)
A1 = ReLU(Z1)              # activation          (n, 128)
Z2 = A1 · W2 + b2          # linear combination  (n, 128) @ (128, 10)  = (n, 10)
A2 = Softmax(Z2)           # probabilities       (n, 10)  ← this is ŷ
```

### Loss (cross-entropy)
```
L = -(1/n) · Σ Σ y_true * log(ŷ)
```

### Backpropagation (chain rule)
```
dZ2 = A2 - y_true                    # output delta — Softmax+CE shortcut
dW2 = (1/n) · A1ᵀ · dZ2
db2 = (1/n) · Σ dZ2

dA1 = dZ2 · W2ᵀ
dZ1 = dA1 * ReLU'(Z1)               # element-wise ReLU derivative
dW1 = (1/n) · Xᵀ · dZ1
db1 = (1/n) · Σ dZ1
```

### Weight update (gradient descent)
```
W -= lr * dW
b -= lr * db
```

---

## Key implementation decisions

**He initialisation** — weights initialised as `randn * sqrt(2/fan_in)`. Prevents vanishing/exploding gradients in ReLU networks by keeping activation variance stable across layers.

**Softmax numerical stability** — subtracting the row max before `exp()` prevents overflow. `exp(1000)` → `inf`; `exp(1000-1000)` = 1. The output is mathematically identical.

**Softmax + Cross-Entropy shortcut** — the gradient of their combination simplifies to `A2 - y_true`. The messy Softmax Jacobian cancels with the CE derivative through the chain rule.

**Mini-batch gradient descent** — batch size 64. Full-batch uses too much memory and updates once per epoch. Single-sample (SGD) is too noisy. Mini-batches balance stability and speed — the same trade-off PyTorch's DataLoader makes.

**Stratified train-test split** — first 60k samples train, last 10k test, matching MNIST's official split.

---

## Results

| Metric | Value |
|---|---|
| Test accuracy | **97.97%** |
| Test errors | 203 / 10,000 |
| Train accuracy (epoch 50) | 100.00% |
| Train loss (epoch 50) | 0.0041 |
| Val loss (epoch 50) | 0.0701 |

### Training progression

| Epoch | Train loss | Val loss | Train acc | Val acc |
|---|---|---|---|---|
| 1 | 0.2392 | 0.2303 | 93.04% | 93.13% |
| 10 | 0.0488 | 0.0769 | 98.71% | 97.70% |
| 25 | 0.0146 | 0.0640 | 99.79% | 98.01% |
| 50 | 0.0041 | 0.0701 | 100.00% | 97.97% |

### Overfitting observation

From epoch 25 onward, val loss starts increasing (0.064 → 0.070) while train loss keeps dropping — classic overfitting. The model has memorised the training set. Val accuracy plateaued at ~98% regardless, because the generalisation capacity of this architecture on MNIST is naturally bounded. Next steps (dropout, L2 regularisation) would address this.

### Per-digit accuracy

```
0: 98.8%   1: 99.0%   2: 97.8%   3: 98.0%   4: 97.4%
5: 97.9%   6: 98.4%   7: 97.4%   8: 97.2%   9: 97.7%
```

Hardest confusions: 4→9 (12 errors), 7→9 (8 errors), 8→0 (6 errors) — visually similar digit pairs, not model failures.

---

## What `model.backward()` actually does

When you call `loss.backward()` in PyTorch, this is what happens — written out explicitly:

```python
# Output layer
dZ2 = A2 - y_true
dW2 = A1.T @ dZ2 / n
db2 = dZ2.sum(axis=0, keepdims=True) / n

# Hidden layer (chain rule)
dA1 = dZ2 @ W2.T
dZ1 = dA1 * (Z1 > 0)   # ReLU derivative: 1 if Z1 > 0, else 0
dW1 = X.T @ dZ1 / n
db1 = dZ1.sum(axis=0, keepdims=True) / n
```

PyTorch's autograd builds a computational graph and runs exactly these operations — just on tensors with GPU acceleration and arbitrary depth.

---

## Key concepts demonstrated

- **Forward pass** — matrix multiplication + activation functions producing predictions
- **Cross-entropy loss** — the right loss function for multi-class classification
- **Backpropagation** — chain rule applied through two layers manually
- **He initialisation** — weight initialisation strategy for ReLU networks
- **Mini-batch gradient descent** — why batch_size=64, not 1 or 60,000
- **Numerical stability** — why softmax subtracts the max before `exp()`
- **Overfitting** — reading the train/val loss divergence at epoch 25+

---

## Tech stack

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat&logoColor=white)

No PyTorch. No TensorFlow. No scikit-learn for training. Just NumPy.

---

## What's next

- [ ] Add dropout layer to reduce overfitting (val loss starts rising at epoch 25)
- [ ] L2 regularisation — add `lambda * W` penalty to weight gradients
- [ ] Adam optimiser from scratch — momentum + adaptive learning rates
- [ ] Extend to 3 layers and measure accuracy improvement
- [ ] Visualise learned weights as 28×28 images — see what each neuron responds to

---

## Author

**Kushagra Kapoor**
[GitHub](https://github.com/Kushagra-Kapoor-04) · [LinkedIn](https://linkedin.com/in/kushagra-kapoor-04)