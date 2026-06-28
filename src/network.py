import numpy as np

from src.activations import relu, relu_derivative, softmax
from src.loss import cross_entropy


class NeuralNetwork:
    def __init__(self, input_size=784, hidden_size=128, output_size=10, lr=0.1, seed=42):
        np.random.seed(seed)
        self.lr = lr

        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, output_size))

        self.X = None
        self.Z1 = None
        self.A1 = None
        self.Z2 = None
        self.A2 = None

        self.dW1 = None
        self.db1 = None
        self.dW2 = None
        self.db2 = None

    def forward(self, X):
        self.X = X
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = relu(self.Z1)
        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = softmax(self.Z2)
        return self.A2

    def backward(self, X, y_true):
        n = X.shape[0]

        dZ2 = self.A2 - y_true
        self.dW2 = (self.A1.T @ dZ2) / n
        self.db2 = np.sum(dZ2, axis=0, keepdims=True) / n

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * relu_derivative(self.Z1)
        self.dW1 = (X.T @ dZ1) / n
        self.db1 = np.sum(dZ1, axis=0, keepdims=True) / n

        return self.dW1, self.db1, self.dW2, self.db2

    def update(self):
        self.W1 -= self.lr * self.dW1
        self.b1 -= self.lr * self.db1
        self.W2 -= self.lr * self.dW2
        self.b2 -= self.lr * self.db2

    def predict(self, X):
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def loss(self, X, y_true):
        probs = self.forward(X)
        return cross_entropy(probs, y_true)
