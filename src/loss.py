import numpy as np


def cross_entropy(y_pred, y_true):
    n = y_pred.shape[0]
    y_pred_clipped = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return -np.sum(y_true * np.log(y_pred_clipped)) / n


def one_hot(y, num_classes=10):
    n = len(y)
    y_oh = np.zeros((n, num_classes), dtype=float)
    y_oh[np.arange(n), y.astype(int)] = 1.0
    return y_oh


def cross_entropy_loss(y_true, y_pred):
    return cross_entropy(y_pred, y_true)


def cross_entropy_derivative(y_true, y_pred):
    n = y_true.shape[0]
    y_pred_clipped = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return -(y_true / y_pred_clipped) / n
