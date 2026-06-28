import os

import numpy as np

from src.loss import one_hot


def _load_array(path):
    if not os.path.exists(path):
        return None
    return np.load(path)


def load_mnist(data_dir="data", train_size=60000):
    x_path = os.path.join(data_dir, "X.npy")
    y_path = os.path.join(data_dir, "y.npy")

    X = _load_array(x_path)
    y = _load_array(y_path)

    if X is None or y is None:
        try:
            from sklearn.datasets import fetch_openml
        except ImportError as exc:
            raise ImportError(
                "MNIST .npy files were not found in data/. Install scikit-learn or add X.npy/y.npy."
            ) from exc

        mnist = fetch_openml("mnist_784", version=1, as_frame=False)
        X = mnist.data.astype(np.float32)
        y = mnist.target.astype(int)

        os.makedirs(data_dir, exist_ok=True)
        np.save(x_path, X)
        np.save(y_path, y)

    X = X.astype(np.float32)
    if X.max() > 1.0:
        X = X / 255.0

    y = y.astype(int)
    total_samples = X.shape[0]
    split_index = train_size if total_samples >= train_size else int(total_samples * 0.8)
    if split_index <= 0 or split_index >= total_samples:
        raise ValueError("MNIST dataset must contain at least two samples.")

    X_train = X[:split_index]
    X_test = X[split_index:]
    y_train = y[:split_index]
    y_test = y[split_index:]

    return X_train, X_test, y_train, y_test


def train(model, X_train, y_train, X_val, y_val, epochs=50, batch_size=64):
    n = X_train.shape[0]
    y_train_oh = one_hot(y_train)
    y_val_oh = one_hot(y_val)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    for epoch in range(1, epochs + 1):
        indices = np.random.permutation(n)
        X_shuffled = X_train[indices]
        y_shuffled = y_train_oh[indices]

        for start in range(0, n, batch_size):
            X_batch = X_shuffled[start:start + batch_size]
            y_batch = y_shuffled[start:start + batch_size]
            model.forward(X_batch)
            model.backward(X_batch, y_batch)
            model.update()

        train_loss = model.loss(X_train, y_train_oh)
        val_loss = model.loss(X_val, y_val_oh)
        train_acc = (model.predict(X_train) == y_train).mean()
        val_acc = (model.predict(X_val) == y_val).mean()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
                f"Acc: {train_acc * 100:.2f}%/{val_acc * 100:.2f}%"
            )

    return history
