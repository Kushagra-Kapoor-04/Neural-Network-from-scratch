import os

import matplotlib.pyplot as plt
import numpy as np


def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def confusion_matrix(y_true, y_pred, num_classes=10):
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true_label, predicted_label in zip(y_true, y_pred):
        matrix[int(true_label), int(predicted_label)] += 1
    return matrix


def plot_history(history, outputs_dir="outputs"):
    os.makedirs(outputs_dir, exist_ok=True)
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train")
    plt.plot(epochs, history["val_loss"], label="Validation", linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Cross-entropy Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, "loss_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, np.array(history["train_acc"]) * 100.0, label="Train")
    plt.plot(epochs, np.array(history["val_acc"]) * 100.0, label="Validation", linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, "accuracy_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Validation", linestyle="--")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Cross-entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, np.array(history["train_acc"]) * 100.0, label="Train")
    axes[1].plot(epochs, np.array(history["val_acc"]) * 100.0, label="Validation", linestyle="--")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(outputs_dir, "training_curves.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sample_predictions(model, X_test, y_test, n=20, outputs_dir="outputs"):
    os.makedirs(outputs_dir, exist_ok=True)
    sample_count = min(n, len(X_test))
    predictions = model.predict(X_test[:sample_count])

    rows = int(np.ceil(sample_count / 5))
    fig, axes = plt.subplots(rows, 5, figsize=(12, 2.6 * rows))
    axes = np.array(axes).reshape(-1)

    for index, ax in enumerate(axes):
        ax.axis("off")
        if index >= sample_count:
            continue
        image = X_test[index].reshape(28, 28)
        ax.imshow(image, cmap="gray")
        color = "green" if predictions[index] == y_test[index] else "red"
        ax.set_title(f"Pred: {predictions[index]} | True: {y_test[index]}", color=color, fontsize=10)

    plt.suptitle("Sample Predictions", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, "sample_predictions.png"), dpi=150, bbox_inches="tight")
    plt.close()


def print_confusion_matrix(matrix):
    print("\nConfusion matrix:")
    header = "     " + " ".join(f"{index:>4d}" for index in range(matrix.shape[1]))
    print(header)
    for index, row in enumerate(matrix):
        values = " ".join(f"{value:>4d}" for value in row)
        print(f"{index:>3d}: {values}")


def final_report(model, X_test, y_test):
    predictions = model.predict(X_test)
    acc = accuracy(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)

    print("\n" + "=" * 50)
    print("FINAL TEST RESULTS")
    print("=" * 50)
    print(f"Test accuracy: {acc * 100:.2f}%")
    print(f"Test errors:   {(predictions != y_test).sum()} / {len(y_test)}")
    print("=" * 50)

    print_confusion_matrix(matrix)

    print("\nPer-digit accuracy:")
    for digit in range(matrix.shape[0]):
        total = matrix[digit].sum()
        digit_acc = matrix[digit, digit] / total if total else 0.0
        bar = "█" * int(digit_acc * 20)
        print(f"  {digit}: {bar:<20} {digit_acc * 100:.1f}%")


def evaluate(model, X_test, y_test, outputs_dir="outputs"):
    final_report(model, X_test, y_test)
    plot_sample_predictions(model, X_test, y_test, outputs_dir=outputs_dir)
