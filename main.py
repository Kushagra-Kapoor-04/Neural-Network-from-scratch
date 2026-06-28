import os

from src.evaluate import final_report, plot_history, plot_sample_predictions
from src.network import NeuralNetwork
from src.train import load_mnist, train


def main():
    os.makedirs("outputs", exist_ok=True)

    X_train, X_test, y_train, y_test = load_mnist()

    model = NeuralNetwork(
        input_size=784,
        hidden_size=128,
        output_size=10,
        lr=0.1,
    )

    history = train(
        model,
        X_train,
        y_train,
        X_test,
        y_test,
        epochs=50,
        batch_size=64,
    )

    plot_history(history)
    plot_sample_predictions(model, X_test, y_test)
    final_report(model, X_test, y_test)


if __name__ == "__main__":
    main()
