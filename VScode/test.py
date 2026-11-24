import numpy as np

from model import DigitClassifier
from train import CHECKPOINT, load_split


def main():
    _, x_test, _, y_test = load_split()
    model = DigitClassifier()
    with np.load(CHECKPOINT) as checkpoint:
        model.weights = checkpoint["weights"]
        model.bias = checkpoint["bias"]
    accuracy = (model.predict(x_test) == y_test).mean()
    print(f"Test accuracy: {accuracy:.2%}")


if __name__ == "__main__":
    main()
