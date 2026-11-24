import numpy as np


class DigitClassifier:
    """A softmax classifier implemented in NumPy."""

    def __init__(self):
        self.weights = np.zeros((64, 10))
        self.bias = np.zeros(10)

    def train_step(self, x, y, learning_rate):
        logits = x @ self.weights + self.bias
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        log_probs = logits - np.log(exp_logits.sum(axis=1, keepdims=True))

        rows = np.arange(len(y))
        loss = -log_probs[rows, y].mean()
        gradient = np.exp(log_probs)
        gradient[rows, y] -= 1
        gradient /= len(y)

        self.weights -= learning_rate * (x.T @ gradient)
        self.bias -= learning_rate * gradient.sum(axis=0)
        return loss

    def predict(self, x):
        return (x @ self.weights + self.bias).argmax(axis=1)
