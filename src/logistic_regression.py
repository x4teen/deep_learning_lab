"""
Logistic regression from scratch (NumPy only) on the Breast Cancer Wisconsin dataset.

Fill in every function marked Run with:
    python src/logistic_regression.py

Label note: in this dataset 0 = malignant, 1 = benign.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def load_data(test_size=0.2, seed=42):
    """Load the dataset and split it into train and test sets.

    Returns:
        X_train (n_train, 30), X_test (n_test, 30), y_train (n_train,), y_test (n_test,)
    """
    data = load_breast_cancer()
    X, y = data.data, data.target
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def standardize(X_train, X_test):
    """Scale features to mean 0 and std 1.

    Compute the mean and std from X_train ONLY, then apply them to both sets.
    Using test statistics would leak test information into training.

    Returns:
        X_train_scaled, X_test_scaled
    """
    X_mean = np.mean(X_train, axis=0)
    X_std = np.std(X_train, axis=0)

    # Apply standardization
    X_train_scaled = (X_train - X_mean) / X_std
    X_test_scaled = (X_test - X_mean) / X_std

    return X_train_scaled, X_test_scaled


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def sigmoid(z):
    """1 / (1 + e^-z), applied element-wise.

    Hint: clip z to about [-500, 500] so np.exp does not overflow.
    """
    return np.clip(1 / (1 + np.exp(-z)), 1e-12, 1 - 1e-12)  # Example implementation


def predict_proba(X, w, b):
    """Probability that each sample is class 1.

    Shapes: X (n, d), w (d,), b scalar -> returns (n,)
    """
    z = np.dot(X, w) + b
    return sigmoid(z)   


def compute_loss(y, p):
    """Binary cross-entropy: -mean(y*log(p) + (1-y)*log(1-p)).

    Hint: add a tiny eps (for example 1e-12), or clip p, so you never take log(0).
    """
    eps = 1e-12
    p = np.clip(p, eps, 1 - eps)
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return loss


def compute_gradients(X, y, p):
    """Gradients of the loss with respect to w and b.

        dw = X.T @ (p - y) / n
        db = mean(p - y)

    Returns:
        dw (d,), db scalar
    """
    dw = X.T @ (p - y) / len(y)
    db = np.mean(p - y)
    return dw, db

    
def train(X, y, lr=0.1, epochs=1000, verbose_every=100):
    """Batch gradient descent.

    1. Start w as zeros of shape (d,) and b = 0.0.
    2. Each epoch: p = predict_proba -> loss -> gradients -> update w and b.
    3. Append the loss to `losses` each epoch.

    Returns:
        w, b, losses (list of floats)
    """
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    losses = []

    for epoch in range(epochs):
        # forward pass, loss, gradients, parameter update
        p = predict_proba(X, w, b)
        loss = compute_loss(y, p)
        dw, db = compute_gradients(X, y, p)

        w -= lr * dw
        b -= lr * db

        losses.append(loss)

        if verbose_every and epoch % verbose_every == 0:
            print(f"epoch {epoch:5d}  loss {losses[-1]:.4f}")

    return w, b, losses


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def predict(X, w, b, threshold=0.5):
    """Hard 0/1 predictions."""
    p = predict_proba(X, w, b)
    return (p >= threshold).astype(int)


def evaluate(y_true, y_pred, positive=0):
    """Print accuracy, precision, recall and the confusion matrix.

    `positive=0` treats malignant as the positive class, because that is the
    case we most need to catch.

    Count these first:
        TP: predicted positive, actually positive
        FP: predicted positive, actually negative
        FN: predicted negative, actually positive
        TN: predicted negative, actually negative

    Returns:
        dict with accuracy, precision, recall
    """
    # Count the cases
    tp = np.sum((y_pred == positive) & (y_true == positive))
    fp = np.sum((y_pred == positive) & (y_true != positive))
    fn = np.sum((y_pred != positive) & (y_true == positive))
    tn = np.sum((y_pred != positive) & (y_true != positive))

    # Compute metrics
    accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    # Print results
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print("Confusion Matrix:")
    print(f"TP: {tp}, FP: {fp}")
    print(f"FN: {fn}, TN: {tn}")

    return {"accuracy": accuracy, "precision": precision, "recall": recall}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    X_train, X_test, y_train, y_test = load_data()
    X_train, X_test = standardize(X_train, X_test)

    w, b, losses = train(X_train, y_train, lr=0.1, epochs=10000)

    if plt is not None:
        plt.plot(losses)
        plt.xlabel("epoch")
        plt.ylabel("binary cross-entropy")
        plt.title("Training loss")
        plt.show()

    print("\n--- Train ---")
    evaluate(y_train, predict(X_train, w, b))
    print("\n--- Test ---")
    evaluate(y_test, predict(X_test, w, b))

    # Sanity check against scikit-learn (uncomment once your version works)
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=10000).fit(X_train, y_train)
    print(f"\nsklearn test accuracy: {clf.score(X_test, y_test):.4f}")


if __name__ == "__main__":
    main()
