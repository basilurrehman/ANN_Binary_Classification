"""Basic Neural Network for Binary Classification

Single-file university project implementation.
Uses the ReLU + Sigmoid ANN engine from AI_Project1 inside the ai.py pipeline.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import streamlit as st
except ImportError:
    st = None

from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning


# -----------------------------------------------------------------------------
# 1. PROJECT SETTINGS
# -----------------------------------------------------------------------------

DATA_PATH = Path(__file__).with_name("data.csv")
TARGET_COLUMN = "diagnosis"
HIDDEN_LAYER_SIZES = [2, 4, 8, 16, 32]
RANDOM_SEEDS = [11, 22, 33, 44, 55]
TEST_SIZE = 0.20


# -----------------------------------------------------------------------------
# 2. SMALL MATHEMATICAL FUNCTIONS (AI_Project1 ANN engine)
# -----------------------------------------------------------------------------

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def relu(z):
    return np.maximum(0, z)


def binary_cross_entropy(y_true, y_probability):
    eps = 1e-8
    return float(-np.mean(
        y_true * np.log(y_probability + eps)
        + (1.0 - y_true) * np.log(1.0 - y_probability + eps)
    ))


def accuracy(y_true, y_probability):
    return float(np.mean((y_probability >= 0.5) == y_true))


# -----------------------------------------------------------------------------
# 3. DATA LOADING, INSPECTION, CLEANING, AND PREPROCESSING (from ai.py)
# -----------------------------------------------------------------------------

def load_dataframe(uploaded_file=None):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return pd.read_csv(DATA_PATH)


def stratified_split_indices(y, test_size=0.20, random_state=42):
    rng = np.random.default_rng(random_state)
    train_indices, test_indices = [], []

    for class_value in np.unique(y):
        class_indices = np.where(y == class_value)[0]
        rng.shuffle(class_indices)
        n_test = max(1, min(int(round(len(class_indices) * test_size)), len(class_indices) - 1))
        test_indices.extend(class_indices[:n_test])
        train_indices.extend(class_indices[n_test:])

    train_indices = np.array(train_indices, dtype=int)
    test_indices = np.array(test_indices, dtype=int)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return train_indices, test_indices


def prepare_data(dataframe, test_size=TEST_SIZE, random_state=42):
    if TARGET_COLUMN not in dataframe.columns:
        raise ValueError(f"The CSV must contain a '{TARGET_COLUMN}' column.")

    df = dataframe.copy()
    original_rows = len(df)
    df = df.dropna(axis=1, how="all")
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip().str.upper()
    df = df[df[TARGET_COLUMN].isin(["B", "M"])].reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid B/M diagnosis labels were found.")

    feature_columns = []
    for column in df.columns:
        if column == TARGET_COLUMN or column.lower() == "id":
            continue
        numeric_column = pd.to_numeric(df[column], errors="coerce")
        if numeric_column.notna().any():
            df[column] = numeric_column
            feature_columns.append(column)

    feature_columns = [c for c in feature_columns if df[c].notna().any()]
    if not feature_columns:
        raise ValueError("No numeric predictor columns were found.")

    X = df[feature_columns].to_numpy(dtype=float)
    y = df[TARGET_COLUMN].map({"B": 0, "M": 1}).to_numpy(dtype=int).reshape(-1, 1)

    train_idx, test_idx = stratified_split_indices(y.ravel(), test_size, random_state)
    X_train_raw, X_test_raw = X[train_idx].copy(), X[test_idx].copy()
    y_train, y_test = y[train_idx].copy(), y[test_idx].copy()

    medians = np.nanmedian(X_train_raw, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    train_missing = np.isnan(X_train_raw)
    test_missing = np.isnan(X_test_raw)
    X_train_raw[train_missing] = np.take(medians, np.where(train_missing)[1])
    X_test_raw[test_missing] = np.take(medians, np.where(test_missing)[1])

    means = X_train_raw.mean(axis=0)
    stds = X_train_raw.std(axis=0)
    stds[stds == 0] = 1.0
    X_train = (X_train_raw - means) / stds
    X_test = (X_test_raw - means) / stds

    metadata = {
        "original_rows": original_rows,
        "rows_after_cleaning": len(df),
        "duplicates_removed": duplicate_count,
        "feature_columns": feature_columns,
        "all_missing_columns_removed": [c for c in dataframe.columns if dataframe[c].isna().all()],
        "class_counts": df[TARGET_COLUMN].value_counts().to_dict(),
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "medians": medians,
        "means": means,
        "stds": stds,
    }
    return X_train, X_test, y_train, y_test, metadata


def stratified_validation_split(X, y, validation_size=0.15, random_state=999):
    fit_idx, val_idx = stratified_split_indices(y.ravel(), test_size=validation_size, random_state=random_state)
    return X[fit_idx], X[val_idx], y[fit_idx], y[val_idx]


# -----------------------------------------------------------------------------
# 4. ANN ENGINE — PRESERVED FROM AI_Project1 (ReLU + Sigmoid, full-batch GD)
# -----------------------------------------------------------------------------

class ScratchANN:
    def __init__(self, input_size, hidden_size=8, learning_rate=0.1,
                 epochs=1000, batch_size=None, random_state=42):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

        np.random.seed(random_state)
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, 1) * np.sqrt(1.0 / hidden_size)
        self.b2 = np.zeros((1, 1))
        self.history = {"loss": [], "validation_loss": []}

    def forward(self, X):
        Z1 = X @ self.W1 + self.b1
        A1 = relu(Z1)
        Z2 = A1 @ self.W2 + self.b2
        A2 = sigmoid(Z2)
        return A2, {"X": X, "Z1": Z1, "A1": A1, "A2": A2}

    def compute_gradients(self, X, y):
        m = X.shape[0]
        A2, cache = self.forward(X)
        Z1, A1 = cache["Z1"], cache["A1"]

        dZ2 = A2 - y
        dW2 = (A1.T @ dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (Z1 > 0)
        dW1 = (X.T @ dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}, A2

    def update_parameters(self, gradients):
        self.W2 -= self.learning_rate * gradients["W2"]
        self.b2 -= self.learning_rate * gradients["b2"]
        self.W1 -= self.learning_rate * gradients["W1"]
        self.b1 -= self.learning_rate * gradients["b1"]

    def fit(self, X, y, X_validation=None, y_validation=None):
        self.history = {"loss": [], "validation_loss": []}
        for _ in range(self.epochs):
            gradients, _ = self.compute_gradients(X, y)
            self.update_parameters(gradients)

            train_probs, _ = self.forward(X)
            self.history["loss"].append(binary_cross_entropy(y, train_probs))

            if X_validation is not None and y_validation is not None:
                val_probs, _ = self.forward(X_validation)
                self.history["validation_loss"].append(binary_cross_entropy(y_validation, val_probs))
        return self

    def predict_proba(self, X):
        probs, _ = self.forward(X)
        return probs

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def gradient_check(self, X, y, epsilon=1e-5):
        analytical, _ = self.compute_gradients(X, y)
        params = {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}
        numerical = {}

        for name, param in params.items():
            numerical[name] = np.zeros_like(param)
            for idx in np.ndindex(param.shape):
                orig = param[idx]
                param[idx] = orig + epsilon
                plus_loss = binary_cross_entropy(y, self.forward(X)[0])
                param[idx] = orig - epsilon
                minus_loss = binary_cross_entropy(y, self.forward(X)[0])
                param[idx] = orig
                numerical[name][idx] = (plus_loss - minus_loss) / (2.0 * epsilon)

        num = sum(np.sum(np.abs(analytical[k] - numerical[k])) for k in params)
        den = sum(np.sum(np.abs(analytical[k]) + np.abs(numerical[k])) for k in params)
        return float(num / (den + 1e-12))


# -----------------------------------------------------------------------------
# 5. EVALUATION, EXPERIMENTS, PLOTS, STREAMLIT & CLI (from ai.py)
# -----------------------------------------------------------------------------

def classification_metrics(y_true, y_pred):
    true = y_true.ravel().astype(int)
    pred = y_pred.ravel().astype(int)
    tn = int(np.sum((true == 0) & (pred == 0)))
    fp = int(np.sum((true == 0) & (pred == 1)))
    fn = int(np.sum((true == 1) & (pred == 0)))
    tp = int(np.sum((true == 1) & (pred == 1)))
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "accuracy": acc, "precision": precision, "recall": recall, "f1": f1,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "confusion_matrix": np.array([[tn, fp], [fn, tp]]),
    }


def run_experiments(X_train, y_train, X_test, y_test,
                    learning_rate=0.1, epochs=1000, batch_size=None,
                    hidden_sizes=None, seeds=None):
    hidden_sizes = hidden_sizes or HIDDEN_LAYER_SIZES
    seeds = seeds or RANDOM_SEEDS
    X_fit, X_val, y_fit, y_val = stratified_validation_split(X_train, y_train)

    rows = []
    best_curve_model, best_curve_score = None, -1.0
    for hidden_size in hidden_sizes:
        for seed in seeds:
            model = ScratchANN(X_train.shape[1], hidden_size, learning_rate, epochs, batch_size, seed)
            model.fit(X_fit, y_fit, X_val, y_val)
            val_acc = classification_metrics(y_val, model.predict(X_val))["accuracy"]
            rows.append({"hidden_neurons": hidden_size, "seed": seed, "validation_accuracy": val_acc})
            if val_acc > best_curve_score:
                best_curve_score, best_curve_model = val_acc, model

    experiment_df = pd.DataFrame(rows)
    summary_df = (
        experiment_df.groupby("hidden_neurons")
        .agg(
            validation_accuracy_mean=("validation_accuracy", "mean"),
            validation_accuracy_std=("validation_accuracy", "std"),
        )
        .reset_index()
    )
    best_hidden = int(summary_df.loc[summary_df["validation_accuracy_mean"].idxmax(), "hidden_neurons"])

    final_model = ScratchANN(X_train.shape[1], best_hidden, learning_rate, epochs, batch_size, 42)
    final_model.fit(X_train, y_train)
    final_test_prediction = final_model.predict(X_test)
    final_test_metrics = classification_metrics(y_test, final_test_prediction)

    baseline = MLPClassifier(
        hidden_layer_sizes=(best_hidden,), activation="tanh", solver="sgd",
        learning_rate_init=learning_rate, max_iter=max(epochs, 500), random_state=42,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        baseline.fit(X_train, y_train.ravel())
    baseline_prediction = baseline.predict(X_test).reshape(-1, 1)
    baseline_metrics = classification_metrics(y_test, baseline_prediction)

    return {
        "runs": experiment_df,
        "summary": summary_df,
        "best_hidden": best_hidden,
        "best_curve_model": best_curve_model,
        "final_model": final_model,
        "final_test_metrics": final_test_metrics,
        "baseline_metrics": baseline_metrics,
        "y_test": y_test,
        "final_test_prediction": final_test_prediction,
    }


def plot_learning_curves(model):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(model.history["loss"], label="Training loss")
    if model.history["validation_loss"]:
        ax.plot(model.history["validation_loss"], label="Validation loss")
    ax.set_title("Learning curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary cross-entropy loss")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_hidden_size_comparison(summary_df):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(
        summary_df["hidden_neurons"],
        summary_df["validation_accuracy_mean"],
        yerr=summary_df["validation_accuracy_std"].fillna(0),
        marker="o", capsize=4,
    )
    ax.set_title("Validation accuracy versus hidden-layer size")
    ax.set_xlabel("Number of hidden neurons")
    ax.set_ylabel("Mean validation accuracy across seeds")
    ax.set_xticks(summary_df["hidden_neurons"])
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(matrix, title="Confusion matrix"):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    image = ax.imshow(matrix)
    ax.set_title(title)
    ax.set_xticks([0, 1], labels=["Benign (0)", "Malignant (1)"])
    ax.set_yticks([0, 1], labels=["Benign (0)", "Malignant (1)"])
    for (r, c), v in np.ndenumerate(matrix):
        ax.text(c, r, str(v), ha="center", va="center")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def command_line_demo():
    df = load_dataframe()
    X_train, X_test, y_train, y_test, metadata = prepare_data(df)
    print("Dataset rows after cleaning:", metadata["rows_after_cleaning"])
    print("Feature count:", len(metadata["feature_columns"]))
    print("Class counts:", metadata["class_counts"])
    print("Train/test rows:", metadata["train_rows"], metadata["test_rows"])
    print("Metadata:")
    for k, v in metadata.items():
        print(f"{k}: {v}")
    check_model = ScratchANN(X_train.shape[1], hidden_size=4, random_state=7)
    print(f"Gradient-check relative error: {check_model.gradient_check(X_train[:5], y_train[:5]):.3e}")
    results = run_experiments(X_train, y_train, X_test, y_test)
    print("\nExperiment summary:\n", results["summary"].to_string(index=False))
    print("\nBest hidden size:", results["best_hidden"])
    print("Custom ANN test metrics:", results["final_test_metrics"])
    print("MLP baseline metrics:", results["baseline_metrics"])


if __name__ == "__main__":
    if st is not None and st.runtime.exists():
        st.title("ANN Binary Classifier Lab")
        uploaded = st.file_uploader("Upload your data.csv", type=["csv"])
        try:
            df = load_dataframe(uploaded)
            X_train, X_test, y_train, y_test, metadata = prepare_data(df)
            results = run_experiments(X_train, y_train, X_test, y_test)
            st.dataframe(results["summary"].round(4), use_container_width=True)
            st.pyplot(plot_hidden_size_comparison(results["summary"]))
            st.pyplot(plot_learning_curves(results["best_curve_model"]))
            st.pyplot(plot_confusion_matrix(results["final_test_metrics"]["confusion_matrix"]))
        except Exception as err:
            st.error(str(err))
    else:
        command_line_demo()
