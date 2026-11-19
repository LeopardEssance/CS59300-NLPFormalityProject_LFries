"""Create comparison figures for available formality models."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODEL_COLORS = {
    "cnn": "#176B87",
    "bilstm": "#D95F59",
    "linear": "#5E3C99",
    "bert": "#E69F00",
}
MODEL_LABELS = {
    "cnn": "CNN",
    "bilstm": "BiLSTM",
    "linear": "TF-IDF + Ridge",
    "bert": "DistilBERT",
}


def load_json(path):
    """Load one experiment artifact."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def model_files(results_dir, suffix):
    """Return available model artifacts for a filename suffix."""
    results_dir = Path(results_dir)
    return {
        model: results_dir / f"{model}_{suffix}.json"
        for model in MODEL_LABELS
        if (results_dir / f"{model}_{suffix}.json").exists()
    }


def save_figure(figure, output_dir, filename):
    """Save one figure with consistent sizing and resolution."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_dir / filename, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_metric_comparison(results_dir, output_dir):
    """Plot MAE, RMSE, and R2 for each available model."""
    files = model_files(results_dir, "test_metrics")
    metrics = ["mae", "rmse", "r2"]
    values = {metric: [load_json(files[model])[metric] for model in files] for metric in metrics}
    models = list(files)
    figure, axes = plt.subplots(1, 3, figsize=(9, 3.5))
    for axis, metric in zip(axes, metrics):
        axis.bar(
            [MODEL_LABELS[model] for model in models],
            values[metric],
            color=[MODEL_COLORS[model] for model in models],
        )
        axis.set_title(metric.upper() if metric != "r2" else r"$R^2$")
        axis.set_ylabel("Score")
        axis.grid(axis="y", alpha=0.25)
    save_figure(figure, output_dir, "metric_comparison.png")


def load_predictions(results_dir):
    """Load prediction records keyed by model."""
    return {model: load_json(path) for model, path in model_files(results_dir, "test_predictions").items()}


def plot_predicted_vs_actual(results_dir, output_dir):
    """Compare predicted and target scores with an ideal y=x reference."""
    predictions = load_predictions(results_dir)
    figure, axes = plt.subplots(1, len(predictions), figsize=(5 * len(predictions), 4), squeeze=False)
    for axis, (model, records) in zip(axes[0], predictions.items()):
        targets = [record["target"] for record in records]
        values = [record["prediction"] for record in records]
        axis.scatter(targets, values, s=8, alpha=0.25, color=MODEL_COLORS[model])
        axis.plot([-3, 3], [-3, 3], "k--", linewidth=1)
        axis.set_title(MODEL_LABELS[model])
        axis.set_xlabel("Actual score")
        axis.set_ylabel("Predicted score")
        axis.set_xlim(-3, 3)
        axis.set_ylim(-3, 3)
        axis.grid(alpha=0.2)
    save_figure(figure, output_dir, "predicted_vs_actual.png")


def plot_residuals_vs_score(results_dir, output_dir):
    """Show signed prediction errors over the continuous score range."""
    predictions = load_predictions(results_dir)
    figure, axis = plt.subplots(figsize=(7, 4))
    for model, records in predictions.items():
        axis.scatter(
            [record["target"] for record in records],
            [record["error"] for record in records],
            s=8,
            alpha=0.22,
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model],
        )
    axis.axhline(0, color="black", linestyle="--", linewidth=1)
    axis.set_xlabel("Actual score")
    axis.set_ylabel("Prediction error (predicted - actual)")
    axis.legend()
    axis.grid(alpha=0.2)
    save_figure(figure, output_dir, "residuals_vs_score.png")


def plot_model_disagreement(results_dir, output_dir):
    """Plot CNN predictions against BiLSTM predictions for shared examples."""
    predictions = load_predictions(results_dir)
    if not {"cnn", "bilstm"}.issubset(predictions):
        raise ValueError("Model disagreement requires CNN and BiLSTM prediction files.")
    cnn = {record["sentence"]: record["prediction"] for record in predictions["cnn"]}
    bilstm = {record["sentence"]: record["prediction"] for record in predictions["bilstm"]}
    shared = sorted(set(cnn) & set(bilstm))
    cnn_values = np.array([cnn[sentence] for sentence in shared])
    bilstm_values = np.array([bilstm[sentence] for sentence in shared])
    figure, axis = plt.subplots(figsize=(5, 5))
    axis.scatter(cnn_values, bilstm_values, s=8, alpha=0.25, color="#7A5195")
    axis.plot([-3, 3], [-3, 3], "k--", linewidth=1)
    axis.set_xlabel("CNN prediction")
    axis.set_ylabel("BiLSTM prediction")
    axis.set_xlim(-3, 3)
    axis.set_ylim(-3, 3)
    axis.grid(alpha=0.2)
    save_figure(figure, output_dir, "model_disagreement.png")


def plot_training_history(results_dir, output_dir):
    """Plot validation MAE, RMSE, and R2 over epochs."""
    histories = {model: load_json(path) for model, path in model_files(results_dir, "training_history").items()}
    metrics = ["mae", "rmse", "r2"]
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for model, history in histories.items():
        epochs = [entry["epoch"] for entry in history]
        for axis, metric in zip(axes, metrics):
            axis.plot(epochs, [entry["validation"][metric] for entry in history], marker="o", label=MODEL_LABELS[model], color=MODEL_COLORS[model])
    for axis, metric in zip(axes, metrics):
        axis.set_title(metric.upper() if metric != "r2" else r"$R^2$")
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.2)
        axis.legend()
    save_figure(figure, output_dir, "training_history.png")


def create_all_figures(results_dir="results", output_dir="figures"):
    """Create all five requested comparison figures."""
    plot_metric_comparison(results_dir, output_dir)
    plot_predicted_vs_actual(results_dir, output_dir)
    plot_residuals_vs_score(results_dir, output_dir)
    plot_model_disagreement(results_dir, output_dir)
    plot_training_history(results_dir, output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="figures")
    args = parser.parse_args()
    create_all_figures(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()