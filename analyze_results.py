"""Summarize formality-model errors by target range and sentence length."""

import argparse
import json
from pathlib import Path

import numpy as np

from project_utils import (
    dataset_to_frame,
    load_pavlick_dataset,
    split_train_validation,
    tokenize,
)


LENGTH_QUANTILES = (0.2, 0.4, 0.6, 0.8, 0.9)


RANGE_BINS = {
    "informal": lambda score: score <= -1,
    "neutral": lambda score: -1 < score <= 1,
    "formal": lambda score: score > 1,
}


def load_predictions(results_dir):
    """Load saved test predictions recursively, keyed by their run path."""
    results_dir = Path(results_dir)
    predictions = {}
    for path in sorted(results_dir.rglob("*_test_predictions.json")):
        model = path.name.removesuffix("_test_predictions.json")
        run_path = path.parent.relative_to(results_dir)
        key = model if str(run_path) == "." else f"{run_path.as_posix()}/{model}"
        predictions[key] = json.loads(path.read_text(encoding="utf-8"))
    return predictions


def metric_summary(records):
    """Compute error statistics for one subset of prediction records."""
    if not records:
        return {"count": 0}
    errors = np.asarray([record["error"] for record in records], dtype=float)
    targets = np.asarray([record["target"] for record in records], dtype=float)
    residual_sum_squares = float(np.sum(errors**2))
    target_sum_squares = float(np.sum((targets - np.mean(targets)) ** 2))
    return {
        "count": len(records),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mean_error": float(np.mean(errors)),
        "median_error": float(np.median(errors)),
        "error_std": float(np.std(errors)),
        "r2": (
            float(1 - residual_sum_squares / target_sum_squares)
            if target_sum_squares > 0
            else None
        ),
    }


def calibration_summary(records, bin_count=6):
    """Measure prediction-bin calibration and linear calibration slope."""
    if not records:
        return {"count": 0, "weighted_mean_absolute_gap": None, "slope": None, "intercept": None, "bins": []}

    targets = np.asarray([record["target"] for record in records], dtype=float)
    predictions = np.asarray([record["prediction"] for record in records], dtype=float)
    edges = np.linspace(-3.0, 3.0, bin_count + 1)
    bin_ids = np.clip(np.digitize(predictions, edges[1:-1]), 0, bin_count - 1)
    bins = []
    weighted_gap = 0.0
    for index in range(bin_count):
        selected = bin_ids == index
        if not np.any(selected):
            continue
        mean_prediction = float(np.mean(predictions[selected]))
        mean_target = float(np.mean(targets[selected]))
        count = int(np.sum(selected))
        gap = abs(mean_target - mean_prediction)
        weighted_gap += count / len(records) * gap
        bins.append(
            {
                "lower_bound": float(edges[index]),
                "upper_bound": float(edges[index + 1]),
                "count": count,
                "mean_prediction": mean_prediction,
                "mean_target": mean_target,
                "absolute_gap": float(gap),
            }
        )

    if len(records) > 1 and np.var(predictions) > 0:
        slope, intercept = np.polyfit(predictions, targets, 1)
        slope, intercept = float(slope), float(intercept)
    else:
        slope, intercept = None, None
    return {
        "count": len(records),
        "weighted_mean_absolute_gap": float(weighted_gap),
        "slope": slope,
        "intercept": intercept,
        "bins": bins,
    }


def discover_runs(results_dir):
    """Load each prediction file together with its sibling experiment config."""
    results_dir = Path(results_dir)
    runs = []
    for run_id, records in load_predictions(results_dir).items():
        model = run_id.rsplit("/", 1)[-1]
        run_dir = results_dir / run_id.rsplit("/", 1)[0] if "/" in run_id else results_dir
        config_path = run_dir / f"{model}_experiment_config.json"
        config = (
            json.loads(config_path.read_text(encoding="utf-8"))
            if config_path.exists()
            else None
        )
        runs.append(
            {
                "run_id": run_id,
                "model": model,
                "config": config,
                "records": records,
            }
        )
    return runs


def training_length_boundaries():
    """Derive sentence-length bins from the model-fitting training split."""
    dataset = load_pavlick_dataset()
    train_frame = dataset_to_frame(dataset["train"])
    fitting_frame, _ = split_train_validation(
        train_frame,
        validation_seed=27,
        validation_fraction=0.1,
    )
    lengths = np.asarray(
        [len(tokenize(sentence)) for sentence in fitting_frame["sentence"]],
        dtype=int,
    )
    return np.quantile(lengths, LENGTH_QUANTILES).astype(int).tolist()


def length_bucket_labels(boundaries):
    """Create readable labels for bins defined by their inclusive upper bounds."""
    labels = []
    lower_bound = 1
    for upper_bound in boundaries:
        labels.append(f"{lower_bound}-{upper_bound}")
        lower_bound = upper_bound + 1
    labels.append(f"{lower_bound}+")
    return labels


def aggregate_runs(runs, length_boundaries):
    """Aggregate comparable seeded runs by model and experiment settings."""
    groups = {}
    for run in runs:
        config = run["config"] or {}
        if config.get("seed") is None:
            continue
        settings = (
            run["model"],
            config.get("epochs"),
            config.get("max_length"),
            config.get("min_frequency"),
        )
        seed = config["seed"]
        group_by_seed = groups.setdefault(settings, {})
        group_by_seed.setdefault(seed, run)

    aggregates = {}
    for settings, group_by_seed in sorted(groups.items(), key=lambda item: str(item[0])):
        group = list(group_by_seed.values())
        model, epochs, max_length, min_frequency = settings
        label = f"{model}|epochs={epochs}|max_length={max_length}|min_frequency={min_frequency}"
        metric_names = ("mae", "rmse", "r2")
        metrics = {}
        for metric in metric_names:
            values = np.asarray(
                [
                    summarize_model(run["records"], length_boundaries)["overall"][metric]
                    for run in group
                ],
                dtype=float,
            )
            metrics[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            }
        aggregates[label] = {
            "model": model,
            "epochs": epochs,
            "max_length": max_length,
            "min_frequency": min_frequency,
            "run_count": len(group),
            "seeds": sorted(run["config"]["seed"] for run in group),
            "metrics": metrics,
        }
    return aggregates


def summarize_model(records, length_boundaries):
    """Group one model's errors by score range and project-token bucket."""
    ranges = {
        name: metric_summary(
            [record for record in records if predicate(record["target"])]
        )
        for name, predicate in RANGE_BINS.items()
    }
    length_labels = length_bucket_labels(length_boundaries)
    lengths = {label: [] for label in length_labels}
    for record in records:
        token_count = len(tokenize(record["sentence"]))
        bucket_index = int(np.searchsorted(length_boundaries, token_count, side="left"))
        lengths[length_labels[bucket_index]].append(record)
    return {
        "overall": metric_summary(records),
        "by_target_range": ranges,
        "by_length": {
            bucket: metric_summary(bucket_records)
            for bucket, bucket_records in lengths.items()
        },
        "calibration": calibration_summary(records),
        "prediction_range": {
            "minimum": float(min(record["prediction"] for record in records)),
            "maximum": float(max(record["prediction"] for record in records)),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output", default="results/error_analysis.json")
    args = parser.parse_args()

    runs = discover_runs(args.results_dir)
    length_boundaries = training_length_boundaries()
    analysis = {
        "length_bins": {
            "method": "20th, 40th, 60th, 80th, and 90th percentiles of the fitting training split",
            "inclusive_upper_bounds": length_boundaries,
            "labels": length_bucket_labels(length_boundaries),
        },
        "runs": {
            run["run_id"]: {
                "model": run["model"],
                "config": run["config"],
                **summarize_model(run["records"], length_boundaries),
            }
            for run in runs
        },
        "aggregates": aggregate_runs(runs, length_boundaries),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(f"saved={output_path}")
    for run_id, summary in analysis["runs"].items():
        print(f"{run_id}: {summary['overall']}")


if __name__ == "__main__":
    main()
