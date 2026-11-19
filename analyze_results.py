"""Summarize formality-model errors by target range and sentence length."""

import argparse
import json
import re
from pathlib import Path

import numpy as np


RANGE_BINS = {
    "informal": lambda score: score <= -1,
    "neutral": lambda score: -1 < score <= 1,
    "formal": lambda score: score > 1,
}


def load_predictions(results_dir):
    """Load every saved test-prediction file in the results directory."""
    return {
        path.name.removesuffix("_test_predictions.json"): json.loads(
            path.read_text(encoding="utf-8")
        )
        for path in sorted(Path(results_dir).glob("*_test_predictions.json"))
    }


def metric_summary(records):
    """Compute error statistics for one subset of prediction records."""
    if not records:
        return {"count": 0}
    errors = np.asarray([record["error"] for record in records], dtype=float)
    return {
        "count": len(records),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mean_error": float(np.mean(errors)),
    }


def summarize_model(records):
    """Group one model's errors by score range and token-count bucket."""
    ranges = {
        name: metric_summary(
            [record for record in records if predicate(record["target"])]
        )
        for name, predicate in RANGE_BINS.items()
    }
    lengths = {"short_0_10": [], "medium_11_25": [], "long_26_plus": []}
    for record in records:
        token_count = len(re.findall(r"\w+|[^\w\s]", record["sentence"]))
        if token_count <= 10:
            bucket = "short_0_10"
        elif token_count <= 25:
            bucket = "medium_11_25"
        else:
            bucket = "long_26_plus"
        lengths[bucket].append(record)
    return {
        "overall": metric_summary(records),
        "by_target_range": ranges,
        "by_length": {
            bucket: metric_summary(bucket_records)
            for bucket, bucket_records in lengths.items()
        },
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

    predictions = load_predictions(args.results_dir)
    analysis = {model: summarize_model(records) for model, records in predictions.items()}
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(f"saved={output_path}")
    for model, summary in analysis.items():
        print(f"{model}: {summary['overall']}")


if __name__ == "__main__":
    main()
