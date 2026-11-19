"""Train and evaluate a leakage-safe TF-IDF linear formality baseline."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import FeatureUnion

from project_utils import (
    dataset_to_frame,
    evaluate_predictions,
    load_pavlick_dataset,
    save_json,
    save_metrics,
)


DEFAULT_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
SCORE_MINIMUM = -3.0
SCORE_MAXIMUM = 3.0


def create_vectorizer():
    """Create the word and character feature extractor."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "character",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=100000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def select_alpha(train_frame, validation_frame, alphas):
    """Select Ridge regularization using validation MAE only."""
    vectorizer = create_vectorizer()
    train_features = vectorizer.fit_transform(train_frame["sentence"])
    validation_features = vectorizer.transform(validation_frame["sentence"])
    train_targets = train_frame["avg_score"].to_numpy(dtype=float)
    validation_targets = validation_frame["avg_score"].to_numpy(dtype=float)
    validation_results = []
    for alpha in alphas:
        model = Ridge(alpha=alpha)
        model.fit(train_features, train_targets)
        predictions = np.clip(
            model.predict(validation_features),
            SCORE_MINIMUM,
            SCORE_MAXIMUM,
        )
        validation_results.append(
            {
                "alpha": alpha,
                **evaluate_predictions(validation_targets, predictions),
            }
        )
    selected = min(validation_results, key=lambda result: (result["mae"], result["alpha"]))
    return selected["alpha"], validation_results


def fit_final_model(train_frame, validation_frame, alpha):
    """Fit the selected model on all non-test examples."""
    fit_frame = pd.concat([train_frame, validation_frame], ignore_index=True)
    vectorizer = create_vectorizer()
    features = vectorizer.fit_transform(fit_frame["sentence"])
    model = Ridge(alpha=alpha)
    model.fit(features, fit_frame["avg_score"].to_numpy(dtype=float))
    return model, vectorizer, fit_frame


def predict_test(model, vectorizer, test_frame):
    """Transform test text using a vectorizer fit on non-test text."""
    test_features = vectorizer.transform(test_frame["sentence"])
    predictions = np.clip(
        model.predict(test_features),
        SCORE_MINIMUM,
        SCORE_MAXIMUM,
    )
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seed", type=int, default=27)
    args = parser.parse_args()

    dataset = load_pavlick_dataset()
    train_frame = dataset_to_frame(dataset["train"])
    test_frame = dataset_to_frame(dataset["test"])
    validation_frame = train_frame.sample(frac=0.1, random_state=args.seed)
    train_frame = train_frame.drop(validation_frame.index).reset_index(drop=True)
    validation_frame = validation_frame.reset_index(drop=True)

    alpha, validation_results = select_alpha(
        train_frame,
        validation_frame,
        DEFAULT_ALPHAS,
    )
    model, vectorizer, fit_frame = fit_final_model(
        train_frame,
        validation_frame,
        alpha,
    )
    predictions = predict_test(model, vectorizer, test_frame)
    targets = test_frame["avg_score"].to_numpy(dtype=float)
    metrics = evaluate_predictions(targets, predictions)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_metrics(metrics, output_dir / "linear_test_metrics.json")
    save_json(
        [
            {
                "sentence": sentence,
                "domain": domain,
                "target": float(target),
                "prediction": float(prediction),
                "error": float(prediction - target),
            }
            for sentence, domain, target, prediction in zip(
                test_frame["sentence"],
                test_frame["domain"],
                targets,
                predictions,
            )
        ],
        output_dir / "linear_test_predictions.json",
    )
    save_json(
        {
            "model": "Ridge regression",
            "features": "word TF-IDF (1-2 grams) plus character TF-IDF (3-5 grams)",
            "seed": args.seed,
            "train_examples": len(train_frame),
            "validation_examples": len(validation_frame),
            "test_examples": len(test_frame),
            "candidate_alphas": list(DEFAULT_ALPHAS),
            "selected_alpha": alpha,
            "validation_selection_metric": "mae",
            "validation_results": validation_results,
            "feature_count": int(vectorizer.transform(fit_frame["sentence"]).shape[1]),
            "refit_before_test": True,
        },
        output_dir / "linear_experiment_config.json",
    )
    print(f"selected_alpha={alpha}")
    print(f"test_metrics={metrics}")


if __name__ == "__main__":
    main()
