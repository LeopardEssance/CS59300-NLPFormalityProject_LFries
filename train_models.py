"""Train a formality model and save its validation history and optional test metrics."""

import argparse
from functools import partial
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from models.bert import FormalityBERT
from models.bilstm import FormalityBiLSTM
from models.cnn import FormalityCNN
from project_utils import (
    build_vocabulary,
    collate_neural_batch,
    dataset_to_frame,
    evaluate_predictions,
    load_pavlick_dataset,
    save_json,
    save_metrics,
    split_train_validation,
)

class SentenceDataset(Dataset):
    """Minimal dataset wrapper shared by the word-level neural baselines."""

    def __init__(self, frame):
        self.items = list(zip(frame["sentence"], frame["avg_score"]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]

def set_seed(seed=27):
    """Make baseline comparisons repeatable where the hardware permits it."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_word_model(model, train_loader, validation_loader, device, epochs):
    """Train a CNN or BiLSTM with mean absolute error on continuous scores."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_function = nn.L1Loss()
    history = []
    model.to(device)
    for epoch in range(epochs):
        model.train()
        for token_ids, lengths, scores in train_loader:
            optimizer.zero_grad()
            predictions = model(token_ids.to(device), lengths.to(device))
            loss = loss_function(predictions, scores.to(device))
            loss.backward()
            optimizer.step()
        validation_metrics = evaluate_word_model(model, validation_loader, device)
        history.append({
            "epoch": epoch + 1,
            "validation": validation_metrics,
        })
        print(f"epoch={epoch + 1}/{epochs} validation={validation_metrics}")
    return model, history

def predict_word_model(model, loader, device):
    """Collect continuous predictions and targets without updating model weights."""
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for token_ids, lengths, scores in loader:
            predictions.extend(model(token_ids.to(device), lengths.to(device)).cpu().numpy())
            targets.extend(scores.numpy())
    return np.asarray(targets, dtype=float), np.asarray(predictions, dtype=float)

def evaluate_word_model(model, loader, device):
    """Collect predictions from a word-level model without updating its weights."""
    targets, predictions = predict_word_model(model, loader, device)
    return evaluate_predictions(targets, predictions)

def main():
    """Parse options, train the requested model, and save its test metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cnn", "bilstm"), required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--validation-seed", type=int, default=27)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Save validation history without evaluating the held-out test set.",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.max_length < 1 or args.min_frequency < 1:
        parser.error("--max-length and --min-frequency must be positive")
    set_seed(args.seed)
    dataset = load_pavlick_dataset()
    train_frame = dataset_to_frame(dataset["train"])
    test_frame = None
    if not args.validation_only:
        test_frame = dataset_to_frame(dataset["test"])
    train_frame, validation_frame = split_train_validation(
        train_frame,
        validation_seed=args.validation_seed,
    )
    vocabulary = build_vocabulary(
        train_frame["sentence"],
        min_frequency=args.min_frequency,
    )
    collate = partial(
        collate_neural_batch,
        vocabulary=vocabulary,
        max_length=args.max_length,
    )
    train_loader = DataLoader(SentenceDataset(train_frame), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    validation_loader = DataLoader(SentenceDataset(validation_frame), batch_size=args.batch_size, collate_fn=collate)
    test_loader = None
    if test_frame is not None:
        test_loader = DataLoader(
            SentenceDataset(test_frame), batch_size=args.batch_size, collate_fn=collate
        )
    model_class = FormalityCNN if args.model == "cnn" else FormalityBiLSTM
    model = model_class(len(vocabulary), padding_index=vocabulary["<pad>"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, history = train_word_model(model, train_loader, validation_loader, device, args.epochs)
    output_path = Path(args.output_dir) / f"{args.model}_test_metrics.json"
    if test_loader is not None:
        targets, predictions = predict_word_model(model, test_loader, device)
        metrics = evaluate_predictions(targets, predictions)
        save_metrics(metrics, output_path)
    save_json(history, Path(args.output_dir) / f"{args.model}_training_history.json")
    config = {
        "model": args.model,
        "seed": args.seed,
        "validation_seed": args.validation_seed,
        "validation_fraction": 0.1,
        "loss": "mean_absolute_error",
        "optimizer": "Adam",
        "learning_rate": 1e-3,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "max_length": args.max_length,
        "min_frequency": args.min_frequency,
        "device": str(device),
        "train_examples": len(train_frame),
        "validation_examples": len(validation_frame),
    }
    if test_frame is not None:
        config["test_examples"] = len(test_frame)
    save_json(config, Path(args.output_dir) / f"{args.model}_experiment_config.json")

    if test_frame is not None:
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
                    test_frame["sentence"], test_frame["domain"], targets, predictions
                )
            ],
            Path(args.output_dir) / f"{args.model}_test_predictions.json",
        )
        print(f"saved={output_path} metrics={metrics}")
    else:
        print(f"saved validation history to {Path(args.output_dir)}")

if __name__ == "__main__":
    main()