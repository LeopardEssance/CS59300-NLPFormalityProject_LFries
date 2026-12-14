"""Train and evaluate the pretrained DistilBERT formality regressor."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from models.bert import FormalityBERT
from project_utils import (
    dataset_to_frame,
    evaluate_predictions,
    load_pavlick_dataset,
    save_json,
    save_metrics,
    split_train_validation,
)
from train_models import set_seed


class SentenceDataset(Dataset):
    """Dataset wrapper for raw sentences and continuous formality scores."""

    def __init__(self, frame):
        self.items = list(zip(frame["sentence"], frame["avg_score"]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate_batch(batch, tokenizer, max_length):
    """Tokenize and pad one BERT batch without inspecting held-out text."""
    sentences, scores = zip(*batch)
    encoded = tokenizer(
        list(sentences),
        max_length=max_length,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    return encoded, torch.tensor(scores, dtype=torch.float32)


def predict(model, loader, device):
    """Collect predictions and targets without updating model weights."""
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for encoded, scores in loader:
            encoded = {key: value.to(device) for key, value in encoded.items()}
            predictions.extend(model(**encoded).cpu().numpy())
            targets.extend(scores.numpy())
    return np.asarray(targets, dtype=float), np.asarray(predictions, dtype=float)


def evaluate_model(model, loader, device):
    """Evaluate one split using the shared continuous regression metrics."""
    targets, predictions = predict(model, loader, device)
    return evaluate_predictions(targets, predictions)


def select_best_epoch(history, candidate_epochs):
    """Choose the candidate epoch with the lowest validation MAE."""
    candidate_epochs = set(candidate_epochs)
    candidates = [
        item for item in history
        if item["epoch"] in candidate_epochs
    ]
    if len(candidates) != len(candidate_epochs):
        raise ValueError("Validation history is missing one or more candidate epochs")
    return min(candidates, key=lambda item: item["validation"]["mae"])["epoch"]


def validation_metrics_at_epoch(history, epoch):
    """Get validation metrics for one recorded epoch."""
    for item in history:
        if item["epoch"] == epoch:
            return item["validation"]
    raise ValueError(f"Validation history is missing epoch {epoch}")


def train(
    model,
    train_loader,
    validation_loader,
    device,
    epochs,
    learning_rate,
    epoch_budgets=None,
):
    """Fine-tune DistilBERT with the same MAE objective as word models."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_function = nn.L1Loss()
    history = []
    best_checkpoint = None
    model.to(device)
    for epoch in range(epochs):
        model.train()
        for encoded, scores in train_loader:
            encoded = {key: value.to(device) for key, value in encoded.items()}
            optimizer.zero_grad()
            predictions = model(**encoded)
            loss = loss_function(predictions, scores.to(device))
            loss.backward()
            optimizer.step()
        if epoch_budgets and epoch + 1 not in epoch_budgets:
            print(f"epoch={epoch + 1}/{epochs} validation=not scheduled")
            continue
        validation_metrics = evaluate_model(model, validation_loader, device)
        history.append({"epoch": epoch + 1, "validation": validation_metrics})
        print(f"epoch={epoch + 1}/{epochs} validation={validation_metrics}")
        if epoch_budgets and epoch + 1 in epoch_budgets:
            completed_budgets = [
                budget for budget in epoch_budgets if budget <= epoch + 1
            ]
            if select_best_epoch(history, completed_budgets) == epoch + 1:
                best_checkpoint = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }

    selected_epoch = None
    if epoch_budgets:
        selected_epoch = select_best_epoch(history, epoch_budgets)
        if best_checkpoint is None:
            raise RuntimeError("No validation-selected checkpoint was saved")
        model.load_state_dict(best_checkpoint)
    return model, history, selected_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--validation-seed", type=int, default=27)
    parser.add_argument(
        "--epoch-budgets",
        nargs="+",
        type=int,
        help="Candidate epochs; select the checkpoint with the lowest validation MAE",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 1:
        parser.error("--epochs, --batch-size, and --max-length must be positive")
    if args.epoch_budgets:
        if (
            any(budget < 1 or budget > args.epochs for budget in args.epoch_budgets)
            or len(set(args.epoch_budgets)) != len(args.epoch_budgets)
        ):
            parser.error("--epoch-budgets must be unique values between 1 and --epochs")
        args.epoch_budgets.sort()

    set_seed(args.seed)
    dataset = load_pavlick_dataset()
    train_frame = dataset_to_frame(dataset["train"])
    test_frame = dataset_to_frame(dataset["test"])
    train_frame, validation_frame = split_train_validation(
        train_frame,
        validation_seed=args.validation_seed,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collate = partial(collate_batch, tokenizer=tokenizer, max_length=args.max_length)
    train_loader = DataLoader(
        SentenceDataset(train_frame),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    validation_loader = DataLoader(
        SentenceDataset(validation_frame),
        batch_size=args.batch_size,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        SentenceDataset(test_frame),
        batch_size=args.batch_size,
        collate_fn=collate,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FormalityBERT(args.model_name)
    model, history, selected_epoch = train(
        model,
        train_loader,
        validation_loader,
        device,
        args.epochs,
        args.learning_rate,
        epoch_budgets=args.epoch_budgets,
    )
    targets, predictions = predict(model, test_loader, device)
    metrics = evaluate_predictions(targets, predictions)
    selected_validation_metrics = (
        validation_metrics_at_epoch(history, selected_epoch)
        if selected_epoch is not None
        else None
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_metrics(metrics, output_dir / "bert_test_metrics.json")
    save_json(history, output_dir / "bert_training_history.json")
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
        output_dir / "bert_test_predictions.json",
    )
    save_json(
        {
            "model": args.model_name,
            "tokenizer": args.model_name,
            "loss": "mean_absolute_error",
            "optimizer": "AdamW",
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "max_length": args.max_length,
            "seed": args.seed,
            "validation_seed": args.validation_seed,
            "validation_fraction": 0.1,
            "epoch_budgets": args.epoch_budgets,
            "selected_epoch": selected_epoch,
            "selected_validation_metrics": selected_validation_metrics,
            "device": str(device),
            "train_examples": len(train_frame),
            "validation_examples": len(validation_frame),
            "test_examples": len(test_frame),
        },
        output_dir / "bert_experiment_config.json",
    )
    if args.epoch_budgets:
        save_json(
            {
                "candidate_epochs": args.epoch_budgets,
                "validation_metrics": [
                    item for item in history
                    if item["epoch"] in args.epoch_budgets
                ],
                "selected_epoch": selected_epoch,
                "selected_validation_metrics": selected_validation_metrics,
                "test_metrics": metrics,
            },
            output_dir / "bert_epoch_budget_results.json",
        )
    print(f"test_metrics={metrics}")


if __name__ == "__main__":
    main()
