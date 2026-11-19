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


def train(model, train_loader, validation_loader, device, epochs, learning_rate):
    """Fine-tune DistilBERT with the same MAE objective as word models."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_function = nn.L1Loss()
    history = []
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
        validation_metrics = evaluate_model(model, validation_loader, device)
        history.append({"epoch": epoch + 1, "validation": validation_metrics})
        print(f"epoch={epoch + 1}/{epochs} validation={validation_metrics}")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seed", type=int, default=27)
    args = parser.parse_args()

    set_seed(args.seed)
    dataset = load_pavlick_dataset()
    train_frame = dataset_to_frame(dataset["train"])
    test_frame = dataset_to_frame(dataset["test"])
    validation_frame = train_frame.sample(frac=0.1, random_state=args.seed)
    train_frame = train_frame.drop(validation_frame.index).reset_index(drop=True)
    validation_frame = validation_frame.reset_index(drop=True)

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
    history = train(
        model,
        train_loader,
        validation_loader,
        device,
        args.epochs,
        args.learning_rate,
    )
    targets, predictions = predict(model, test_loader, device)
    metrics = evaluate_predictions(targets, predictions)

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
            "device": str(device),
            "train_examples": len(train_frame),
            "validation_examples": len(validation_frame),
            "test_examples": len(test_frame),
        },
        output_dir / "bert_experiment_config.json",
    )
    print(f"test_metrics={metrics}")


if __name__ == "__main__":
    main()
