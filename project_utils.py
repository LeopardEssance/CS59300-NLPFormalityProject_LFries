"""Shared data, preprocessing, and evaluation helpers for the project models."""

from collections import Counter
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.nn.utils.rnn import pad_sequence

DATASET_PATH = Path("data/pavlick_formality")
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"

def load_pavlick_dataset(dataset_path=DATASET_PATH):
    """Load the locally downloaded Pavlick dataset."""
    return load_from_disk(str(dataset_path))

def dataset_to_frame(dataset):
    """Convert a Hugging Face Dataset split into the columns used by training."""
    frame = dataset.to_pandas()[["sentence", "avg_score", "domain"]].copy()
    frame["sentence"] = frame["sentence"].astype(str).map(clean_text)
    frame["avg_score"] = frame["avg_score"].astype(float)
    return frame.dropna(subset=["sentence", "avg_score"]).reset_index(drop=True)

def split_train_validation(train_frame, validation_seed=27, validation_fraction=0.1):
    """Create a reproducible train/validation split independent of model seeds."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    validation_frame = train_frame.sample(
        frac=validation_fraction,
        random_state=validation_seed,
    )
    training_frame = train_frame.drop(validation_frame.index)
    return (
        training_frame.reset_index(drop=True),
        validation_frame.reset_index(drop=True),
    )

def clean_text(text):
    """Apply light normalization while preserving the words that signal formality."""
    return re.sub(r"\s+", " ", str(text)).strip()

def evaluate_predictions(targets, predictions):
    """Return metrics for continuous formality-score predictions."""
    targets = np.asarray(targets, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    return {
        "mae": float(mean_absolute_error(targets, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(targets, predictions))),
        "r2": float(r2_score(targets, predictions)),
    }

def build_vocabulary(sentences, min_frequency=2, max_size=30000):
    """Build a compact word vocabulary from the training sentences only."""
    counts = Counter(token for sentence in sentences for token in tokenize(sentence))
    vocabulary = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, count in counts.most_common():
        if count < min_frequency or len(vocabulary) >= max_size:
            break
        vocabulary[token] = len(vocabulary)
    return vocabulary

def tokenize(text):
    """Tokenize into lowercase words and punctuation for the neural baselines."""
    return re.findall(r"\w+|[^\w\s]", clean_text(text).lower())

def encode_sentence(sentence, vocabulary, max_length=192):
    """Convert one sentence to bounded vocabulary ids."""
    tokens = tokenize(sentence)[:max_length]
    unknown_id = vocabulary[UNK_TOKEN]
    return torch.tensor([vocabulary.get(token, unknown_id) for token in tokens], dtype=torch.long)

def collate_neural_batch(batch, vocabulary, max_length=192):
    """Pad word-id sequences and return tensors for the CNN and BiLSTM."""
    sequences = [encode_sentence(item[0], vocabulary, max_length) for item in batch]
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    padded = pad_sequence(sequences, batch_first=True, padding_value=vocabulary[PAD_TOKEN])
    scores = torch.tensor([item[1] for item in batch], dtype=torch.float32)
    return padded, lengths, scores

def save_metrics(metrics, output_path):
    """Write model metrics as readable JSON for the Update 1 results section."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

def save_json(data, output_path):
    """Write structured experiment data as readable JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")