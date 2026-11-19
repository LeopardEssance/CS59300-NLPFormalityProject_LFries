"""A pretrained BERT regression model for the formality task."""

import torch
from torch import nn
from transformers import AutoModelForSequenceClassification

class FormalityBERT(nn.Module):
    """Use a pretrained encoder with one bounded continuous output."""

    def __init__(self, model_name="distilbert-base-uncased"):
        super().__init__()
        # Configure the pretrained sequence model for one formality score.
        self.encoder = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=1,
            problem_type="regression",
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        """Return predictions constrained to the dataset's -3 to 3 score range."""
        del token_type_ids
        logits = self.encoder(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)
        return 3 * torch.tanh(logits)