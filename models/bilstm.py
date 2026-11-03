"""A bidirectional LSTM baseline for formality score regression."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

class FormalityBiLSTM(nn.Module):
    """Encode a sentence in both directions before predicting its formality score."""

    def __init__(self, vocabulary_size, embedding_dim=128, hidden_dim=128, padding_index=0):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim, padding_idx=padding_index)
        self.encoder = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.regressor = nn.Linear(hidden_dim * 2, 1)

    def forward(self, token_ids, lengths):
        """Use the final forward and backward states as the sentence representation."""
        embedded = self.embedding(token_ids)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.encoder(packed)
        features = self.dropout(torch.cat((hidden[-2], hidden[-1]), dim=1))
        return 3 * torch.tanh(self.regressor(features).squeeze(1))