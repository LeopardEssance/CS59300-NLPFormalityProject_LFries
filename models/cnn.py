"""A convolutional neural network baseline for formality score regression."""

import torch
from torch import nn

class FormalityCNN(nn.Module):
    """Apply several phrase-width convolutions and predict a score in [-3, 3]."""

    def __init__(self, vocabulary_size, embedding_dim=128, channels=128, padding_index=0):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim, padding_idx=padding_index)
        self.convolutions = nn.ModuleList(
            [nn.Conv1d(embedding_dim, channels, kernel_size=width, padding=width // 2) for width in (2, 3, 4)]
        )
        self.dropout = nn.Dropout(0.3)
        self.regressor = nn.Linear(channels * 3, 1)

    def forward(self, token_ids, lengths=None):
        """Return one continuous formality prediction per input sentence."""
        embedded = self.embedding(token_ids).transpose(1, 2)
        pooled = [torch.relu(convolution(embedded)).amax(dim=2) for convolution in self.convolutions]
        features = self.dropout(torch.cat(pooled, dim=1))
        return 3 * torch.tanh(self.regressor(features).squeeze(1))