# File: models/audio_model.py
"""
Audio Feature Extractor and Encoder module using Librosa MFCCs and 2D-CNN feature extraction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class AudioEncoder(nn.Module):
    """
    Audio MFCC / Mel-Spectrogram Encoder.
    Processes audio feature matrices (Batch, 1, n_mfcc, time_steps)
    and maps them to a compact 128-dimensional embedding space.
    """
    def __init__(
        self,
        n_mfcc: int = 40,
        output_dim: int = 128,
        dropout: float = 0.2
    ):
        super(AudioEncoder, self).__init__()
        self.n_mfcc = n_mfcc
        self.output_dim = output_dim

        self.conv_block = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),

            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),

            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.projection = nn.Sequential(
            nn.Linear(128, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Audio MFCC tensor of shape (Batch, 1, n_mfcc, time_steps)
               or (Batch, n_mfcc, time_steps)
        Returns:
            audio_embedding: Tensor of shape (Batch, output_dim)
        """
        if x.dim() == 3:
            x = x.unsqueeze(1)  # Add channel dim -> (B, 1, n_mfcc, T)

        x = self.conv_block(x)
        x = x.view(x.size(0), -1)  # Flatten
        audio_embedding = self.projection(x)
        return F.normalize(audio_embedding, p=2, dim=-1)
