# File: models/video_model.py
"""
Video Encoder module (VideoMAE / 3D-CNN architecture) for extracting spatiotemporal features from video clips.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class VideoEncoder(nn.Module):
    """
    Spatiotemporal Video Feature Extractor.
    Processes video frame sequences (Batch, Frames, Channels, Height, Width)
    using 3D convolutions and residual spatial pooling to output a 512-dim feature embedding.
    """
    def __init__(
        self,
        in_channels: int = 3,
        num_frames: int = 16,
        output_dim: int = 512,
        dropout: float = 0.2
    ):
        super(VideoEncoder, self).__init__()
        self.num_frames = num_frames
        self.output_dim = output_dim

        # 3D Convolutional layers for spatiotemporal aggregation
        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3))
        self.bn1 = nn.BatchNorm3d(64)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

        self.conv2 = nn.Conv3d(64, 128, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1))
        self.bn2 = nn.BatchNorm3d(128)
        self.pool2 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))

        self.conv3 = nn.Conv3d(128, 256, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1))
        self.bn3 = nn.BatchNorm3d(256)
        
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.projection = nn.Sequential(
            nn.Linear(256, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Video tensor of shape (Batch, Channels, Frames, Height, Width)
               or (Batch, Frames, Channels, Height, Width)
        Returns:
            video_embedding: Tensor of shape (Batch, output_dim)
        """
        # Rearrange dims if provided as (Batch, Frames, C, H, W)
        if x.dim() == 5 and x.size(2) != self.num_frames and x.size(1) == self.num_frames:
            x = x.permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)

        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = self.global_pool(x)

        x = x.view(x.size(0), -1)  # Flatten
        video_embedding = self.projection(x)
        return F.normalize(video_embedding, p=2, dim=-1)
