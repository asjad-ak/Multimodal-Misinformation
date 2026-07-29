# File: models/clip_model.py
"""
OpenAI CLIP dual-encoder and MLP classifier for Stage 2 text + image misinformation detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict

class CLIPDualEncoderClassifier(nn.Module):
    """
    Stage 2 Text + Image Misinformation Classifier using OpenAI CLIP embeddings.
    Generates 512-dim text and 512-dim image embeddings, concatenates into 1024-dim vector,
    and classifies via Deep MLP network.
    """
    def __init__(
        self,
        embed_dim: int = 512,
        num_classes: int = 2,
        mlp_hidden_dims: Tuple[int, ...] = (512, 256, 128),
        dropout: float = 0.3
    ):
        super(CLIPDualEncoderClassifier, self).__init__()
        self.embed_dim = embed_dim
        concat_dim = embed_dim * 2  # 512 + 512 = 1024

        # MLP Classifier layers
        layers = []
        in_dim = concat_dim
        for hidden_dim in mlp_hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
            
        layers.append(nn.Linear(in_dim, num_classes))
        self.mlp_head = nn.Sequential(*layers)

    def encode_text(self, text_features: torch.Tensor) -> torch.Tensor:
        """
        Normalize 512-dim text embedding vector.
        """
        return F.normalize(text_features, p=2, dim=-1)

    def encode_image(self, image_features: torch.Tensor) -> torch.Tensor:
        """
        Normalize 512-dim image embedding vector.
        """
        return F.normalize(image_features, p=2, dim=-1)

    def forward(
        self,
        text_embeds: torch.Tensor,
        image_embeds: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass accepting pre-extracted or encoded CLIP embeddings.
        Returns:
            logits: Classification logits (batch_size, num_classes)
            fused_representation: Concatenated normalized embeddings (batch_size, 1024)
        """
        norm_text = self.encode_text(text_embeds)
        norm_image = self.encode_image(image_embeds)
        
        # Concatenate 512 + 512 -> 1024
        concat_embeds = torch.cat([norm_text, norm_image], dim=-1)
        
        logits = self.mlp_head(concat_embeds)
        return logits, concat_embeds
