# File: models/classifier.py
"""
Full Stage 3 Multi-Modal Misinformation Classifier.
Combines Text, Image, Video, Audio Encoders, Cross-Modal Attention Fusion,
and Dual Classification Heads (Binary & Multi-class).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, Any

from models.bert_model import BERTTextClassifier
from models.clip_model import CLIPDualEncoderClassifier
from models.video_model import VideoEncoder
from models.audio_model import AudioEncoder
from models.fusion import CrossModalAttentionFusion

class MultiModalMisinformationDetector(nn.Module):
    """
    End-to-End Multi-Modal Misinformation Detection System.
    Combines BERT text encoder, CLIP image encoder, 3D-CNN video encoder,
    and Librosa MFCC audio encoder with Scaled Dot-Product Attention Fusion.
    """
    def __init__(
        self,
        text_dim: int = 768,
        image_dim: int = 512,
        video_dim: int = 512,
        audio_dim: int = 128,
        fusion_dim: int = 512,
        num_binary_classes: int = 2,
        num_multiclass_classes: int = 6,
        dropout: float = 0.3
    ):
        super(MultiModalMisinformationDetector, self).__init__()
        
        # Encoders
        self.text_encoder = BERTTextClassifier(dropout_rate=dropout)
        self.video_encoder = VideoEncoder(output_dim=video_dim, dropout=dropout)
        self.audio_encoder = AudioEncoder(output_dim=audio_dim, dropout=dropout)

        # Cross-Modal Attention Fusion Module
        self.fusion_module = CrossModalAttentionFusion(
            text_dim=text_dim,
            image_dim=image_dim,
            video_dim=video_dim,
            audio_dim=audio_dim,
            d_model=fusion_dim,
            dropout=dropout
        )

        # Binary Classification Head (Real vs. Fake)
        self.binary_head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_binary_classes)
        )

        # Multi-class Classification Head
        # Classes: False Speech, AI Generated, Propaganda, Manipulated Media, Misleading Context, Real Media
        self.multiclass_head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_multiclass_classes)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        image_embeds: torch.Tensor,
        video_frames: torch.Tensor,
        audio_mfcc: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through encoders, fusion module, and classification heads.
        Returns:
            Dict containing:
            - binary_logits: (Batch, 2)
            - binary_probs: (Batch, 2)
            - multiclass_logits: (Batch, 6)
            - multiclass_probs: (Batch, 6)
            - fused_embedding: (Batch, 512)
            - attention_weights: (Batch, 4, 4)
        """
        # 1. Feature Extraction
        text_emb = self.text_encoder.extract_features(input_ids, attention_mask)  # (B, 768)
        video_emb = self.video_encoder(video_frames)                              # (B, 512)
        audio_emb = self.audio_encoder(audio_mfcc)                                # (B, 128)

        # image_embeds is passed from CLIP image encoder (B, 512)
        if image_embeds.dim() > 2:
            image_emb = image_embeds.view(image_embeds.size(0), -1)
        else:
            image_emb = image_embeds

        # 2. Scaled Dot-Product Cross-Modal Attention Fusion
        fused_representation, attention_weights, projected_mods = self.fusion_module(
            text_emb=text_emb,
            image_emb=image_emb,
            video_emb=video_emb,
            audio_emb=audio_emb
        )

        # 3. Dual Classification
        binary_logits = self.binary_head(fused_representation)
        binary_probs = F.softmax(binary_logits, dim=-1)

        multiclass_logits = self.multiclass_head(fused_representation)
        multiclass_probs = F.softmax(multiclass_logits, dim=-1)

        return {
            "binary_logits": binary_logits,
            "binary_probs": binary_probs,
            "multiclass_logits": multiclass_logits,
            "multiclass_probs": multiclass_probs,
            "fused_embedding": fused_representation,
            "attention_weights": attention_weights,
            "text_emb": text_emb,
            "image_emb": image_emb,
            "video_emb": video_emb,
            "audio_emb": audio_emb
        }
