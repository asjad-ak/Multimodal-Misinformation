# File: models/fusion.py
"""
Scaled Dot-Product Cross-Modal Attention Fusion Module.
Accepts text, image, video, and audio embeddings and produces a unified fused representation.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional

class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention mechanism.
    Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V
    """
    def __init__(self, d_k: int):
        super(ScaledDotProductAttention, self).__init__()
        self.scale = 1.0 / math.sqrt(d_k)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: Tensor of shape (Batch, Num_Queries, d_k)
            key: Tensor of shape (Batch, Num_Keys, d_k)
            value: Tensor of shape (Batch, Num_Values, d_v)
        Returns:
            output: Weighted sum tensor of shape (Batch, Num_Queries, d_v)
            attn_weights: Softmax attention score weights (Batch, Num_Queries, Num_Keys)
        """
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
            
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, value)
        return output, attn_weights


class CrossModalAttentionFusion(nn.Module):
    """
    Multi-Modal Scaled Dot-Product Attention Fusion Module.
    Projects heterogeneous modal vectors (Text, Image, Video, Audio) into a common
    d_model dimensional space, aligns modalities, and computes cross-modal attention weights.
    """
    def __init__(
        self,
        text_dim: int = 768,
        image_dim: int = 512,
        video_dim: int = 512,
        audio_dim: int = 128,
        d_model: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super(CrossModalAttentionFusion, self).__init__()
        self.d_model = d_model
        
        # Modal Alignment Linear Projections
        self.text_proj = nn.Linear(text_dim, d_model)
        self.image_proj = nn.Linear(image_dim, d_model)
        self.video_proj = nn.Linear(video_dim, d_model)
        self.audio_proj = nn.Linear(audio_dim, d_model)

        # Scaled Dot-Product Attention
        self.attention = ScaledDotProductAttention(d_k=d_model)
        
        # Cross-Modal Query, Key, Value Projections
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Final Multimodal Output Projection
        self.out_proj = nn.Linear(d_model * 4, d_model)

    def forward(
        self,
        text_emb: torch.Tensor,
        image_emb: torch.Tensor,
        video_emb: torch.Tensor,
        audio_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            text_emb: (Batch, text_dim)
            image_emb: (Batch, image_dim)
            video_emb: (Batch, video_dim)
            audio_emb: (Batch, audio_dim)
        Returns:
            fused_representation: Unified multimodal embedding (Batch, d_model)
            attention_weights: Scaled dot-product attention matrix across modalities (Batch, 4, 4)
            projected_modalities: Dict containing projected 512-dim modality representations
        """
        batch_size = text_emb.size(0)

        # 1. Project all modalities into d_model dimensional space
        p_text = F.relu(self.text_proj(text_emb))    # (B, d_model)
        p_img = F.relu(self.image_proj(image_emb))    # (B, d_model)
        p_vid = F.relu(self.video_proj(video_emb))    # (B, d_model)
        p_aud = F.relu(self.audio_proj(audio_emb))    # (B, d_model)

        # 2. Stack into sequence of 4 modal tokens -> (Batch, 4, d_model)
        # Order: [0: Text, 1: Image, 2: Video, 3: Audio]
        modal_seq = torch.stack([p_text, p_img, p_vid, p_aud], dim=1)

        # 3. Compute Query, Key, Value matrices
        Q = self.q_proj(modal_seq)
        K = self.k_proj(modal_seq)
        V = self.v_proj(modal_seq)

        # 4. Scaled Dot-Product Cross-Modal Attention
        attn_out, attn_weights = self.attention(Q, K, V)  # attn_out: (B, 4, d_model), weights: (B, 4, 4)

        # Residual connection & layer normalization
        attended_seq = self.layer_norm(modal_seq + self.dropout(attn_out))

        # 5. Flatten modal tokens and project into unified representation
        flattened = attended_seq.view(batch_size, -1)  # (B, 4 * d_model)
        fused_representation = F.relu(self.out_proj(flattened))

        projected_dict = {
            "text": p_text,
            "image": p_img,
            "video": p_vid,
            "audio": p_aud
        }

        return fused_representation, attn_weights, projected_dict
