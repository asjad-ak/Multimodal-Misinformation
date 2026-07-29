# File: tests/test_fusion.py
"""
Unit tests for Scaled Dot-Product Cross-Modal Attention Fusion Module.
"""

import unittest
import torch
from models.fusion import ScaledDotProductAttention, CrossModalAttentionFusion

class TestCrossModalFusion(unittest.TestCase):

    def test_scaled_dot_product_attention(self):
        attn = ScaledDotProductAttention(d_k=64)
        Q = torch.randn(2, 4, 64)
        K = torch.randn(2, 4, 64)
        V = torch.randn(2, 4, 64)

        output, weights = attn(Q, K, V)
        self.assertEqual(output.shape, (2, 4, 64))
        self.assertEqual(weights.shape, (2, 4, 4))
        
        # Verify rows sum to 1.0 (softmax constraint)
        row_sums = torch.sum(weights, dim=-1)
        torch.testing.assert_close(row_sums, torch.ones_like(row_sums))

    def test_cross_modal_attention_fusion(self):
        fusion = CrossModalAttentionFusion(
            text_dim=768,
            image_dim=512,
            video_dim=512,
            audio_dim=128,
            d_model=512
        )

        text_emb = torch.randn(3, 768)
        image_emb = torch.randn(3, 512)
        video_emb = torch.randn(3, 512)
        audio_emb = torch.randn(3, 128)

        fused, weights, projected = fusion(text_emb, image_emb, video_emb, audio_emb)

        self.assertEqual(fused.shape, (3, 512))
        self.assertEqual(weights.shape, (3, 4, 4))
        self.assertEqual(projected["text"].shape, (3, 512))
        self.assertEqual(projected["image"].shape, (3, 512))
        self.assertEqual(projected["video"].shape, (3, 512))
        self.assertEqual(projected["audio"].shape, (3, 512))

if __name__ == "__main__":
    unittest.main()
