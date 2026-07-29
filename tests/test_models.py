# File: tests/test_models.py
"""
Unit tests for Deep Learning Model Architectures (BERT, CLIP, VideoMAE, Audio CNN, Classifier).
"""

import unittest
import torch

from models.bert_model import BERTTextClassifier
from models.clip_model import CLIPDualEncoderClassifier
from models.video_model import VideoEncoder
from models.audio_model import AudioEncoder
from models.classifier import MultiModalMisinformationDetector

class TestModelArchitectures(unittest.TestCase):

    def test_bert_text_encoder(self):
        model = BERTTextClassifier(model_name="bert-base-uncased")
        input_ids = torch.randint(0, 1000, (2, 32))
        attention_mask = torch.ones((2, 32))
        
        logits = model(input_ids, attention_mask)
        self.assertEqual(logits.shape, (2, 2))
        
        features = model.extract_features(input_ids, attention_mask)
        self.assertEqual(features.shape, (2, 768))

    def test_clip_dual_encoder(self):
        model = CLIPDualEncoderClassifier(embed_dim=512, num_classes=2)
        text_embeds = torch.randn(4, 512)
        image_embeds = torch.randn(4, 512)
        
        logits, concat_embeds = model(text_embeds, image_embeds)
        self.assertEqual(logits.shape, (4, 2))
        self.assertEqual(concat_embeds.shape, (4, 1024))

    def test_video_encoder(self):
        model = VideoEncoder(output_dim=512)
        video_tensor = torch.randn(2, 3, 16, 224, 224)
        embedding = model(video_tensor)
        self.assertEqual(embedding.shape, (2, 512))

    def test_audio_encoder(self):
        model = AudioEncoder(output_dim=128)
        audio_tensor = torch.randn(2, 1, 40, 216)
        embedding = model(audio_tensor)
        self.assertEqual(embedding.shape, (2, 128))

    def test_multimodal_classifier(self):
        model = MultiModalMisinformationDetector()
        input_ids = torch.randint(0, 1000, (2, 32))
        attention_mask = torch.ones((2, 32))
        image_embeds = torch.randn(2, 512)
        video_tensor = torch.randn(2, 3, 16, 224, 224)
        audio_tensor = torch.randn(2, 1, 40, 216)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_embeds=image_embeds,
            video_frames=video_tensor,
            audio_mfcc=audio_tensor
        )

        self.assertEqual(outputs["binary_logits"].shape, (2, 2))
        self.assertEqual(outputs["multiclass_logits"].shape, (2, 6))
        self.assertEqual(outputs["fused_embedding"].shape, (2, 512))
        self.assertEqual(outputs["attention_weights"].shape, (2, 4, 4))

if __name__ == "__main__":
    unittest.main()
