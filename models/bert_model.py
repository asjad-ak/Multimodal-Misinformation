# File: models/bert_model.py
"""
BERT Text Encoder and Classifier module for Stage 1 text-only detection.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from typing import Tuple, Dict, Any, Optional

class BERTTextClassifier(nn.Module):
    """
    Fine-tuned BERT architecture for misinformation detection.
    Supports extract feature embeddings (768-dim) or end-to-end logit prediction.
    """
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_classes: int = 2,
        dropout_rate: float = 0.2,
        freeze_bert: bool = False
    ):
        super(BERTTextClassifier, self).__init__()
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
                
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)

    def extract_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Extract 768-dimensional [CLS] text embeddings.
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # Use [CLS] pooled representation
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return cls_embedding

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass producing classification logits.
        """
        features = self.extract_features(input_ids, attention_mask)
        dropped = self.dropout(features)
        logits = self.classifier(dropped)
        return logits

    def tokenize_text(
        self,
        text_list: list,
        max_length: int = 128,
        device: torch.device = torch.device("cpu")
    ) -> Dict[str, torch.Tensor]:
        """
        Utility method to tokenize input text batch.
        """
        encoded = self.tokenizer(
            text_list,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        return {k: v.to(device) for k, v in encoded.items()}
