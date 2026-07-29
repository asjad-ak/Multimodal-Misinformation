# File: utils/feature_extraction.py
"""
Batch Feature Extraction Pipeline for Text, Image, Video, and Audio modalities.
"""

import torch
from typing import Dict, List, Any

class BatchFeatureExtractor:
    """
    Utility class to coordinate batch feature extraction across modalities.
    """
    def __init__(self, device: torch.device = torch.device("cpu")):
        self.device = device

    def extract_all(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Processes batch dictionary and transfers tensors to target device.
        """
        extracted = {
            "image": batch["image"].to(self.device),
            "clip_image_emb": batch["clip_image_emb"].to(self.device),
            "video": batch["video"].to(self.device),
            "audio": batch["audio"].to(self.device),
            "binary_label": batch["binary_label"].to(self.device),
            "multiclass_label": batch["multiclass_label"].to(self.device)
        }
        return extracted
