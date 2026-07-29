# File: utils/image_loader.py
"""
Image Loading and Preprocessing Utilities for CLIP ViT-B/32.
"""

import os
import torch
from PIL import Image
import torchvision.transforms as transforms
from typing import Tuple, Optional

def get_image_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Standard image transformations aligned with OpenAI CLIP normalization parameters.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711]
        )
    ])

def load_and_preprocess_image(
    image_path: str,
    transform: Optional[transforms.Compose] = None,
    image_size: int = 224
) -> torch.Tensor:
    """
    Load image file from disk and return normalized image tensor.
    If file doesn't exist, returns a zero tensor as fallback.
    """
    if transform is None:
        transform = get_image_transforms(image_size)

    if os.path.exists(image_path):
        try:
            image = Image.open(image_path).convert("RGB")
            return transform(image)
        except Exception as e:
            print(f"Warning: Failed to load image '{image_path}': {e}. Returning zero tensor.")
    
    # Dummy fallback zero tensor
    return torch.zeros((3, image_size, image_size))
