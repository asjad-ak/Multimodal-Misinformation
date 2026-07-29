# File: utils/dataset_loader.py
"""
Unified PyTorch Dataset and DataLoader for Multimodal Misinformation Detection.
Handles CSV indexing, text cleaning, image loading, video frame extraction, and audio MFCC processing.
"""

import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Any, Optional

from utils.preprocessing import clean_text
from utils.image_loader import load_and_preprocess_image
from utils.video_loader import load_video_frames
from utils.audio_loader import extract_audio_mfcc

# Multi-class category mapping
CATEGORY_MAP = {
    "Real Media": 0,
    "False Speech": 1,
    "AI Generated": 2,
    "Propaganda": 3,
    "Manipulated Media": 4,
    "Misleading Context": 5
}

class MultiModalDataset(Dataset):
    """
    Dataset loader for multi-modal misinformation samples containing:
    Text, Image, Video, and Audio modalities along with Binary and Multi-class ground truth annotations.
    """
    def __init__(
        self,
        csv_file: str,
        data_dir: str = "dataset",
        image_size: int = 224,
        num_video_frames: int = 16,
        audio_sr: int = 22050,
        audio_duration: float = 5.0,
        n_mfcc: int = 40
    ):
        self.data_dir = data_dir
        self.df = pd.read_csv(csv_file)
        self.image_size = image_size
        self.num_video_frames = num_video_frames
        self.audio_sr = audio_sr
        self.audio_duration = audio_duration
        self.n_mfcc = n_mfcc

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]

        sample_id = str(row.get("id", f"sample_{idx}"))
        text_raw = str(row.get("text", ""))
        text_cleaned = clean_text(text_raw)

        # File paths
        img_rel = str(row.get("image_path", ""))
        vid_rel = str(row.get("video_path", ""))
        aud_rel = str(row.get("audio_path", ""))

        img_abs = os.path.join(self.data_dir, img_rel) if not os.path.isabs(img_rel) else img_rel
        vid_abs = os.path.join(self.data_dir, vid_rel) if not os.path.isabs(vid_rel) else vid_rel
        aud_abs = os.path.join(self.data_dir, aud_rel) if not os.path.isabs(aud_rel) else aud_rel

        # Modality inputs
        image_tensor = load_and_preprocess_image(img_abs, image_size=self.image_size)
        video_tensor = load_video_frames(vid_abs, num_frames=self.num_video_frames, image_size=self.image_size)
        audio_tensor = extract_audio_mfcc(aud_abs, sr=self.audio_sr, duration=self.audio_duration, n_mfcc=self.n_mfcc)

        # Labels
        binary_label = int(row.get("label", 0))
        category_str = str(row.get("category", "Real Media"))
        multiclass_label = CATEGORY_MAP.get(category_str, 0)

        # Generate synthetic CLIP image embedding fallback (512-dim)
        clip_image_emb = torch.randn(512)

        return {
            "id": sample_id,
            "text": text_cleaned,
            "image": image_tensor,
            "clip_image_emb": clip_image_emb,
            "video": video_tensor,
            "audio": audio_tensor,
            "binary_label": torch.tensor(binary_label, dtype=torch.long),
            "multiclass_label": torch.tensor(multiclass_label, dtype=torch.long)
        }

def create_dataloader(
    csv_file: str,
    data_dir: str = "dataset",
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 0
) -> DataLoader:
    """
    Factory function to instantiate PyTorch DataLoader.
    """
    dataset = MultiModalDataset(csv_file=csv_file, data_dir=data_dir)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
