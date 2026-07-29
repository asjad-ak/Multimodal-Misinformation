# File: utils/audio_loader.py
"""
Audio Feature Extraction Utilities using Librosa (MFCC & Spectrogram).
"""

import os
import numpy as np
import torch
import librosa
from typing import Tuple, Optional

def extract_audio_mfcc(
    audio_path: str,
    sr: int = 22050,
    duration: float = 5.0,
    n_mfcc: int = 40,
    target_time_steps: int = 216
) -> torch.Tensor:
    """
    Extract MFCC features from audio file using Librosa.
    Returns MFCC feature tensor of shape (1, n_mfcc, target_time_steps).
    """
    if os.path.exists(audio_path):
        try:
            # Load fixed length audio
            y, _ = librosa.load(audio_path, sr=sr, duration=duration)
            
            # Pad if audio is shorter than requested duration
            target_length = int(sr * duration)
            if len(y) < target_length:
                y = np.pad(y, (0, target_length - len(y)))
            else:
                y = y[:target_length]

            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
            
            # Normalize MFCCs
            mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-8)

            # Standardize length to target_time_steps
            if mfcc.shape[1] < target_time_steps:
                mfcc = np.pad(mfcc, ((0, 0), (0, target_time_steps - mfcc.shape[1])))
            else:
                mfcc = mfcc[:, :target_time_steps]

            return torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0)  # (1, n_mfcc, T)
        except Exception as e:
            print(f"Warning: Failed to process audio '{audio_path}': {e}. Returning zero tensor.")

    # Fallback zero MFCC tensor
    return torch.zeros((1, n_mfcc, target_time_steps), dtype=torch.float32)
