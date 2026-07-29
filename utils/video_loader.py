# File: utils/video_loader.py
"""
Video Loading and Frame Sampling Utilities using OpenCV.
"""

import os
import cv2
import torch
import numpy as np
import torchvision.transforms as transforms
from typing import Optional

def load_video_frames(
    video_path: str,
    num_frames: int = 16,
    image_size: int = 224
) -> torch.Tensor:
    """
    Extract uniformly sampled frames from video file using OpenCV.
    Returns tensor of shape (3, num_frames, image_size, image_size).
    """
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if os.path.exists(video_path):
        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if total_frames > 0:
                indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
                extracted_frames = []
                
                frame_idx = 0
                ret = True
                while ret and len(extracted_frames) < num_frames:
                    ret, frame = cap.read()
                    if ret and frame_idx in indices:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        t_frame = transform(frame_rgb)
                        extracted_frames.append(t_frame)
                    frame_idx += 1
                cap.release()

                if len(extracted_frames) == num_frames:
                    # Stack along frame dimension -> (C, T, H, W)
                    video_tensor = torch.stack(extracted_frames, dim=1)
                    return video_tensor
        except Exception as e:
            print(f"Warning: Failed to load video '{video_path}': {e}. Returning zero tensor.")

    # Fallback dummy zero video tensor: (C, T, H, W) = (3, 16, 224, 224)
    return torch.zeros((3, num_frames, image_size, image_size))
