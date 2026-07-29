# File: tests/test_loader.py
"""
Unit tests for Data Loaders and Preprocessing utilities.
"""

import os
import unittest
import torch
import pandas as pd

from utils.preprocessing import clean_text
from utils.image_loader import load_and_preprocess_image
from utils.video_loader import load_video_frames
from utils.audio_loader import extract_audio_mfcc

class TestDataLoaders(unittest.TestCase):

    def test_clean_text(self):
        raw = "<h1>Breaking News!</h1> Check out https://fake-site.com/news !!!"
        cleaned = clean_text(raw)
        self.assertNotIn("<h1>", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertIn("Breaking News", cleaned)

    def test_image_loader_fallback(self):
        tensor = load_and_preprocess_image("non_existent_image.jpg")
        self.assertEqual(tensor.shape, (3, 224, 224))

    def test_video_loader_fallback(self):
        tensor = load_video_frames("non_existent_video.mp4")
        self.assertEqual(tensor.shape, (3, 16, 224, 224))

    def test_audio_loader_fallback(self):
        tensor = extract_audio_mfcc("non_existent_audio.wav")
        self.assertEqual(tensor.shape, (1, 40, 216))

if __name__ == "__main__":
    unittest.main()
