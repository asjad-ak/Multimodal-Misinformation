# File: utils/preprocessing.py
"""
Text Preprocessing, Cleaning, and Tokenization Utilities.
"""

import re
import string
import torch
from typing import List, Dict, Union

def clean_text(text: str) -> str:
    """
    Clean and normalize input text string.
    Removes HTML tags, URLs, excessive whitespace, and non-printable characters.
    """
    if not isinstance(text, str):
        return ""
        
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)
    # Remove emojis and special symbols except standard punctuation
    text = re.sub(r'[^\w\s\.\,\!\?\-\"\']', ' ', text)
    # Collapse multi-spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_text_batch(
    text_list: List[str],
    tokenizer: Any = None,
    max_length: int = 128
) -> List[str]:
    """
    Clean a batch of text strings.
    """
    cleaned = [clean_text(t) for t in text_list]
    return cleaned
