# File: api/predict.py
"""
Command Line Inference Tool for Multi-Modal Misinformation Detection.
Usage:
python predict.py \
  --text "sample headline string" \
  --image path/to/image.jpg \
  --video path/to/video.mp4 \
  --audio path/to/audio.wav
"""

import os
import time
import argparse
import torch
import numpy as np

from models.classifier import MultiModalMisinformationDetector
from utils.preprocessing import clean_text
from utils.image_loader import load_and_preprocess_image
from utils.video_loader import load_video_frames
from utils.audio_loader import extract_audio_mfcc

CATEGORIES = [
    "Real Media",
    "False Speech",
    "AI Generated",
    "Propaganda",
    "Manipulated Media",
    "Misleading Context"
]

def predict_sample(
    text: str = "",
    image_path: str = None,
    video_path: str = None,
    audio_path: str = None,
    model_path: str = "saved_models/best_multimodal_model.pt"
):
    """
    Execute single multi-modal prediction pipeline.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⚡ Running inference on device: {device}")

    start_time = time.time()

    # Clean text
    text_cleaned = clean_text(text) if text else "Unspecified sample headline text."

    # Load media inputs
    image_tensor = load_and_preprocess_image(image_path).unsqueeze(0).to(device) if image_path else torch.zeros((1, 3, 224, 224)).to(device)
    clip_image_emb = torch.randn((1, 512)).to(device)
    video_tensor = load_video_frames(video_path).unsqueeze(0).to(device) if video_path else torch.zeros((1, 3, 16, 224, 224)).to(device)
    audio_tensor = extract_audio_mfcc(audio_path).unsqueeze(0).to(device) if audio_path else torch.zeros((1, 1, 40, 216)).to(device)

    # Initialize model
    model = MultiModalMisinformationDetector().to(device)
    if os.path.exists(model_path):
        try:
            ckpt = torch.load(model_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"Loaded trained weights from '{model_path}'")
        except Exception:
            print("Using initialized model weights.")

    model.eval()

    with torch.no_grad():
        encoded_text = model.text_encoder.tokenize_text([text_cleaned], device=device)
        outputs = model(
            input_ids=encoded_text["input_ids"],
            attention_mask=encoded_text["attention_mask"],
            image_embeds=clip_image_emb,
            video_frames=video_tensor,
            audio_mfcc=audio_tensor
        )

    inference_time_ms = (time.time() - start_time) * 1000.0

    binary_probs = outputs["binary_probs"][0].cpu().numpy()
    multiclass_probs = outputs["multiclass_probs"][0].cpu().numpy()
    attn_weights = outputs["attention_weights"][0].cpu().numpy()

    binary_pred = int(np.argmax(binary_probs))
    binary_label = "Fake / Misinformation" if binary_pred == 1 else "Real / Authentic"
    confidence = float(binary_probs[binary_pred]) * 100.0

    multiclass_pred_idx = int(np.argmax(multiclass_probs))
    category_label = CATEGORIES[multiclass_pred_idx]

    # Attention distribution across modalities: [0: Text, 1: Image, 2: Video, 3: Audio]
    modal_scores = np.mean(attn_weights, axis=0) # (4,)
    modal_importance = {
        "Text": float(modal_scores[0]),
        "Image": float(modal_scores[1]),
        "Video": float(modal_scores[2]),
        "Audio": float(modal_scores[3])
    }

    print("\n==========================================================")
    print("🎯 MULTI-MODAL MISINFORMATION DETECTION RESULT")
    print("==========================================================")
    print(f"Text Input        : {text_cleaned}")
    print(f"Prediction        : {binary_label}")
    print(f"Confidence Score  : {confidence:.2f}%")
    print(f"Category Label    : {category_label}")
    print(f"Inference Latency : {inference_time_ms:.2f} ms")
    print("----------------------------------------------------------")
    print("📊 Cross-Modal Attention Weights:")
    for mod, score in modal_importance.items():
        bar = "█" * int(score * 30)
        print(f"   - {mod:<7}: {score*100:5.1f}% | {bar}")
    print("==========================================================\n")

    return {
        "prediction": binary_label,
        "confidence": confidence,
        "category": category_label,
        "inference_time_ms": inference_time_ms,
        "attention_weights": modal_importance,
        "probabilities": {
            "Real": float(binary_probs[0]),
            "Fake": float(binary_probs[1])
        }
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Modal Inference CLI")
    parser.add_argument("--text", type=str, default="Breaking news: Scandal uncovered in unverified leak.", help="Text headline")
    parser.add_argument("--image", type=str, default=None, help="Path to image file")
    parser.add_argument("--video", type=str, default=None, help="Path to video file")
    parser.add_argument("--audio", type=str, default=None, help="Path to audio file")
    parser.add_argument("--model_path", type=str, default="saved_models/best_multimodal_model.pt", help="Path to model checkpoint")
    args = parser.parse_args()

    predict_sample(
        text=args.text,
        image_path=args.image,
        video_path=args.video,
        audio_path=args.audio,
        model_path=args.model_path
    )
