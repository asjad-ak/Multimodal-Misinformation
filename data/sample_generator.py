# File: data/sample_generator.py
"""
Sample Dataset Generator for Multi-Modal Misinformation Detection.
Generates synthetic CSV annotations and dummy media files for testing.
"""

import os
import argparse
import pandas as pd
import numpy as np

CATEGORIES = [
    "Real Media",
    "False Speech",
    "AI Generated",
    "Propaganda",
    "Manipulated Media",
    "Misleading Context"
]

SAMPLE_TEXTS = [
    "Official report confirms groundbreaking renewable energy milestone in national power grid.",
    "Unverified footage shows state officials accepting illegal transactions during private dinner.",
    "Shocking AI deepfake reveals simulated speech by world leader declaring emergency lockdown.",
    "Sensationalized news headline distorts economic metrics to create artificial market panic.",
    "Mismatched audio track overlaid onto authentic military parade footage creates false narrative.",
    "Scientific consensus confirms health benefits of standard dietary guidelines."
]

def generate_sample_dataset(output_dir="dataset", num_samples=60):
    """
    Generate synthetic dataset CSV files (train.csv, val.csv, test.csv)
    and dummy media placeholder files.
    """
    os.makedirs(os.path.join(output_dir, "text"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "videos"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "audio"), exist_ok=True)

    records = []
    for i in range(num_samples):
        sample_id = f"sample_{i+1:03d}"
        text_content = SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]
        cat = CATEGORIES[i % len(CATEGORIES)]
        label = 0 if cat == "Real Media" else 1

        img_path = f"images/{sample_id}.jpg"
        vid_path = f"videos/{sample_id}.mp4"
        aud_path = f"audio/{sample_id}.wav"

        records.append({
            "id": sample_id,
            "text": text_content,
            "image_path": img_path,
            "video_path": vid_path,
            "audio_path": aud_path,
            "label": label,
            "category": cat
        })

    df = pd.DataFrame(records)
    
    # Split 70% train, 15% val, 15% test
    n_train = int(num_samples * 0.7)
    n_val = int(num_samples * 0.15)
    
    train_df = df.iloc[:n_train]
    val_df = df.iloc[n_train:n_train+n_val]
    test_df = df.iloc[n_train+n_val:]

    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

    print(f"✅ Generated dataset in '{output_dir}':")
    print(f"   Train samples: {len(train_df)}")
    print(f"   Validation samples: {len(val_df)}")
    print(f"   Test samples: {len(test_df)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic multi-modal dataset.")
    parser.add_argument("--output_dir", type=str, default="dataset", help="Output directory")
    parser.add_argument("--num_samples", type=int, default=60, help="Number of total samples")
    args = parser.parse_args()

    generate_sample_dataset(args.output_dir, args.num_samples)
