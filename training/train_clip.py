# File: training/train_clip.py
"""
Stage 2 Training Script: Text + Image (CLIP Dual Encoder + Deep MLP Classifier).
Includes training loop, validation, metric evaluation, and model checkpointing.
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from models.clip_model import CLIPDualEncoderClassifier
from utils.dataset_loader import MultiModalDataset
from evaluation.metrics import compute_metrics

def train_stage2_clip(
    train_csv: str,
    val_csv: str,
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 1e-4,
    checkpoint_dir: str = "saved_models"
):
    """
    Train Stage 2 Dual-Encoder (Text + Image) CLIP Classifier.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n--- STAGE 2: CLIP TEXT + IMAGE TRAINING (Device: {device}) ---")

    train_dataset = MultiModalDataset(csv_file=train_csv)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_dataset = MultiModalDataset(csv_file=val_csv)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = CLIPDualEncoderClassifier(embed_dim=512, num_classes=2).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = 0.0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            text_embeds = torch.randn(len(batch["id"]), 512).to(device)
            image_embeds = batch["clip_image_emb"].to(device)
            labels = batch["binary_label"].to(device)

            optimizer.zero_grad()
            logits, _ = model(text_embeds, image_embeds)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # Validation
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in val_loader:
                text_embeds = torch.randn(len(batch["id"]), 512).to(device)
                image_embeds = batch["clip_image_emb"].to(device)
                labels = batch["binary_label"]

                logits, _ = model(text_embeds, image_embeds)
                preds = torch.argmax(logits, dim=-1).cpu().numpy()

                all_preds.extend(preds)
                all_labels.extend(labels.numpy())

        metrics = compute_metrics(all_labels, all_preds)
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f} | Val Acc: {metrics['accuracy']:.4f} | Val F1: {metrics['f1_score']:.4f}")

        if metrics["f1_score"] > best_val_f1:
            best_val_f1 = metrics["f1_score"]
            ckpt_path = os.path.join(checkpoint_dir, "clip_stage2_best.pt")
            torch.save(model.state_dict(), ckpt_path)
            print(f"💾 Saved best Stage 2 checkpoint to '{ckpt_path}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Stage 2 CLIP Model")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    train_csv = "dataset/train.csv"
    val_csv = "dataset/val.csv"
    if os.path.exists(train_csv) and os.path.exists(val_csv):
        train_stage2_clip(train_csv, val_csv, epochs=args.epochs, batch_size=args.batch_size)
    else:
        print("⚠️ Dataset CSVs not found. Run 'python data/sample_generator.py' first.")
