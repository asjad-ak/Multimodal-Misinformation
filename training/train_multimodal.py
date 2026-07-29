# File: training/train_multimodal.py
"""
Stage 3 Training Script: Full Multimodal System (Text + Image + Video + Audio).
Includes:
- Scaled Dot-Product Cross-Modal Attention
- Dual multi-task loss (Binary + Multi-class)
- Early stopping & model checkpointing
- Resume training capability
- Mixed precision training (Automatic Mixed Precision)
- GPU support with seamless CPU fallback
- Tensorboard / File logging
"""

import os
import argparse
import yaml
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from models.classifier import MultiModalMisinformationDetector
from utils.dataset_loader import MultiModalDataset
from evaluation.metrics import compute_metrics

class EarlyStopping:
    """Early stopping handler to prevent overfitting."""
    def __init__(self, patience: int = 3, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

def train_stage3_multimodal(
    train_csv: str = "dataset/train.csv",
    val_csv: str = "dataset/val.csv",
    epochs: int = 10,
    batch_size: int = 8,
    lr: float = 1e-4,
    use_mixed_precision: bool = True,
    resume_checkpoint: str = None,
    save_dir: str = "saved_models",
    log_dir: str = "results/logs"
):
    """
    Train full Stage 3 Multimodal Misinformation Classifier.
    """
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n========================================================")
    print(f"🚀 STAGE 3 FULL MULTIMODAL TRAINING (Device: {device})")
    print(f"========================================================\n")

    writer = SummaryWriter(log_dir=log_dir)
    early_stopping = EarlyStopping(patience=3)

    train_dataset = MultiModalDataset(csv_file=train_csv)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_dataset = MultiModalDataset(csv_file=val_csv)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = MultiModalMisinformationDetector().to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    binary_criterion = nn.CrossEntropyLoss()
    multiclass_criterion = nn.CrossEntropyLoss()

    scaler = GradScaler(enabled=use_mixed_precision and device.type == "cuda")

    start_epoch = 0
    if resume_checkpoint and os.path.exists(resume_checkpoint):
        checkpoint = torch.load(resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"🔄 Resumed training from checkpoint: {resume_checkpoint} (Epoch {start_epoch})")

    best_val_loss = float("inf")

    for epoch in range(start_epoch, epochs):
        model.train()
        running_loss = 0.0

        for step, batch in enumerate(train_loader):
            # Tokenize text
            texts = batch["text"]
            encoded_text = model.text_encoder.tokenize_text(texts, device=device)

            image_embeds = batch["clip_image_emb"].to(device)
            video_frames = batch["video"].to(device)
            audio_mfcc = batch["audio"].to(device)

            binary_labels = batch["binary_label"].to(device)
            multiclass_labels = batch["multiclass_label"].to(device)

            optimizer.zero_grad()

            with autocast(enabled=use_mixed_precision and device.type == "cuda"):
                outputs = model(
                    input_ids=encoded_text["input_ids"],
                    attention_mask=encoded_text["attention_mask"],
                    image_embeds=image_embeds,
                    video_frames=video_frames,
                    audio_mfcc=audio_mfcc
                )

                loss_bin = binary_criterion(outputs["binary_logits"], binary_labels)
                loss_multi = multiclass_criterion(outputs["multiclass_logits"], multiclass_labels)
                total_loss = loss_bin + 0.5 * loss_multi

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += total_loss.item()

        epoch_loss = running_loss / len(train_loader)
        writer.add_scalar("Loss/Train", epoch_loss, epoch)

        # Validation phase
        model.eval()
        val_running_loss = 0.0
        bin_preds, bin_targets = [], []

        with torch.no_grad():
            for batch in val_loader:
                texts = batch["text"]
                encoded_text = model.text_encoder.tokenize_text(texts, device=device)

                image_embeds = batch["clip_image_emb"].to(device)
                video_frames = batch["video"].to(device)
                audio_mfcc = batch["audio"].to(device)

                binary_labels = batch["binary_label"].to(device)
                multiclass_labels = batch["multiclass_label"].to(device)

                outputs = model(
                    input_ids=encoded_text["input_ids"],
                    attention_mask=encoded_text["attention_mask"],
                    image_embeds=image_embeds,
                    video_frames=video_frames,
                    audio_mfcc=audio_mfcc
                )

                loss_bin = binary_criterion(outputs["binary_logits"], binary_labels)
                loss_multi = multiclass_criterion(outputs["multiclass_logits"], multiclass_labels)
                v_loss = loss_bin + 0.5 * loss_multi
                val_running_loss += v_loss.item()

                preds = torch.argmax(outputs["binary_logits"], dim=-1).cpu().numpy()
                bin_preds.extend(preds)
                bin_targets.extend(binary_labels.cpu().numpy())

        val_loss = val_running_loss / len(val_loader)
        metrics = compute_metrics(bin_targets, bin_preds)

        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("Metrics/Accuracy", metrics["accuracy"], epoch)
        writer.add_scalar("Metrics/F1", metrics["f1_score"], epoch)

        print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {epoch_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {metrics['accuracy']:.4f} | Val F1: {metrics['f1_score']:.4f}")

        # Checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = os.path.join(save_dir, "best_multimodal_model.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "f1_score": metrics["f1_score"]
            }, checkpoint_path)
            print(f"💾 Saved best model checkpoint to '{checkpoint_path}'")

        if early_stopping(val_loss):
            print("🛑 Early stopping triggered. Training terminated.")
            break

    writer.close()
    print("✅ Stage 3 Multimodal Training finished successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Stage 3 Multimodal Model")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    train_csv = "dataset/train.csv"
    val_csv = "dataset/val.csv"
    if os.path.exists(train_csv) and os.path.exists(val_csv):
        train_stage3_multimodal(
            train_csv=train_csv,
            val_csv=val_csv,
            epochs=args.epochs,
            batch_size=args.batch_size,
            resume_checkpoint=args.resume
        )
    else:
        print("⚠️ Dataset files missing. Run 'python data/sample_generator.py' first.")
