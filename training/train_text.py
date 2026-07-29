# File: training/train_text.py
"""
Stage 1 Training Script: Text-Only Misinformation Detection.
Implements and benchmarks:
1. TF-IDF + Naive Bayes
2. TF-IDF + Linear SVM
3. TF-IDF + Random Forest
4. Fine-Tuned BERT (bert-base-uncased)
"""

import os
import argparse
import yaml
import torch
import torch.nn as nn
from torch.optim import AdamW
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

from models.bert_model import BERTTextClassifier
from evaluation.metrics import compute_metrics
from utils.preprocessing import clean_text

def train_stage1_baselines(train_csv: str, test_csv: str):
    """
    Train and compare traditional ML models on TF-IDF features.
    """
    print("\n--- STAGE 1: TRADITIONAL TF-IDF ML BASELINES ---")
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    X_train = [clean_text(t) for t in train_df["text"]]
    y_train = train_df["label"].values
    X_test = [clean_text(t) for t in test_df["text"]]
    y_test = test_df["label"].values

    # Vectorizer
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 1. Naive Bayes
    nb = MultinomialNB()
    nb.fit(X_train_vec, y_train)
    nb_preds = nb.predict(X_test_vec)
    nb_metrics = compute_metrics(y_test, nb_preds)
    print(f"1. Naive Bayes -> Accuracy: {nb_metrics['accuracy']:.4f}, F1: {nb_metrics['f1_score']:.4f}")

    # 2. Linear SVM
    svm = LinearSVC(max_iter=1000)
    svm.fit(X_train_vec, y_train)
    svm_preds = svm.predict(X_test_vec)
    svm_metrics = compute_metrics(y_test, svm_preds)
    print(f"2. Linear SVM  -> Accuracy: {svm_metrics['accuracy']:.4f}, F1: {svm_metrics['f1_score']:.4f}")

    # 3. Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_vec, y_train)
    rf_preds = rf.predict(X_test_vec)
    rf_metrics = compute_metrics(y_test, rf_preds)
    print(f"3. Random Forest -> Accuracy: {rf_metrics['accuracy']:.4f}, F1: {rf_metrics['f1_score']:.4f}\n")

def train_stage1_bert(train_csv: str, val_csv: str, epochs: int = 3, batch_size: int = 16, lr: float = 2e-5):
    """
    Fine-tune BERT transformer on text detection task.
    """
    print("--- STAGE 1: FINE-TUNING BERT (bert-base-uncased) ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    model = BERTTextClassifier(model_name="bert-base-uncased", num_classes=2).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    train_df = pd.read_csv(train_csv)
    texts = [clean_text(t) for t in train_df["text"]]
    labels = torch.tensor(train_df["label"].values, dtype=torch.long).to(device)

    model.train()
    for epoch in range(epochs):
        encoded = model.tokenize_text(texts, device=device)
        optimizer.zero_grad()
        logits = model(encoded["input_ids"], encoded["attention_mask"])
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        print(f"Epoch [{epoch+1}/{epochs}] - BERT Loss: {loss.item():.4f}")

    print("✅ Stage 1 Fine-Tuning complete.\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Stage 1 Text Models")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    train_csv = "dataset/train.csv"
    test_csv = "dataset/test.csv"
    
    if os.path.exists(train_csv) and os.path.exists(test_csv):
        train_stage1_baselines(train_csv, test_csv)
        train_stage1_bert(train_csv, test_csv, epochs=args.epochs)
    else:
        print("⚠️ Dataset files missing. Please run 'python data/sample_generator.py' first.")
