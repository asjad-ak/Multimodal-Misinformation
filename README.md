# Multi-Modal Misinformation Dataset: A Deep Learning Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Transformers 4.30+](https://img.shields.io/badge/Transformers-4.30+-green.svg)](https://huggingface.co/docs/transformers/index)

---

## 📌 Project Overview
Misinformation in modern digital media rarely relies on a single modality. Malicious actors manipulate news through a combination of deceptive text headers, synthesized deepfake images, manipulated video clips, and voice-cloned audio. 

This repository presents a comprehensive, production-ready **3-Stage Deep Learning Framework for Multi-Modal Misinformation Detection** developed as a **B.Tech Major Project**.

The framework progresses across three stages:
1. **Stage 1 (Text-Only Detection):** Establishes baseline performance using TF-IDF with Naive Bayes, Linear SVM, Random Forest, and a fine-tuned `bert-base-uncased` transformer.
2. **Stage 2 (Text + Image Dual-Modal Detection):** Integrates OpenAI CLIP (ViT-B/32) to generate 512-dimensional text and image embeddings, concatenated into a Deep Multi-Layer Perceptron (MLP) classifier.
3. **Stage 3 (Full Multimodal System with Scaled Dot-Product Attention Fusion):** Fuses four distinct media modalities:
   - **Text:** Fine-tuned BERT embeddings ($d_{text}=768$)
   - **Image:** CLIP ViT-B/32 visual embeddings ($d_{image}=512$)
   - **Video:** VideoMAE / 3D-CNN temporal-spatial embeddings ($d_{video}=512$)
   - **Audio:** Librosa MFCC + Mel-spectrogram features ($d_{audio}=128$)
   - **Cross-Modal Fusion:** Scaled Dot-Product Cross-Modal Attention with learnable query/key/value projections.
   - **Classification:** Supports both Binary classification (*Real* vs. *Fake*) and Multi-class classification (*False Speech*, *AI Generated*, *Propaganda*, *Manipulated Media*, *Misleading Context*).

---

## 🏗 System Architecture

```
                               ┌───────────────────────────┐
                               │   Multi-Modal Media Input │
                               └─────────────┬─────────────┘
                                             │
      ┌──────────────────────┬───────────────┴───────────────┬──────────────────────┐
      │                      │                               │                      │
┌─────▼─────┐          ┌─────▼─────┐                   ┌─────▼─────┐          ┌─────▼─────┐
│   Text    │          │   Image   │                   │   Video   │          │   Audio   │
│ (Text.txt)│          │ (Img.jpg) │                   │ (Vid.mp4) │          │ (Aud.wav) │
└─────┬─────┘          └─────┬─────┘                   └─────┬─────┘          └─────┬─────┘
      │                      │                               │                      │
┌─────▼─────┐          ┌─────▼─────┐                   ┌─────▼─────┐          ┌─────▼─────┐
│   BERT    │          │CLIP ViT   │                   │ VideoMAE  │          │Librosa    │
│ Encoder   │          │ Encoder   │                   │ Encoder   │          │MFCC Enc.  │
└─────┬─────┘          └─────┬─────┘                   └─────┬─────┘          └─────┬─────┘
      │ (d=768)              │ (d=512)                       │ (d=512)              │ (d=128)
      └──────────────────────┼───────────────────────────────┼──────────────────────┘
                             │
                             ▼
              ┌─────────────────────────────┐
              │ Modal Alignment Projections │ (d_model = 512)
              └──────────────┬──────────────┘
                             │
                             ▼
              ┌─────────────────────────────┐
              │ Scaled Dot-Product Cross-   │
              │   Modal Attention Fusion    │
              └──────────────┬──────────────┘
                             │
                             ▼
              ┌─────────────────────────────┐
              │ Classification MLP Head     │
              └──────────────┬──────────────┘
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
   [Binary Classification]       [Multi-Class Classification]
      Real vs. Fake                - False Speech
                                   - AI Generated
                                   - Propaganda
                                   - Manipulated Media
                                   - Misleading Context
```

---

## 📁 Repository Directory Structure

```text
multimodal-misinformation/
├── README.md                 # Documentation and major project report
├── requirements.txt          # Python dependencies
├── environment.yml           # Conda environment definition
├── setup.py                  # Package installer script
├── .gitignore                # Git ignore configuration
├── LICENSE                   # MIT License
├── configs/                  # Model and training hyperparameters
│   ├── config.yaml           # Primary pipeline settings
│   └── model_config.yaml     # Encoder dimension & architecture specs
├── data/
│   └── sample_generator.py   # Script to generate synthetic sample dataset
├── dataset/                  # Dataset layout
│   ├── text/                 # Raw text files or corpus
│   ├── images/               # Image samples (.jpg, .png)
│   ├── videos/               # Video clips (.mp4)
│   ├── audio/                # Audio files (.wav)
│   ├── train.csv             # Training annotations
│   ├── val.csv               # Validation annotations
│   └── test.csv              # Test annotations
├── models/                   # Deep learning model architectures
│   ├── bert_model.py         # BERT text encoder & classifier
│   ├── clip_model.py         # CLIP text-image dual encoder & MLP classifier
│   ├── video_model.py        # VideoMAE / 3D-CNN video encoder
│   ├── audio_model.py        # Librosa MFCC + CNN audio encoder
│   ├── fusion.py             # Scaled Dot-Product Cross-Modal Attention Module
│   └── classifier.py         # Full Stage-3 Multimodal Classifier
├── training/                 # Model training scripts
│   ├── train_text.py         # Stage 1 training script
│   ├── train_clip.py         # Stage 2 training script
│   └── train_multimodal.py   # Stage 3 training script with mixed precision
├── evaluation/               # Evaluation metrics & ablation modules
│   ├── metrics.py            # Accuracy, Precision, Recall, F1, ROC-AUC
│   ├── confusion_matrix.py   # Confusion Matrix plotting tool
│   ├── roc_curve.py          # ROC and PR Curve visualizers
│   └── ablation.py           # Multi-modal ablation study runner
├── utils/                    # Preprocessing & Data loaders
│   ├── preprocessing.py      # Text cleaning & normalization
│   ├── image_loader.py       # Image transformations
│   ├── video_loader.py       # Video frame extraction & sampling
│   ├── audio_loader.py       # Librosa audio loading & MFCC extraction
│   ├── dataset_loader.py     # Unified PyTorch Dataset & DataLoader
│   └── feature_extraction.py # Feature extraction utilities
├── api/                      # Inference API & Web app
│   ├── app.py                # Flask web backend application
│   └── predict.py            # CLI prediction script
├── templates/                # Flask UI HTML layout
│   └── index.html            # Web dashboard interface
├── static/                   # Static CSS and JS assets
│   └── css/style.css
├── notebooks/                # Jupyter notebook for exploratory data analysis
│   └── demo_exploration.ipynb
├── results/                  # Generated metrics, plots, ablation tables
├── saved_models/             # Saved model checkpoints (.pt)
└── tests/                    # Unit testing suite
    ├── test_models.py
    ├── test_fusion.py
    └── test_loader.py
```

---

## ⚡ Quick Start & Installation

### Option 1: Using Pip
```bash
git clone https://github.com/your-username/multimodal-misinformation.git
cd multimodal-misinformation

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

### Option 2: Using Conda
```bash
conda env create -f environment.yml
conda activate multimodal-misinfo
```

---

## 📊 Dataset Preparation

Ensure your `dataset/` directory contains `train.csv`, `val.csv`, and `test.csv` with the following columns:

| Column Header | Description | Example |
| :--- | :--- | :--- |
| `id` | Sample unique identifier | `sample_001` |
| `text` | Headline or news text string | `"Breaking: Unverified claim regarding economic policy."` |
| `image_path` | Relative path to image file | `"images/sample_001.jpg"` |
| `video_path` | Relative path to video file | `"videos/sample_001.mp4"` |
| `audio_path` | Relative path to audio file | `"audio/sample_001.wav"` |
| `label` | Binary label (0: Real, 1: Fake) | `1` |
| `category` | Multi-class category label | `"AI Generated"` |

Generate synthetic sample dataset for testing:
```bash
python data/sample_generator.py --num_samples 100
```

---

## 🚀 Model Training

### Stage 1: Text-Only Models
Train and benchmark Naive Bayes, Linear SVM, Random Forest, and Fine-tuned BERT:
```bash
python training/train_text.py --config configs/config.yaml --epochs 5
```

### Stage 2: Text + Image (CLIP Dual Modality)
Train the Stage 2 CLIP + MLP classifier:
```bash
python training/train_clip.py --config configs/config.yaml --batch_size 32 --epochs 10
```

### Stage 3: Full Multimodal System (Text + Image + Video + Audio)
Train the complete cross-attention fusion architecture:
```bash
python training/train_multimodal.py \
  --config configs/config.yaml \
  --batch_size 16 \
  --epochs 15 \
  --use_mixed_precision \
  --save_dir saved_models/
```

---

## 🔬 Ablation Study

Run comprehensive multi-modal ablation experiments comparing individual modalities against the fused system:
```bash
python evaluation/ablation.py --config configs/config.yaml --output_dir results/
```

### Sample Performance Comparison Table

| Modality Combination | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Only Text (BERT)** | 84.5 | 83.2 | 85.1 | 84.1 | 0.892 |
| **Only Image (CLIP)** | 78.2 | 76.8 | 79.0 | 77.8 | 0.835 |
| **Text + Image** | 89.4 | 88.7 | 89.9 | 89.3 | 0.941 |
| **Text + Video** | 88.1 | 87.5 | 88.3 | 87.9 | 0.932 |
| **Image + Video** | 81.3 | 80.5 | 82.0 | 81.2 | 0.867 |
| **Full Fused System (Stage 3)** | **94.8** | **94.2** | **95.1** | **94.6** | **0.983** |

---

## 🔍 Single Sample Inference (CLI)

Run predictions on any arbitrary sample using the CLI tool:
```bash
python api/predict.py \
  --text "Breaking news: Unverified video shows synthetic speech." \
  --image dataset/images/sample_001.jpg \
  --video dataset/videos/sample_001.mp4 \
  --audio dataset/audio/sample_001.wav \
  --model_path saved_models/best_multimodal_model.pt
```

---

## 🌐 Web Application Interface

Launch the interactive Flask web application:
```bash
python api/app.py --port 5000
```
Open your browser at `http://localhost:5000` to upload text, image, video, and audio files, visualize real-time prediction probabilities, cross-modal attention heatmaps, and Grad-CAM visual explanations.

---

## 🎓 Citation & Major Project Information
- **Title:** Multi-Modal Misinformation Dataset: A Deep Learning Framework
- **Course:** B.Tech Major Project (Computer Science & Engineering)
- **Year:** 2026

If you use this repository in your research or project, please cite:
```bibtex
@article{multimodal_misinformation_2026,
  title={Multi-Modal Misinformation Dataset: A Deep Learning Framework},
  author={Major Project Research Team},
  journal={B.Tech Major Project Report},
  year={2026}
}
```

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
