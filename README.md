# Multimodal Misinformation Detection System

A full-stack system for detecting fake news using both text and image analysis powered by deep learning.

## 🚀 Features

- **Multimodal Analysis**: Combines text (DistilBERT) and image (ResNet50) features
- **Deep Learning**: Uses state-of-the-art pretrained models
- **Web Interface**: Beautiful and responsive HTML frontend
- **REST API**: Flask backend with prediction endpoints
- **Real-time Prediction**: Instant analysis of text and images

## 📁 Project Structure

```
Multimodal Misinformation/
├── app.py                    # Flask web application
├── data_preprocessing.py     # Data preprocessing utilities
├── multimodal_model.py       # Model architecture and training
├── train_model.py           # Model training script
├── requirements.txt          # Python dependencies
├── 3MD_dataset.xlsx         # Dataset file
├── templates/
│   └── index.html           # Frontend interface
├── results/                 # Training results (auto-created)
└── multimodal_model.pth     # Trained model (generated after training)
```

## 🛠️ Installation

1. **Clone/Download the project**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Dataset

The system uses the 3MD (Multimodal Misinformation Detection) dataset with the following columns:
- `Eng_Trans_Statement`: English translated statement
- `Eng_Trans_News_Body`: English translated news body  
- `Image`: Indicates if image is available ('yes'/'no')
- `Label`: Ground truth (True=Real, False=Fake)

## 🏋️ Training the Model

Run the training script:

```bash
python train_model.py
```

**Training Options**:
```bash
python train_model.py --batch_size 16 --num_epochs 10 --learning_rate 2e-5
```

**Training Parameters**:
- `--batch_size`: Batch size (default: 16)
- `--num_epochs`: Number of epochs (default: 10)
- `--learning_rate`: Learning rate (default: 2e-5)
- `--max_length`: Maximum text length (default: 512)
- `--hidden_dims`: Hidden layer dimensions (default: [512, 256])
- `--dropout_rate`: Dropout rate (default: 0.3)
- `--freeze_bert`: Freeze BERT parameters (default: True)
- `--freeze_resnet`: Freeze ResNet parameters (default: True)

## 🌐 Running the Web Application

Start the Flask application:

```bash
python app.py
```

The application will be available at: `http://localhost:5000`

## 📡 API Endpoints

### `/predict` (POST)
Make predictions using text and/or images.

**Request**: `multipart/form-data`
- `text` (string): News text to analyze
- `image` (file, optional): Image file to analyze

**Response**:
```json
{
  "prediction": "Real" | "Fake",
  "confidence": 0.95,
  "probability": 0.95,
  "text_provided": true,
  "image_provided": false
}
```

### `/health` (GET)
Check API health status.

### `/model_info` (GET)
Get model information and configuration.

## 🧪 Testing the System

### 1. Test with Python Script

```python
import requests

# Test with text only
data = {'text': 'Breaking news: Scientists discover cure for cancer!'}
response = requests.post('http://localhost:5000/predict', data=data)
print(response.json())

# Test with text and image
files = {'image': open('test_image.jpg', 'rb')}
data = {'text': 'Check out this amazing discovery!'}
response = requests.post('http://localhost:5000/predict', files=files, data=data)
print(response.json())
```

### 2. Test via Web Interface

1. Open `http://localhost:5000` in your browser
2. Enter text in the text area
3. Optionally upload an image
4. Click "Analyze for Misinformation"
5. View the prediction results

## 🎯 Model Architecture

### Text Encoder
- **Model**: DistilBERT (base-uncased)
- **Output**: 768-dimensional embeddings
- **Features**: Contextual text understanding

### Image Encoder  
- **Model**: ResNet50 (pretrained on ImageNet)
- **Output**: 2048-dimensional features
- **Features**: Visual pattern recognition

### Classifier
- **Input**: Concatenated text + image features (2816 dimensions)
- **Layers**: Fully connected with dropout
- **Output**: Binary classification (Fake/Real)

## 📈 Performance Metrics

The system provides comprehensive evaluation metrics:
- **Accuracy**: Overall prediction accuracy
- **Precision**: True positive rate for fake news detection
- **Recall**: Sensitivity of fake news detection
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed classification results

## 🔧 Customization

### Adding New Models
Modify `multimodal_model.py` to experiment with different architectures:
- Change text encoder (BERT, RoBERTa, etc.)
- Modify image encoder (EfficientNet, ViT, etc.)
- Adjust classifier layers

### Data Preprocessing
Customize `data_preprocessing.py` for different datasets:
- Text cleaning functions
- Image preprocessing
- Feature engineering

## 🐛 Troubleshooting

### Common Issues

1. **Model not found**: Run training script first to generate `multimodal_model.pth`
2. **Memory issues**: Reduce batch size or use smaller models
3. **CUDA errors**: Ensure PyTorch CUDA version matches your GPU
4. **Image upload fails**: Check file format and size limits

### Dependencies
- Python 3.8+
- PyTorch with CUDA support (recommended)
- 8GB+ RAM for training
- GPU recommended for faster training

## 📝 License

This project is for educational and research purposes.

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests!

## 📧 Contact

For questions or support, please open an issue in the repository.
