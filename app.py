from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from PIL import Image
import io
import base64
import json
import os
import re
from torchvision import transforms

from multimodal_model import MultimodalClassifier

app = Flask(__name__)
CORS(app)

# Global variables for model and tokenizer
model = None
tokenizer = None
device = None
image_transform = None

def load_model():
    """Load the trained model"""
    global model, tokenizer, device, image_transform
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load model configuration
    model_path = 'multimodal_model.pth'
    
    if not os.path.exists(model_path):
        print(f"Model file {model_path} not found. Using dummy model for demonstration.")
        # Create a dummy model for demonstration
        model = MultimodalClassifier(
            text_model_name='distilbert-base-uncased',
            hidden_dims=[512, 256],
            dropout_rate=0.3
        )
        model.eval()
    else:
        # Load trained model
        checkpoint = torch.load(model_path, map_location=device)
        model = MultimodalClassifier(
            text_model_name='distilbert-base-uncased',
            hidden_dims=[512, 256],
            dropout_rate=0.3
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        print("Model loaded successfully!")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
    
    # Define image transform
    image_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

def clean_text(text):
    """Clean and preprocess text input"""
    if not text:
        return ""
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove special characters but keep punctuation
    text = re.sub(r'[^\w\s\.!?.,;:]', '', text)
    
    return text

def preprocess_image(image_file):
    """Preprocess uploaded image"""
    try:
        # Read image file
        image_bytes = image_file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Apply transforms
        image_tensor = image_transform(image).unsqueeze(0)  # Add batch dimension
        
        return image_tensor
    except Exception as e:
        print(f"Error processing image: {e}")
        # Return dummy image tensor
        return torch.zeros(1, 3, 224, 224)

def preprocess_text(text, max_length=512):
    """Preprocess text input"""
    # Clean text
    cleaned_text = clean_text(text)
    
    # Tokenize
    encoding = tokenizer(
        cleaned_text,
        add_special_tokens=True,
        max_length=max_length,
        return_token_type_ids=False,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )
    
    return encoding['input_ids'], encoding['attention_mask']

def predict(text, image_tensor):
    """Make prediction using the model"""
    global model, device
    
    # Preprocess text
    input_ids, attention_mask = preprocess_text(text)
    
    # Move tensors to device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    image_tensor = image_tensor.to(device)
    
    # Make prediction
    with torch.no_grad():
        output = model(input_ids, attention_mask, image_tensor)
        probability = output.cpu().numpy()[0]
        prediction = 1 if probability > 0.5 else 0
    
    return prediction, probability

@app.route('/')
def home():
    """Serve the home page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_endpoint():
    """Prediction endpoint"""
    try:
        # Check if model is loaded
        if model is None:
            load_model()
        
        # Get text input
        text = request.form.get('text', '')
        
        # Get image input
        image_file = request.files.get('image')
        
        if not text and not image_file:
            return jsonify({
                'error': 'Please provide either text or image'
            }), 400
        
        # Handle image
        if image_file:
            image_tensor = preprocess_image(image_file)
        else:
            # Create dummy image if no image provided
            image_tensor = torch.zeros(1, 3, 224, 224)
        
        # Make prediction
        prediction, probability = predict(text, image_tensor)
        
        # Format response
        result = {
            'prediction': 'Real' if prediction == 1 else 'Fake',
            'confidence': float(probability) if prediction == 1 else float(1 - probability),
            'probability': float(probability),
            'text_provided': bool(text),
            'image_provided': bool(image_file)
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'error': f'Prediction failed: {str(e)}'
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': device
    })

@app.route('/model_info', methods=['GET'])
def model_info():
    """Get model information"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 404
    
    return jsonify({
        'model_type': 'Multimodal (Text + Image)',
        'text_encoder': 'DistilBERT',
        'image_encoder': 'ResNet50',
        'device': device,
        'input_text_max_length': 512,
        'input_image_size': [224, 224],
        'output': 'Binary classification (Fake/Real)'
    })

if __name__ == '__main__':
    # Load model on startup
    print("Loading model...")
    load_model()
    
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    
    # Run the app
    print("Starting Flask app...")
    app.run(debug=True, host='0.0.0.0', port=5000)
