#!/usr/bin/env python3
"""
Test script for the Multimodal Misinformation Detection System
"""

import requests
import json
import time
import threading
import subprocess
import sys
import os

def test_api():
    """Test the API endpoints"""
    base_url = "http://localhost:5000"
    
    print("🧪 Testing API Endpoints...")
    
    # Test health endpoint
    try:
        response = requests.get(f"{base_url}/health")
        print(f"✅ Health check: {response.json()}")
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return False
    
    # Test model info endpoint
    try:
        response = requests.get(f"{base_url}/model_info")
        print(f"✅ Model info: {response.json()}")
    except Exception as e:
        print(f"❌ Model info failed: {e}")
        return False
    
    # Test prediction with text only
    try:
        data = {'text': 'Breaking news: Scientists discover miracle cure that works in 5 minutes!'}
        response = requests.post(f"{base_url}/predict", data=data)
        result = response.json()
        print(f"✅ Text-only prediction: {result}")
    except Exception as e:
        print(f"❌ Text prediction failed: {e}")
        return False
    
    # Test prediction with different text
    try:
        data = {'text': 'Recent study published in Nature Medicine shows promising results for new cancer treatment approach.'}
        response = requests.post(f"{base_url}/predict", data=data)
        result = response.json()
        print(f"✅ Scientific text prediction: {result}")
    except Exception as e:
        print(f"❌ Scientific text prediction failed: {e}")
        return False
    
    print("🎉 All API tests completed successfully!")
    return True

def start_flask_app():
    """Start Flask app in background"""
    try:
        # Change to the correct directory
        os.chdir('c:\\Users\\lenovo\\OneDrive\\Documents\\Multimodal Misinformation')
        
        # Start Flask app
        subprocess.run([sys.executable, 'app.py'], check=True)
    except Exception as e:
        print(f"Failed to start Flask app: {e}")

def main():
    print("Multimodal Misinformation Detection System Test")
    print("=" * 50)
    
    # Check if required files exist
    required_files = [
        'app.py',
        'data_preprocessing.py', 
        'multimodal_model.py',
        'train_model.py',
        'requirements.txt',
        'templates/index.html'
    ]
    
    print("Checking required files...")
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"Missing files: {missing_files}")
        return
    else:
        print("All required files present!")
    
    # Test data preprocessing
    print("\nTesting data preprocessing...")
    try:
        from data_preprocessing import DataPreprocessor
        preprocessor = DataPreprocessor('3MD_dataset.xlsx')
        df = preprocessor.preprocess_data()
        print(f"Data preprocessing successful! Dataset shape: {df.shape}")
    except Exception as e:
        print(f"Data preprocessing failed: {e}")
        return
    
    # Test model architecture
    print("\nTesting model architecture...")
    try:
        from multimodal_model import MultimodalClassifier
        import torch
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = MultimodalClassifier(text_model_name='distilbert-base-uncased')
        print(f"Model architecture test successful! Using device: {device}")
    except Exception as e:
        print(f"Model architecture test failed: {e}")
        return
    
    # Instructions for manual testing
    print("\n" + "=" * 50)
    print("SYSTEM READY FOR TESTING!")
    print("=" * 50)
    print("\nTo test the complete system:")
    print("1. Start the Flask app: python app.py")
    print("2. Open browser to: http://localhost:5000")
    print("3. Test with text input in the web interface")
    print("4. Optionally upload images for multimodal analysis")
    
    print("\nAPI Testing Examples:")
    print("- Health check: GET http://localhost:5000/health")
    print("- Model info: GET http://localhost:5000/model_info")
    print("- Predict: POST http://localhost:5000/predict")
    
    print("\nTo train the model:")
    print("python train_model.py")
    print("This will create 'multimodal_model.pth' for better predictions")
    
    print("\nSystem components verified successfully!")
    print("Ready to detect misinformation!")

if __name__ == "__main__":
    main()
