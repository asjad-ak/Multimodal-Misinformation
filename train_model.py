import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import argparse
import os
import json

from data_preprocessing import DataPreprocessor
from multimodal_model import MultimodalClassifier, MultimodalTrainer, calculate_metrics

def plot_training_history(history, save_path='training_history.png'):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    ax1.plot(history['train_losses'], label='Train Loss')
    ax1.plot(history['val_losses'], label='Validation Loss')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(history['train_accuracies'], label='Train Accuracy')
    ax2.plot(history['val_accuracies'], label='Validation Accuracy')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Training history plot saved to {save_path}")

def plot_confusion_matrix(cm, save_path='confusion_matrix.png'):
    """Plot confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Fake', 'Real'], 
                yticklabels=['Fake', 'Real'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(save_path)
    plt.close()
    print(f"Confusion matrix plot saved to {save_path}")

def main():
    parser = argparse.ArgumentParser(description='Train multimodal misinformation detection model')
    parser.add_argument('--data_path', type=str, default='3MD_dataset.xlsx', 
                       help='Path to the dataset')
    parser.add_argument('--batch_size', type=int, default=16, 
                       help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=10, 
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=2e-5, 
                       help='Learning rate')
    parser.add_argument('--max_length', type=int, default=512, 
                       help='Maximum text length')
    parser.add_argument('--hidden_dims', type=list, default=[512, 256], 
                       help='Hidden dimensions for classifier')
    parser.add_argument('--dropout_rate', type=float, default=0.3, 
                       help='Dropout rate')
    parser.add_argument('--freeze_bert', action='store_true', default=True,
                       help='Freeze BERT parameters')
    parser.add_argument('--freeze_resnet', action='store_true', default=True,
                       help='Freeze ResNet parameters')
    parser.add_argument('--model_save_path', type=str, default='multimodal_model.pth',
                       help='Path to save the trained model')
    parser.add_argument('--results_dir', type=str, default='results',
                       help='Directory to save results')
    
    args = parser.parse_args()
    
    # Create results directory
    os.makedirs(args.results_dir, exist_ok=True)
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Data preprocessing
    print("Loading and preprocessing data...")
    preprocessor = DataPreprocessor(args.data_path)
    df = preprocessor.preprocess_data()
    
    # Split data
    train_df, test_df = preprocessor.split_data(test_size=0.2, random_state=42)
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, test_loader, train_dataset, test_dataset = preprocessor.create_datasets(
        train_df, test_df, 
        tokenizer_name='distilbert-base-uncased',
        max_length=args.max_length,
        batch_size=args.batch_size
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Create model
    print("Creating model...")
    model = MultimodalClassifier(
        text_model_name='distilbert-base-uncased',
        freeze_bert=args.freeze_bert,
        freeze_resnet=args.freeze_resnet,
        hidden_dims=args.hidden_dims,
        dropout_rate=args.dropout_rate
    )
    
    # Create trainer
    trainer = MultimodalTrainer(model, device)
    
    # Train model
    print("Starting training...")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=test_loader,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate
    )
    
    # Evaluate on test set
    print("Evaluating on test set...")
    criterion = nn.BCELoss()
    test_loss, test_accuracy, predictions, labels = trainer.evaluate(test_loader, criterion)
    
    # Calculate detailed metrics
    metrics = calculate_metrics(predictions, labels)
    
    print("\n" + "="*50)
    print("FINAL RESULTS")
    print("="*50)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-Score: {metrics['f1_score']:.4f}")
    print(f"Confusion Matrix:\n{metrics['confusion_matrix']}")
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(labels, predictions, target_names=['Fake', 'Real']))
    
    # Save model
    trainer.save_model(args.model_save_path)
    
    # Save training history
    history_path = os.path.join(args.results_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    # Save metrics
    metrics_path = os.path.join(args.results_dir, 'test_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Plot training history
    plot_training_history(history, os.path.join(args.results_dir, 'training_history.png'))
    
    # Plot confusion matrix
    plot_confusion_matrix(metrics['confusion_matrix'], os.path.join(args.results_dir, 'confusion_matrix.png'))
    
    print(f"\nAll results saved to {args.results_dir}/")
    print(f"Model saved to {args.model_save_path}")
    
    # Save model configuration
    config = {
        'model_args': vars(args),
        'device': device,
        'final_metrics': metrics,
        'training_history': {
            'best_val_accuracy': history['best_val_accuracy'],
            'final_train_loss': history['train_losses'][-1],
            'final_val_loss': history['val_losses'][-1],
            'final_train_accuracy': history['train_accuracies'][-1],
            'final_val_accuracy': history['val_accuracies'][-1]
        }
    }
    
    config_path = os.path.join(args.results_dir, 'model_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print("Training completed successfully!")

if __name__ == "__main__":
    main()
