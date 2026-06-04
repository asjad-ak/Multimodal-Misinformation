import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, DistilBertModel
from torchvision import models
import numpy as np

class TextEncoder(nn.Module):
    """Text encoder using DistilBERT"""
    
    def __init__(self, model_name='distilbert-base-uncased', freeze_bert=True):
        super(TextEncoder, self).__init__()
        self.bert = DistilBertModel.from_pretrained(model_name)
        
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        # Get the hidden size from BERT config
        self.hidden_size = self.bert.config.hidden_size
        
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # Use the [CLS] token representation (first token)
        text_features = outputs.last_hidden_state[:, 0, :]
        return text_features

class ImageEncoder(nn.Module):
    """Image encoder using ResNet50"""
    
    def __init__(self, pretrained=True, freeze_resnet=True):
        super(ImageEncoder, self).__init__()
        self.resnet = models.resnet50(pretrained=pretrained)
        
        # Remove the final classification layer
        self.resnet = nn.Sequential(*list(self.resnet.children())[:-1])
        
        if freeze_resnet:
            for param in self.resnet.parameters():
                param.requires_grad = False
        
        # ResNet50 outputs 2048 features
        self.feature_size = 2048
        
    def forward(self, images):
        features = self.resnet(images)
        # Flatten the features
        features = features.view(features.size(0), -1)
        return features

class MultimodalClassifier(nn.Module):
    """Multimodal classifier combining text and image features"""
    
    def __init__(self, text_model_name='distilbert-base-uncased', 
                 freeze_bert=True, freeze_resnet=True, hidden_dims=[512, 256], 
                 dropout_rate=0.3):
        super(MultimodalClassifier, self).__init__()
        
        # Text and Image encoders
        self.text_encoder = TextEncoder(text_model_name, freeze_bert)
        self.image_encoder = ImageEncoder(pretrained=True, freeze_resnet=freeze_resnet)
        
        # Get feature sizes
        text_feature_size = self.text_encoder.hidden_size
        image_feature_size = self.image_encoder.feature_size
        combined_feature_size = text_feature_size + image_feature_size
        
        # Build the classifier layers
        layers = []
        input_size = combined_feature_size
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_size, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            input_size = hidden_dim
        
        # Final output layer
        layers.append(nn.Linear(input_size, 1))
        
        self.classifier = nn.Sequential(*layers)
        
    def forward(self, input_ids, attention_mask, images):
        # Get text features
        text_features = self.text_encoder(input_ids, attention_mask)
        
        # Get image features
        image_features = self.image_encoder(images)
        
        # Combine features
        combined_features = torch.cat([text_features, image_features], dim=1)
        
        # Classify
        logits = self.classifier(combined_features)
        probabilities = torch.sigmoid(logits)
        
        return probabilities.squeeze()

class MultimodalTrainer:
    """Training class for the multimodal model"""
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        
    def train_epoch(self, dataloader, optimizer, criterion):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct_predictions = 0
        total_samples = 0
        
        for batch in dataloader:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            images = batch['image'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(input_ids, attention_mask, images)
            loss = criterion(outputs, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            predictions = (outputs > 0.5).float()
            correct_predictions += (predictions == labels).sum().item()
            total_samples += labels.size(0)
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct_predictions / total_samples
        
        return avg_loss, accuracy
    
    def evaluate(self, dataloader, criterion):
        """Evaluate the model"""
        self.model.eval()
        total_loss = 0
        correct_predictions = 0
        total_samples = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in dataloader:
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                images = batch['image'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                outputs = self.model(input_ids, attention_mask, images)
                loss = criterion(outputs, labels)
                
                # Statistics
                total_loss += loss.item()
                predictions = (outputs > 0.5).float()
                correct_predictions += (predictions == labels).sum().item()
                total_samples += labels.size(0)
                
                # Store predictions and labels for metrics
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct_predictions / total_samples
        
        return avg_loss, accuracy, all_predictions, all_labels
    
    def train(self, train_loader, val_loader, num_epochs=10, learning_rate=2e-5):
        """Train the model"""
        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        
        train_losses = []
        train_accuracies = []
        val_losses = []
        val_accuracies = []
        
        best_val_accuracy = 0
        best_model_state = None
        
        for epoch in range(num_epochs):
            # Training
            train_loss, train_accuracy = self.train_epoch(train_loader, optimizer, criterion)
            
            # Validation
            val_loss, val_accuracy, _, _ = self.evaluate(val_loader, criterion)
            
            # Store metrics
            train_losses.append(train_loss)
            train_accuracies.append(train_accuracy)
            val_losses.append(val_loss)
            val_accuracies.append(val_accuracy)
            
            # Print progress
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")
            print("-" * 50)
            
            # Save best model
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                best_model_state = self.model.state_dict().copy()
        
        # Load best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        return {
            'train_losses': train_losses,
            'train_accuracies': train_accuracies,
            'val_losses': val_losses,
            'val_accuracies': val_accuracies,
            'best_val_accuracy': best_val_accuracy
        }
    
    def save_model(self, filepath):
        """Save the model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'text_model_name': self.model.text_encoder.bert.name_or_path,
                'hidden_dims': [layer.out_features for layer in self.model.classifier 
                              if isinstance(layer, nn.Linear)][:-1],  # Exclude final layer
            }
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load the model"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded from {filepath}")

def calculate_metrics(predictions, labels):
    """Calculate classification metrics"""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average='binary')
    recall = recall_score(labels, predictions, average='binary')
    f1 = f1_score(labels, predictions, average='binary')
    cm = confusion_matrix(labels, predictions)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm
    }

if __name__ == "__main__":
    # Test the model architecture
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create model
    model = MultimodalClassifier(
        text_model_name='distilbert-base-uncased',
        hidden_dims=[512, 256],
        dropout_rate=0.3
    )
    
    # Test with dummy data
    batch_size = 4
    dummy_input_ids = torch.randint(0, 1000, (batch_size, 512))
    dummy_attention_mask = torch.ones(batch_size, 512)
    dummy_images = torch.randn(batch_size, 3, 224, 224)
    
    with torch.no_grad():
        outputs = model(dummy_input_ids, dummy_attention_mask, dummy_images)
    
    print(f"Model output shape: {outputs.shape}")
    print("Model architecture test successful!")
