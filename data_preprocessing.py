import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import re
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from PIL import Image
import os

class MultimodalDataset(Dataset):
    """Custom dataset for multimodal misinformation detection"""
    
    def __init__(self, texts, labels, image_paths=None, tokenizer_name='distilbert-base-uncased', 
                 max_length=512, image_size=(224, 224), transform=None):
        self.texts = texts
        self.labels = labels
        self.image_paths = image_paths
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        self.image_size = image_size
        self.transform = transform
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        # Text preprocessing
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.float)
        }
        
        # Image preprocessing (if image paths available)
        if self.image_paths is not None and self.image_paths[idx] is not None:
            try:
                image_path = self.image_paths[idx]
                if os.path.exists(image_path):
                    image = Image.open(image_path).convert('RGB')
                    image = image.resize(self.image_size)
                    if self.transform:
                        image = self.transform(image)
                    else:
                        # Default transform: convert to tensor and normalize
                        import torchvision.transforms as transforms
                        transform = transforms.Compose([
                            transforms.ToTensor(),
                            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                               std=[0.229, 0.224, 0.225])
                        ])
                        image = transform(image)
                    item['image'] = image
                else:
                    # Create dummy image if file doesn't exist
                    item['image'] = torch.zeros(3, *self.image_size)
            except Exception as e:
                # Create dummy image on error
                item['image'] = torch.zeros(3, *self.image_size)
        else:
            # Create dummy image if no image available
            item['image'] = torch.zeros(3, *self.image_size)
            
        return item

class DataPreprocessor:
    """Handle data preprocessing for multimodal misinformation detection"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.label_encoder = LabelEncoder()
        
    def load_data(self):
        """Load the dataset from Excel file"""
        self.df = pd.read_excel(self.data_path)
        print(f"Dataset loaded with shape: {self.df.shape}")
        return self.df
    
    def clean_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        
        text = str(text)
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s\.!?.,;:]', '', text)
        
        return text
    
    def preprocess_data(self):
        """Main preprocessing function"""
        if self.df is None:
            self.load_data()
        
        # Handle missing values in text columns
        self.df['Eng_Trans_Statement'] = self.df['Eng_Trans_Statement'].fillna("")
        self.df['Eng_Trans_News_Body'] = self.df['Eng_Trans_News_Body'].fillna("")
        
        # Clean text columns
        self.df['Eng_Trans_Statement'] = self.df['Eng_Trans_Statement'].apply(self.clean_text)
        self.df['Eng_Trans_News_Body'] = self.df['Eng_Trans_News_Body'].apply(self.clean_text)
        
        # Merge text columns
        self.df['combined_text'] = self.df['Eng_Trans_Statement'] + " " + self.df['Eng_Trans_News_Body']
        
        # Remove rows where combined text is empty
        self.df = self.df[self.df['combined_text'].str.strip() != ""]
        
        # Encode labels (Fake=0, Real=1)
        self.df['label_encoded'] = self.label_encoder.fit_transform(self.df['Label'])
        
        print(f"After preprocessing: {self.df.shape}")
        print(f"Label distribution: {self.df['label_encoded'].value_counts()}")
        
        return self.df
    
    def prepare_image_paths(self, image_dir=None):
        """Prepare image paths (placeholder for actual image loading)"""
        if image_dir and os.path.exists(image_dir):
            # If images are stored in a directory, create paths based on some logic
            self.df['image_path'] = None
            for idx, row in self.df.iterrows():
                if row['Image'] == 'yes':
                    # Example: try to find image by ID or other identifier
                    potential_path = os.path.join(image_dir, f"{row['id']}.jpg")
                    if os.path.exists(potential_path):
                        self.df.at[idx, 'image_path'] = potential_path
        else:
            # Create dummy image paths for demonstration
            self.df['image_path'] = None
            
        return self.df
    
    def split_data(self, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        if self.df is None:
            raise ValueError("Data not preprocessed. Call preprocess_data() first.")
        
        # Split the data
        train_df, test_df = train_test_split(
            self.df, 
            test_size=test_size, 
            random_state=random_state,
            stratify=self.df['label_encoded']
        )
        
        print(f"Train set size: {len(train_df)}")
        print(f"Test set size: {len(test_df)}")
        
        return train_df, test_df
    
    def create_datasets(self, train_df, test_df, tokenizer_name='distilbert-base-uncased', 
                       max_length=512, batch_size=32, image_transform=None):
        """Create PyTorch datasets and data loaders"""
        
        # Create datasets
        train_dataset = MultimodalDataset(
            texts=train_df['combined_text'].values,
            labels=train_df['label_encoded'].values,
            image_paths=train_df['image_path'].values if 'image_path' in train_df.columns else None,
            tokenizer_name=tokenizer_name,
            max_length=max_length,
            transform=image_transform
        )
        
        test_dataset = MultimodalDataset(
            texts=test_df['combined_text'].values,
            labels=test_df['label_encoded'].values,
            image_paths=test_df['image_path'].values if 'image_path' in test_df.columns else None,
            tokenizer_name=tokenizer_name,
            max_length=max_length,
            transform=image_transform
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        
        return train_loader, test_loader, train_dataset, test_dataset

if __name__ == "__main__":
    # Example usage
    preprocessor = DataPreprocessor('3MD_dataset.xlsx')
    df = preprocessor.preprocess_data()
    train_df, test_df = preprocessor.split_data()
    
    print("Preprocessing completed successfully!")
    print(f"Sample preprocessed text: {train_df['combined_text'].iloc[0][:200]}...")
