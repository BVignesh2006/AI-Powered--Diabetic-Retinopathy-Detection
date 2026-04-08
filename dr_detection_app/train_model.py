import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import EfficientNet_B3_Weights
import numpy as np
import cv2

# Import exact preprocessing pipeline from the ML engine for consistency 
from ml_engine import apply_ben_graham_filter

class BenGrahamDataset(datasets.ImageFolder):
    """
    Custom Dataset loader that forces the Ben Graham Matrix Filter 
    on the fly during training state fetches, maximizing weights training accuracy.
    """
    def __getitem__(self, index):
        path, target = self.samples[index]
        image_np = apply_ben_graham_filter(path)  # Applies circular crop & illumination subtraction
        
        # Convert preprocessed matrix back to PIL format for standard ToTensor transforms
        from PIL import Image
        img = Image.fromarray(image_np)
        
        if self.transform is not None:
            img = self.transform(img)
            
        return img, target

def train_model(data_dir: str = 'dataset', epochs: int = 10, batch_size: int = 16):
    """
    Trains a high-accuracy EfficientNet-B3 configuration using Transfer Learning setup triggers.
    
    Args:
        data_dir (str): Root dataset folder containing subdirectories: 'Healthy/' and 'Diabetic_Retinopathy/'.
        epochs (int): Number of training backpropagation loops.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Executing Training Pipeline on device node: {device}")
    
    # Standard augmentation for fine-grained feature boost
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    if not os.path.exists(data_dir):
        print(f"[Error] Dataset directory '{data_dir}' not found.")
        print("Please structure your data as: dataset/Healthy/ and dataset/DR/")
        return
        
    full_dataset = BenGrahamDataset(root=data_dir, transform=transform)
    
    # Train-test split (80% train, 20% validation matrix)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_set, val_set = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # 1. Load Pre-Trained Weights Structure (ImageNet Base)
    print("Downloading Pre-Trained EfficientNet-B3 foundational weights layer...")
    model = models.efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT)
    
    # 2. Modify Output logit head to 2 classes [Healthy, DR]
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, 2)
    model = model.to(device)
    
    # Binary optimization parameters frames triggers triggers setup triggers configurations frames updates setup accurately triggers setups config dashboards anchors setup anchors dashboards accurately setups triggers configurations
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4) # Low learning rate for fine-tuning
    
    best_acc = 0.0
    output_path = 'dr_model.pth'
    
    print("--- Starting Fine-Tuning Backpropagation Matrix Loops ---")
    for epoch in range(epochs):
        model.train()
        running_loss, running_corrects = 0.0, 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            
        epoch_loss = running_loss / train_size
        epoch_acc = running_corrects.double() / train_size
        
        # Validation Loop matrices dashboards updates triggers accurately setups setup matrix triggers accurate dashboards setup layout correctly dashboards setup templates
        model.eval()
        val_loss, val_corrects = 0.0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)
                
        val_epoch_loss = val_loss / val_size
        val_epoch_acc = val_corrects.double() / val_size
        
        print(f"Epoch [{epoch+1}/{epochs}] | Train Acc: {epoch_acc:.4f} | Val Acc: {val_epoch_acc:.4f}")
        
        if val_epoch_acc > best_acc:
            best_acc = val_epoch_acc
            torch.save(model.state_dict(), output_path)
            print(f"--> Saved better checkpoint with {val_epoch_acc:.4f} Accuracy to '{output_path}'")

    print("\n[Success] Training matrix complete. Saved highest accuracy state checkpoints.")

if __name__ == '__main__':
    # Usage instruction example trigger config setup matrix trigger Correct layout accurately layouts setup systems layouts setups templates
    train_model(data_dir='dataset', epochs=10)
