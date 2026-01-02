
"""
cable_detector.py - Cable Damage Detection Model
Complete implementation for binary classification of healthy vs damaged cables
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import cv2
import numpy as np
from PIL import Image
import os

class CableDamageDetector(nn.Module):
    """
    Enhanced CNN for Cable Damage Detection
    Binary classification: 0 = Healthy, 1 = Damaged
    """
    def __init__(self, num_classes=2):
        super(CableDamageDetector, self).__init__()

        # Feature extraction layers with attention
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Attention mechanism
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(512, 256, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, 1),
            nn.Sigmoid()
        )

        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # Feature extraction
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)

        # Apply attention
        attention_weights = self.attention(x)
        x = x * attention_weights

        # Global pooling and classification
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)

        return x

class CableImageProcessor:
    """
    Image preprocessing utilities for cable detection
    """
    def __init__(self, image_size=224):
        self.image_size = image_size
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])

    def preprocess_image(self, image_path):
        """Preprocess single image for prediction"""
        image = Image.open(image_path).convert('RGB')
        return self.transform(image).unsqueeze(0)

    def preprocess_cv2_image(self, cv2_image):
        """Preprocess OpenCV image for prediction"""
        # Convert BGR to RGB
        image = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        return self.transform(image).unsqueeze(0)

class CableDamagePredictor:
    """
    Complete prediction system for cable damage detection
    """
    def __init__(self, model_path=None, device='cpu'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = CableDamageDetector(num_classes=2)
        self.processor = CableImageProcessor()
        self.class_names = ['Healthy', 'Damaged']

        if model_path and os.path.exists(model_path):
            self.load_model(model_path)

    def load_model(self, model_path):
        """Load trained model weights"""
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        self.model.to(self.device)
        self.model.eval()

    def predict_image(self, image_path):
        """
        Predict cable condition from image path
        Returns: prediction, confidence, probabilities
        """
        try:
            # Preprocess image
            input_tensor = self.processor.preprocess_image(image_path)
            input_tensor = input_tensor.to(self.device)

            # Make prediction
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = F.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)

            predicted_class = self.class_names[predicted.item()]
            confidence_score = confidence.item()
            prob_healthy = probabilities[0][0].item()
            prob_damaged = probabilities[0][1].item()

            return {
                'prediction': predicted_class,
                'confidence': confidence_score,
                'healthy_probability': prob_healthy,
                'damaged_probability': prob_damaged,
                'is_damaged': predicted.item() == 1
            }

        except Exception as e:
            return {
                'error': str(e),
                'prediction': 'Error',
                'confidence': 0.0
            }

    def predict_batch(self, image_paths):
        """Predict multiple images at once"""
        results = []
        for img_path in image_paths:
            result = self.predict_image(img_path)
            result['image_path'] = img_path
            results.append(result)
        return results

# Utility functions
def create_sample_dataset():
    """Create directory structure for sample dataset"""
    dirs = [
        'data/sample_images/healthy',
        'data/sample_images/damaged',
        'data/processed',
        'models/saved_models',
        'results/figures',
        'results/metrics',
        'results/paper_results'
    ]

    for directory in dirs:
        os.makedirs(directory, exist_ok=True)

    print("✓ Directory structure created successfully!")

def get_model_summary(model):
    """Get model parameter summary"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_size_mb': total_params * 4 / (1024 * 1024)  # Assuming 4 bytes per parameter
    }

if __name__ == "__main__":
    # Test model creation
    model = CableDamageDetector()
    summary = get_model_summary(model)

    print("Cable Damage Detection Model Summary:")
    print(f"Total Parameters: {summary['total_parameters']:,}")
    print(f"Trainable Parameters: {summary['trainable_parameters']:,}")
    print(f"Model Size: {summary['model_size_mb']:.2f} MB")

    # Create directory structure
    create_sample_dataset()
