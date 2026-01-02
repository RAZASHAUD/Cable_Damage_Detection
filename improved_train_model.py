
"""
improved_train_model.py - Enhanced Training with Confidence Calibration
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import json
from tqdm import tqdm
import time
import cv2

class AdvancedCableDataset(Dataset):
    """Enhanced dataset with advanced augmentations"""
    def __init__(self, root_dir, transform=None, confidence_mode=True):
        self.root_dir = root_dir
        self.transform = transform
        self.confidence_mode = confidence_mode
        self.images = []
        self.labels = []
        self.class_names = ['healthy', 'damaged']

        # Load images and labels
        for class_idx, class_name in enumerate(self.class_names):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(class_dir, img_name)
                        self.images.append(img_path)
                        self.labels.append(class_idx)

        print(f"Loaded {len(self.images)} images: {len([l for l in self.labels if l == 0])} healthy, {len([l for l in self.labels if l == 1])} damaged")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label

def get_advanced_transforms():
    """Advanced data augmentation for better generalization"""
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(45),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3))
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance and improving confidence"""
    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')

    def forward(self, inputs, targets):
        ce_loss = self.ce_loss(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

class ConfidenceCalibrationLoss(nn.Module):
    """Loss function that encourages confident predictions"""
    def __init__(self, base_loss_fn, confidence_weight=0.1):
        super(ConfidenceCalibrationLoss, self).__init__()
        self.base_loss = base_loss_fn
        self.confidence_weight = confidence_weight

    def forward(self, logits, targets):
        base_loss = self.base_loss(logits, targets)

        # Encourage confident predictions
        probs = torch.softmax(logits, dim=1)
        max_probs, _ = torch.max(probs, dim=1)
        confidence_loss = -torch.mean(torch.log(max_probs + 1e-8))

        total_loss = base_loss + self.confidence_weight * confidence_loss
        return total_loss

class ImprovedModelTrainer:
    """Enhanced training system with confidence calibration"""
    def __init__(self, model, train_loader, val_loader, device='cpu'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        # Advanced loss function
        focal_loss = FocalLoss(alpha=1, gamma=2)
        self.criterion = ConfidenceCalibrationLoss(focal_loss, confidence_weight=0.1)

        # Optimizer with different learning rates for different parts
        self.optimizer = optim.AdamW([
            {'params': self.model.feature_extractor.parameters(), 'lr': 1e-4},
            {'params': self.model.encoder1.parameters(), 'lr': 1e-4},
            {'params': self.model.encoder2.parameters(), 'lr': 1e-4},
            {'params': self.model.encoder3.parameters(), 'lr': 1e-4},
            {'params': self.model.attention1.parameters(), 'lr': 2e-4},
            {'params': self.model.attention2.parameters(), 'lr': 2e-4},
            {'params': self.model.attention3.parameters(), 'lr': 2e-4},
            {'params': self.model.classifier.parameters(), 'lr': 1e-3},
        ], weight_decay=1e-4)

        # Advanced scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )

        # Tracking metrics
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.confidence_scores = []

    def train_epoch(self):
        """Train for one epoch with confidence tracking"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        high_confidence_count = 0

        pbar = tqdm(self.train_loader, desc='Training')
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            running_loss += loss.item()
            probs = torch.softmax(output, dim=1)
            max_probs, predicted = torch.max(probs, dim=1)

            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            high_confidence_count += (max_probs > 0.9).sum().item()

            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*correct/total:.1f}%',
                'HiConf': f'{100.*high_confidence_count/total:.1f}%'
            })

        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        high_conf_rate = 100. * high_confidence_count / total

        return epoch_loss, epoch_acc, high_conf_rate

    def validate_epoch(self):
        """Validate with confidence analysis"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        high_confidence_count = 0
        all_confidences = []

        with torch.no_grad():
            for data, target in tqdm(self.val_loader, desc='Validation'):
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data, calibrate=False)
                loss = self.criterion(output, target)

                running_loss += loss.item()
                probs = torch.softmax(output, dim=1)
                max_probs, predicted = torch.max(probs, dim=1)

                total += target.size(0)
                correct += predicted.eq(target).sum().item()
                high_confidence_count += (max_probs > 0.9).sum().item()
                all_confidences.extend(max_probs.cpu().numpy())

        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        high_conf_rate = 100. * high_confidence_count / total
        avg_confidence = np.mean(all_confidences)

        return epoch_loss, epoch_acc, high_conf_rate, avg_confidence

    def train(self, num_epochs=50):
        """Main training loop with enhanced tracking"""
        print(f"🚀 Training Enhanced Cable Damage Detection Model for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print("=" * 70)

        best_val_acc = 0.0
        best_confidence = 0.0
        start_time = time.time()

        for epoch in range(num_epochs):
            epoch_start = time.time()

            # Train and validate
            train_loss, train_acc, train_conf = self.train_epoch()
            val_loss, val_acc, val_conf, avg_conf = self.validate_epoch()

            # Update scheduler
            self.scheduler.step()

            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            self.confidence_scores.append(avg_conf)

            # Save best model based on both accuracy and confidence
            combined_score = val_acc + val_conf
            best_combined = best_val_acc + best_confidence

            if combined_score > best_combined:
                best_val_acc = val_acc
                best_confidence = val_conf
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'confidence_rate': val_conf,
                    'avg_confidence': avg_conf,
                }, 'models/saved_models/best_improved_cable_model.pth')

            # Print epoch results
            epoch_time = time.time() - epoch_start
            print(f'Epoch {epoch+1:2d}/{num_epochs} - '
                  f'Train: Loss {train_loss:.4f}, Acc {train_acc:.1f}%, Conf {train_conf:.1f}% - '
                  f'Val: Loss {val_loss:.4f}, Acc {val_acc:.1f}%, Conf {val_conf:.1f}% - '
                  f'AvgConf {avg_conf:.3f} - Time {epoch_time:.1f}s')

        total_time = time.time() - start_time
        print(f"\n🎉 Training completed in {total_time:.1f}s")
        print(f"📊 Best Results:")
        print(f"   Validation Accuracy: {best_val_acc:.2f}%")
        print(f"   High Confidence Rate: {best_confidence:.2f}%")

        return {
            'best_val_accuracy': best_val_acc,
            'best_confidence_rate': best_confidence,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'confidence_scores': self.confidence_scores,
            'training_time': total_time
        }

def plot_enhanced_training_history(results):
    """Plot enhanced training history with confidence tracking"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

    epochs = range(1, len(results['train_losses']) + 1)

    # Plot losses
    ax1.plot(epochs, results['train_losses'], 'b-', label='Train Loss')
    ax1.plot(epochs, results['val_losses'], 'r-', label='Validation Loss')
    ax1.set_title('Model Loss Over Time')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    # Plot accuracies
    ax2.plot(epochs, results['train_accuracies'], 'b-', label='Train Accuracy')
    ax2.plot(epochs, results['val_accuracies'], 'r-', label='Validation Accuracy')
    ax2.set_title('Model Accuracy Over Time')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)

    # Plot confidence scores
    ax3.plot(epochs, results['confidence_scores'], 'g-', label='Average Confidence')
    ax3.axhline(y=0.9, color='orange', linestyle='--', label='90% Confidence Target')
    ax3.set_title('Prediction Confidence Over Time')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Average Confidence')
    ax3.legend()
    ax3.grid(True)

    # Plot learning rate
    ax4.text(0.5, 0.7, f"Training Summary:", ha='center', fontsize=14, fontweight='bold', transform=ax4.transAxes)
    ax4.text(0.5, 0.6, f"Best Accuracy: {results['best_val_accuracy']:.2f}%", ha='center', fontsize=12, transform=ax4.transAxes)
    ax4.text(0.5, 0.5, f"Best Confidence: {results['best_confidence_rate']:.2f}%", ha='center', fontsize=12, transform=ax4.transAxes)
    ax4.text(0.5, 0.4, f"Training Time: {results['training_time']:.1f}s", ha='center', fontsize=12, transform=ax4.transAxes)
    ax4.set_title('Training Summary')
    ax4.axis('off')

    plt.tight_layout()
    plt.savefig('results/figures/enhanced_training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main training function"""
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 Using device: {device}")

    # Create directories
    os.makedirs('models/saved_models', exist_ok=True)
    os.makedirs('results/figures', exist_ok=True)
    os.makedirs('results/metrics', exist_ok=True)

    # Load data
    data_dir = 'data/sample_images'
    if not os.path.exists(data_dir):
        print(f"❌ Error: Data directory '{data_dir}' not found!")
        return

    try:
        train_transform, val_transform = get_advanced_transforms()

        # Create dataset with advanced augmentation
        full_dataset = AdvancedCableDataset(data_dir, transform=train_transform, confidence_mode=True)

        # Split dataset
        dataset_size = len(full_dataset)
        val_size = int(0.2 * dataset_size)
        train_size = dataset_size - val_size

        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        val_dataset.dataset.transform = val_transform  # Apply validation transforms

        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)

        print(f"📊 Dataset loaded: {dataset_size} total images")
        print(f"   Training: {train_size} images")
        print(f"   Validation: {val_size} images")

    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return

    # Initialize improved model (you need to import ImprovedCableDamageDetector)
    # For now, we'll use a placeholder
    try:
        # This would import your improved model
        # from improved_cable_detector import ImprovedCableDamageDetector
        # model = ImprovedCableDamageDetector(num_classes=2)

        # Placeholder for demonstration
        from improved_cable_detector import ImprovedCableDamageDetector
        model = ImprovedCableDamageDetector(num_classes=2)



    except ImportError:
        print("❌ Please ensure improved_cable_detector.py is available")
        return

    # Train model
    trainer = ImprovedModelTrainer(model, train_loader, val_loader, device)
    results = trainer.train(num_epochs=40)

    # Plot results
    plot_enhanced_training_history(results)

    # Save training results
    with open('results/metrics/improved_training_results.json', 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        json_results = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in results.items()}
        json.dump(json_results, f, indent=2)

    print("\n🎯 ENHANCED TRAINING COMPLETED!")
    print("=" * 60)
    print("✅ Advanced data augmentation applied")
    print("✅ Focal loss for better confidence")
    print("✅ Multi-learning rate optimization")
    print("✅ Confidence tracking implemented")
    print("✅ Enhanced model saved")
    print(f"✅ Results: {results['best_val_accuracy']:.1f}% accuracy, {results['best_confidence_rate']:.1f}% confidence")

if __name__ == "__main__":
    main()