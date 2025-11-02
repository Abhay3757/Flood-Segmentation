"""
Training script for ResUNet flood segmentation model
Includes loss functions, metrics, and training loop
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
import yaml
import json
from datetime import datetime

from resunet_model import ResUNet
from dataset import SEN1FloodsDataset, create_dataloaders
from preprocessing import SARPreprocessor, AugmentationPipeline


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation
    Loss = 1 - Dice Coefficient
    """
    def __init__(self, smooth: float = 1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predictions (B, 1, H, W) with sigmoid applied
            target: Ground truth (B, H, W) or (B, 1, H, W)
        """
        # Ensure target has same shape as pred
        if target.dim() == 3:
            target = target.unsqueeze(1)
        
        # Flatten
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        
        # Compute Dice
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        
        return 1 - dice


class CombinedLoss(nn.Module):
    """
    Combined BCE + Dice Loss for better segmentation
    """
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, use_logits: bool = True):
        super(CombinedLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.use_logits = use_logits
        
        if use_logits:
            self.bce = nn.BCEWithLogitsLoss()
        else:
            self.bce = nn.BCELoss()
        self.dice = DiceLoss()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Ensure target has same shape as pred for BCE
        if target.dim() == 3:
            target = target.unsqueeze(1)
        
        bce_loss = self.bce(pred, target)
        
        # Apply sigmoid to logits for Dice loss calculation
        if self.use_logits:
            pred_probs = torch.sigmoid(pred)
        else:
            pred_probs = pred
            
        dice_loss = self.dice(pred_probs, target)
        
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class MetricsCalculator:
    """Calculate segmentation metrics"""
    
    @staticmethod
    def calculate_iou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
        """Calculate Intersection over Union (IoU)"""
        pred_binary = (pred > threshold).float()
        
        if target.dim() == 3:
            target = target.unsqueeze(1)
        
        intersection = (pred_binary * target).sum()
        union = pred_binary.sum() + target.sum() - intersection
        
        iou = (intersection + 1e-8) / (union + 1e-8)
        return iou.item()
    
    @staticmethod
    def calculate_f1(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> tuple:
        """Calculate Precision, Recall, and F1 Score"""
        pred_binary = (pred > threshold).float()
        
        if target.dim() == 3:
            target = target.unsqueeze(1)
        
        tp = (pred_binary * target).sum()
        fp = (pred_binary * (1 - target)).sum()
        fn = ((1 - pred_binary) * target).sum()
        
        precision = (tp + 1e-8) / (tp + fp + 1e-8)
        recall = (tp + 1e-8) / (tp + fn + 1e-8)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
        
        return precision.item(), recall.item(), f1.item()
    
    @staticmethod
    def calculate_accuracy(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
        """Calculate pixel-wise accuracy"""
        pred_binary = (pred > threshold).float()
        
        if target.dim() == 3:
            target = target.unsqueeze(1)
        
        correct = (pred_binary == target).float().sum()
        total = target.numel()
        
        return (correct / total).item()


class Trainer:
    """Training handler for ResUNet"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        device: torch.device,
        num_epochs: int = 50,
        use_amp: bool = True,
        checkpoint_dir: str = 'checkpoints',
        log_dir: str = 'logs',
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.num_epochs = num_epochs
        self.use_amp = use_amp
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir = Path(log_dir)
        
        # Create directories
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.log_dir.mkdir(exist_ok=True)
        
        # AMP scaler
        self.scaler = torch.amp.GradScaler('cuda') if use_amp else None
        
        # Metrics calculator
        self.metrics = MetricsCalculator()
        
        # History
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_iou': [],
            'val_f1': [],
            'val_accuracy': [],
            'learning_rates': [],
        }
        
        self.best_val_loss = float('inf')
        self.best_val_iou = 0.0
    
    def train_epoch(self) -> dict:
        """Train for one epoch"""
        self.model.train()
        
        epoch_loss = 0.0
        num_batches = len(self.train_loader)
        
        pbar = tqdm(self.train_loader, desc='Training')
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with AMP
            if self.use_amp:
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                # Backward pass
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
            
            # Update metrics
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = epoch_loss / num_batches
        
        return {'loss': avg_loss}
    
    def validate(self) -> dict:
        """Validate the model"""
        self.model.eval()
        
        val_loss = 0.0
        val_iou = 0.0
        val_f1 = 0.0
        val_accuracy = 0.0
        num_batches = len(self.val_loader)
        
        pbar = tqdm(self.val_loader, desc='Validation')
        
        with torch.no_grad():
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                if self.use_amp:
                    with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                        outputs = self.model(images)
                        loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                # Convert logits to probabilities for metrics
                outputs_probs = torch.sigmoid(outputs)
                
                # Calculate metrics
                val_loss += loss.item()
                val_iou += self.metrics.calculate_iou(outputs_probs, labels)
                _, _, f1 = self.metrics.calculate_f1(outputs_probs, labels)
                val_f1 += f1
                val_accuracy += self.metrics.calculate_accuracy(outputs_probs, labels)
                
                pbar.set_postfix({'loss': loss.item()})
        
        # Average metrics
        metrics = {
            'loss': val_loss / num_batches,
            'iou': val_iou / num_batches,
            'f1': val_f1 / num_batches,
            'accuracy': val_accuracy / num_batches,
        }
        
        return metrics
    
    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'history': self.history,
        }
        
        # Save latest
        checkpoint_path = self.checkpoint_dir / 'latest_checkpoint.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"✓ Saved best model (IoU: {metrics['iou']:.4f})")
    
    def plot_history(self):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # Loss
        axes[0, 0].plot(epochs, self.history['train_loss'], label='Train Loss', marker='o')
        axes[0, 0].plot(epochs, self.history['val_loss'], label='Val Loss', marker='s')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # IoU
        axes[0, 1].plot(epochs, self.history['val_iou'], label='Val IoU', marker='o', color='green')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('IoU')
        axes[0, 1].set_title('Validation IoU')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # F1 Score
        axes[1, 0].plot(epochs, self.history['val_f1'], label='Val F1', marker='o', color='orange')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].set_title('Validation F1 Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Accuracy
        axes[1, 1].plot(epochs, self.history['val_accuracy'], label='Val Accuracy', marker='o', color='red')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].set_title('Validation Accuracy')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(self.log_dir / 'training_history.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def train(self, scheduler=None):
        """Main training loop"""
        print("="*70)
        print(" Starting Training ".center(70, "="))
        print("="*70)
        print(f"Device: {self.device}")
        print(f"Epochs: {self.num_epochs}")
        print(f"Mixed Precision: {self.use_amp}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print("="*70)
        
        for epoch in range(1, self.num_epochs + 1):
            print(f"\nEpoch {epoch}/{self.num_epochs}")
            print("-"*70)
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_iou'].append(val_metrics['iou'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_accuracy'].append(val_metrics['accuracy'])
            
            # Learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['learning_rates'].append(current_lr)
            
            # Print metrics
            print(f"\nTrain Loss: {train_metrics['loss']:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f}")
            print(f"Val IoU: {val_metrics['iou']:.4f}")
            print(f"Val F1: {val_metrics['f1']:.4f}")
            print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
            print(f"Learning Rate: {current_lr:.6f}")
            
            # Save checkpoint
            is_best = val_metrics['iou'] > self.best_val_iou
            if is_best:
                self.best_val_iou = val_metrics['iou']
                self.best_val_loss = val_metrics['loss']
            
            self.save_checkpoint(epoch, val_metrics, is_best)
            
            # Update scheduler
            if scheduler is not None:
                scheduler.step(val_metrics['loss'])
            
            # Plot history
            if epoch % 5 == 0:
                self.plot_history()
        
        print("\n" + "="*70)
        print(" Training Complete! ".center(70, "="))
        print("="*70)
        print(f"Best Val IoU: {self.best_val_iou:.4f}")
        print(f"Best Val Loss: {self.best_val_loss:.4f}")
        
        # Final plot
        self.plot_history()
        
        # Save history
        history_path = self.log_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)


def main():
    """Main training function"""
    # Configuration
    config = {
        'dataset_root': 'sen1floods_dataset_s1',
        'batch_size': 8,
        'num_workers': 0,  # Use 0 on Windows
        'num_epochs': 50,
        'learning_rate': 1e-4,
        'weight_decay': 1e-5,
        'use_amp': True,
        'checkpoint_dir': 'checkpoints',
        'log_dir': 'logs',
    }
    
    print("Configuration:")
    print("-"*70)
    for key, value in config.items():
        print(f"{key}: {value}")
    print("-"*70)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        root_dir=config['dataset_root'],
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        target_size=(512, 512),
        compute_stats=True,
    )
    
    # Create model
    print("\nCreating model...")
    model = ResUNet(in_channels=2, out_channels=1, pretrained=True, return_logits=True)
    model = model.to(device)
    
    # Loss function
    criterion = CombinedLoss(bce_weight=0.5, dice_weight=0.5, use_logits=True)
    
    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        num_epochs=config['num_epochs'],
        use_amp=config['use_amp'],
        checkpoint_dir=config['checkpoint_dir'],
        log_dir=config['log_dir'],
    )
    
    # Train
    trainer.train(scheduler=scheduler)


if __name__ == "__main__":
    main()
