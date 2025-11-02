"""
Visualize model predictions on test samples
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import random

from resunet_model import ResUNet
from dataset import create_dataloaders


def visualize_predictions(
    model: nn.Module,
    test_loader,
    device: str = 'cuda',
    num_samples: int = 10,
    save_dir: str = 'visualizations',
    threshold: float = 0.5
):
    """
    Visualize model predictions on test samples
    
    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device to use
        num_samples: Number of samples to visualize
        save_dir: Directory to save visualizations
        threshold: Threshold for binary segmentation
    """
    model.eval()
    
    # Create save directory
    save_path = Path(save_dir)
    save_path.mkdir(exist_ok=True)
    
    print(f"Generating {num_samples} visualization samples...")
    print("=" * 70)
    
    # Collect random samples
    all_images = []
    all_labels = []
    all_preds = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Processing'):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Convert logits to probabilities
            outputs_probs = torch.sigmoid(outputs)
            
            # Store results
            all_images.extend(images.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(outputs_probs.cpu().numpy())
    
    # Select random indices
    num_available = len(all_images)
    if num_samples > num_available:
        print(f"Warning: Requested {num_samples} samples but only {num_available} available")
        num_samples = num_available
    
    indices = random.sample(range(num_available), num_samples)
    
    print(f"\nCreating visualizations for {num_samples} samples...")
    
    # Create individual visualizations
    for i, idx in enumerate(tqdm(indices, desc='Visualizing')):
        image = all_images[idx]
        label = all_labels[idx]
        pred = all_preds[idx]
        
        # Create figure
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # VV channel (first channel)
        vv = image[0]
        axes[0, 0].imshow(vv, cmap='gray')
        axes[0, 0].set_title('VV Channel (SAR)', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        # VH channel (second channel)
        vh = image[1]
        axes[0, 1].imshow(vh, cmap='gray')
        axes[0, 1].set_title('VH Channel (SAR)', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        
        # RGB composite (VV=R, VH=G, VV=B for visualization)
        rgb = np.stack([vv, vh, vv], axis=-1)
        rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)  # Normalize
        axes[0, 2].imshow(rgb)
        axes[0, 2].set_title('RGB Composite', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')
        
        # Ground truth
        gt = label.squeeze() if label.ndim == 3 else label
        axes[1, 0].imshow(gt, cmap='Blues', vmin=0, vmax=1)
        axes[1, 0].set_title('Ground Truth', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        
        # Prediction (probability map)
        pred_map = pred.squeeze() if pred.ndim == 3 else pred
        axes[1, 1].imshow(pred_map, cmap='Blues', vmin=0, vmax=1)
        axes[1, 1].set_title(f'Prediction (Probability)', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')
        
        # Binary prediction
        pred_binary = (pred_map > threshold).astype(np.float32)
        axes[1, 2].imshow(pred_binary, cmap='Blues', vmin=0, vmax=1)
        axes[1, 2].set_title(f'Binary Prediction (>{threshold})', fontsize=12, fontweight='bold')
        axes[1, 2].axis('off')
        
        # Calculate IoU for this sample
        intersection = np.logical_and(gt > 0.5, pred_binary > 0.5).sum()
        union = np.logical_or(gt > 0.5, pred_binary > 0.5).sum()
        iou = intersection / (union + 1e-8)
        
        plt.suptitle(f'Sample {i+1}/{num_samples} - IoU: {iou:.4f}', 
                     fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        # Save figure
        save_file = save_path / f'prediction_sample_{i+1:03d}.png'
        plt.savefig(save_file, dpi=200, bbox_inches='tight')
        plt.close()
    
    print(f"\n✓ Visualizations saved to '{save_path}/'")
    
    # Create comparison grid
    create_comparison_grid(all_images, all_labels, all_preds, indices, save_path, threshold)


def create_comparison_grid(images, labels, preds, indices, save_path, threshold=0.5):
    """Create a grid comparison of multiple samples"""
    num_samples = min(len(indices), 12)  # Max 12 samples in grid
    selected_indices = indices[:num_samples]
    
    # Calculate grid size
    cols = 4
    rows = (num_samples + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4*rows))
    
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for i, idx in enumerate(selected_indices):
        row = i // cols
        col = i % cols
        
        # Create RGB overlay
        image = images[idx]
        label = labels[idx].squeeze() if labels[idx].ndim == 3 else labels[idx]
        pred = preds[idx].squeeze() if preds[idx].ndim == 3 else preds[idx]
        pred_binary = (pred > threshold).astype(np.float32)
        
        # Use VV channel as base
        vv = image[0]
        base = (vv - vv.min()) / (vv.max() - vv.min() + 1e-8)
        
        # Create RGB image with overlays
        rgb = np.stack([base, base, base], axis=-1)
        
        # Overlay: Red = GT, Green = Correct, Blue = False Positive, Yellow = False Negative
        tp = np.logical_and(label > 0.5, pred_binary > 0.5)  # True Positive
        fp = np.logical_and(label <= 0.5, pred_binary > 0.5)  # False Positive
        fn = np.logical_and(label > 0.5, pred_binary <= 0.5)  # False Negative
        
        overlay = rgb.copy()
        overlay[tp] = [0, 1, 0]  # Green for correct
        overlay[fp] = [0, 0, 1]  # Blue for false positive
        overlay[fn] = [1, 1, 0]  # Yellow for false negative
        
        # Blend
        alpha = 0.5
        blended = alpha * overlay + (1 - alpha) * rgb
        
        axes[row, col].imshow(blended)
        
        # Calculate IoU
        intersection = np.logical_and(label > 0.5, pred_binary > 0.5).sum()
        union = np.logical_or(label > 0.5, pred_binary > 0.5).sum()
        iou = intersection / (union + 1e-8)
        
        axes[row, col].set_title(f'Sample {i+1} (IoU: {iou:.3f})', fontsize=10)
        axes[row, col].axis('off')
    
    # Hide empty subplots
    for i in range(num_samples, rows * cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', label='True Positive'),
        Patch(facecolor='blue', label='False Positive'),
        Patch(facecolor='yellow', label='False Negative')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, fontsize=12)
    
    plt.suptitle('Prediction Comparison Grid', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    # Save grid
    grid_file = save_path / 'comparison_grid.png'
    plt.savefig(grid_file, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Comparison grid saved to '{grid_file}'")


def main():
    # Configuration
    config = {
        'dataset_root': 'sen1floods_dataset_s1',
        'batch_size': 8,
        'num_workers': 0,
        'checkpoint_path': 'checkpoints/best_model.pth',
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': 'visualizations',
        'num_samples': 15,
        'threshold': 0.5
    }
    
    print("Prediction Visualization")
    print("=" * 70)
    print(f"Device: {config['device']}")
    print(f"Checkpoint: {config['checkpoint_path']}")
    print(f"Number of samples: {config['num_samples']}")
    print("=" * 70)
    
    # Check if checkpoint exists
    checkpoint_path = Path(config['checkpoint_path'])
    if not checkpoint_path.exists():
        print(f"\n❌ Error: Checkpoint not found at '{checkpoint_path}'")
        print("Please ensure you have a trained model checkpoint.")
        return
    
    # Set random seed for reproducibility
    random.seed(42)
    torch.manual_seed(42)
    
    # Create dataloaders
    print("\nLoading test data...")
    _, _, test_loader = create_dataloaders(
        root_dir=config['dataset_root'],
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        compute_stats=False  # Use existing stats
    )
    
    print(f"Test set size: {len(test_loader.dataset)} images")
    
    # Create model
    print("\nLoading model...")
    model = ResUNet(in_channels=2, out_channels=1, pretrained=False, return_logits=True)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=config['device'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(config['device'])
    
    print(f"✓ Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"✓ Best validation IoU: {checkpoint['metrics']['iou']:.4f}")
    
    # Visualize
    visualize_predictions(
        model=model,
        test_loader=test_loader,
        device=config['device'],
        num_samples=config['num_samples'],
        save_dir=config['save_dir'],
        threshold=config['threshold']
    )
    
    print("\n✓ Visualization complete!")


if __name__ == '__main__':
    main()
