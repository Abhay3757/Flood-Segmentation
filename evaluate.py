"""
Evaluate trained ResUNet model on test set
"""
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
import json

from resunet_model import ResUNet
from dataset import create_dataloaders
from train import MetricsCalculator, DiceLoss, CombinedLoss


def evaluate_model(
    model: nn.Module,
    test_loader,
    criterion,
    device: str = 'cuda',
    save_dir: str = 'evaluation_results'
):
    """
    Evaluate model on test set
    
    Args:
        model: Trained model
        test_loader: Test data loader
        criterion: Loss function
        device: Device to use
        save_dir: Directory to save results
    """
    model.eval()
    metrics_calc = MetricsCalculator()
    
    # Create save directory
    save_path = Path(save_dir)
    save_path.mkdir(exist_ok=True)
    
    # Metrics storage
    test_loss = 0.0
    test_iou = 0.0
    test_f1 = 0.0
    test_accuracy = 0.0
    test_precision = 0.0
    test_recall = 0.0
    
    num_batches = len(test_loader)
    all_ious = []
    all_f1s = []
    
    print("Evaluating on test set...")
    print(f"Total batches: {num_batches}")
    print("=" * 70)
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Testing')
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Convert logits to probabilities
            outputs_probs = torch.sigmoid(outputs)
            
            # Calculate loss
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            
            # Calculate metrics
            iou = metrics_calc.calculate_iou(outputs_probs, labels)
            precision, recall, f1 = metrics_calc.calculate_f1(outputs_probs, labels)
            accuracy = metrics_calc.calculate_accuracy(outputs_probs, labels)
            
            test_iou += iou
            test_f1 += f1
            test_accuracy += accuracy
            test_precision += precision
            test_recall += recall
            
            # Store per-batch metrics
            all_ious.append(iou)
            all_f1s.append(f1)
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'iou': f'{iou:.4f}',
                'f1': f'{f1:.4f}'
            })
    
    # Calculate average metrics
    avg_loss = test_loss / num_batches
    avg_iou = test_iou / num_batches
    avg_f1 = test_f1 / num_batches
    avg_accuracy = test_accuracy / num_batches
    avg_precision = test_precision / num_batches
    avg_recall = test_recall / num_batches
    
    # Calculate std
    std_iou = np.std(all_ious)
    std_f1 = np.std(all_f1s)
    
    print("\n" + "=" * 70)
    print("Test Set Results:")
    print("=" * 70)
    print(f"Loss:      {avg_loss:.4f}")
    print(f"IoU:       {avg_iou:.4f} ± {std_iou:.4f}")
    print(f"F1 Score:  {avg_f1:.4f} ± {std_f1:.4f}")
    print(f"Accuracy:  {avg_accuracy:.4f}")
    print(f"Precision: {avg_precision:.4f}")
    print(f"Recall:    {avg_recall:.4f}")
    print("=" * 70)
    
    # Save results to JSON
    results = {
        'test_loss': float(avg_loss),
        'test_iou': float(avg_iou),
        'test_iou_std': float(std_iou),
        'test_f1': float(avg_f1),
        'test_f1_std': float(std_f1),
        'test_accuracy': float(avg_accuracy),
        'test_precision': float(avg_precision),
        'test_recall': float(avg_recall),
        'num_test_samples': len(test_loader.dataset),
        'num_batches': num_batches
    }
    
    results_file = save_path / 'test_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"\n✓ Results saved to '{results_file}'")
    
    # Plot metrics distribution
    plot_metrics_distribution(all_ious, all_f1s, save_path)
    
    return results


def plot_metrics_distribution(ious, f1s, save_path):
    """Plot distribution of IoU and F1 scores"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # IoU histogram
    axes[0].hist(ious, bins=20, color='blue', alpha=0.7, edgecolor='black')
    axes[0].axvline(np.mean(ious), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(ious):.4f}')
    axes[0].set_xlabel('IoU Score', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('IoU Distribution on Test Set', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # F1 histogram
    axes[1].hist(f1s, bins=20, color='green', alpha=0.7, edgecolor='black')
    axes[1].axvline(np.mean(f1s), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(f1s):.4f}')
    axes[1].set_xlabel('F1 Score', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('F1 Score Distribution on Test Set', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_file = save_path / 'metrics_distribution.png'
    plt.savefig(save_file, dpi=300, bbox_inches='tight')
    print(f"✓ Metrics distribution plot saved to '{save_file}'")
    plt.close()


def main():
    # Configuration
    config = {
        'dataset_root': 'sen1floods_dataset_s1',
        'batch_size': 8,
        'num_workers': 0,
        'checkpoint_path': 'checkpoints/best_model.pth',
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': 'evaluation_results'
    }
    
    print("Test Set Evaluation")
    print("=" * 70)
    print(f"Device: {config['device']}")
    print(f"Checkpoint: {config['checkpoint_path']}")
    print("=" * 70)
    
    # Check if checkpoint exists
    checkpoint_path = Path(config['checkpoint_path'])
    if not checkpoint_path.exists():
        print(f"\n❌ Error: Checkpoint not found at '{checkpoint_path}'")
        print("Please ensure you have a trained model checkpoint.")
        return
    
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
    
    # Loss function
    criterion = CombinedLoss(bce_weight=0.5, dice_weight=0.5, use_logits=True)
    
    # Evaluate
    results = evaluate_model(
        model=model,
        test_loader=test_loader,
        criterion=criterion,
        device=config['device'],
        save_dir=config['save_dir']
    )
    
    print("\n✓ Evaluation complete!")


if __name__ == '__main__':
    main()
