"""
Demo inference on a sample image from the dataset
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import rasterio

from resunet_model import ResUNet
from preprocessing import SARPreprocessor
import json


def run_inference_demo():
    """Run inference on a sample image from the dataset"""
    
    # Configuration
    image_path = 'sen1floods_dataset_s1/images/Bolivia_23014_S1Hand.tif'
    label_path = 'sen1floods_dataset_s1/labels/Bolivia_23014_LabelHand.tif'
    checkpoint_path = 'checkpoints/best_model.pth'
    stats_path = 'sen1floods_dataset_s1/dataset_stats.json'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    threshold = 0.5
    
    print("=" * 70)
    print("Flood Segmentation Inference Demo")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Image: {image_path}")
    print(f"Checkpoint: {checkpoint_path}")
    print("=" * 70)
    
    # Load statistics
    with open(stats_path, 'r') as f:
        stats = json.load(f)
    mean = np.array(stats['mean']).flatten()
    std = np.array(stats['std']).flatten()
    
    # Create preprocessor
    preprocessor = SARPreprocessor(target_size=(512, 512))
    preprocessor.mean = mean
    preprocessor.std = std
    
    # Load and preprocess image
    print("\nLoading and preprocessing image...")
    with rasterio.open(image_path) as src:
        vv = src.read(1)  # VV band
        vh = src.read(2)  # VH band
    
    # Handle NaN values
    vv = np.nan_to_num(vv, nan=0.0, posinf=0.0, neginf=-25.0)
    vh = np.nan_to_num(vh, nan=0.0, posinf=0.0, neginf=-25.0)
    
    print(f"Original VV range: [{vv.min():.2f}, {vv.max():.2f}] dB")
    print(f"Original VH range: [{vh.min():.2f}, {vh.max():.2f}] dB")
    
    # Apply Lee filter
    vv_filtered = preprocessor.apply_lee_filter(vv)
    vh_filtered = preprocessor.apply_lee_filter(vh)
    
    # Clip and scale
    vv_scaled = preprocessor.clip_and_scale(vv_filtered)
    vh_scaled = preprocessor.clip_and_scale(vh_filtered)
    
    # Stack channels
    image = np.stack([vv_scaled, vh_scaled], axis=0)
    
    # Resize if needed
    if image.shape[1:] != (512, 512):
        image = preprocessor.resize(image, (512, 512))
    
    # Normalize with correct shape
    for i in range(2):
        image[i] = (image[i] - mean[i]) / std[i]
    
    # Convert to tensor
    tensor = torch.from_numpy(image).float().unsqueeze(0)
    
    print(f"Preprocessed shape: {tensor.shape}")
    
    # Load model
    print("\nLoading model...")
    model = ResUNet(in_channels=2, out_channels=1, pretrained=False, return_logits=True)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✓ Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"✓ Model validation IoU: {checkpoint['metrics']['iou']:.4f}")
    
    # Run inference
    print("\nRunning inference...")
    tensor = tensor.to(device)
    
    with torch.no_grad():
        output = model(tensor)
        prob = torch.sigmoid(output)
    
    # Convert to numpy
    prob_map = prob.squeeze().cpu().numpy()
    binary_mask = (prob_map > threshold).astype(np.uint8)
    
    # Load ground truth if available
    has_label = Path(label_path).exists()
    if has_label:
        with rasterio.open(label_path) as src:
            ground_truth = src.read(1)
        
        # Calculate metrics
        intersection = np.logical_and(ground_truth > 0, binary_mask > 0).sum()
        union = np.logical_or(ground_truth > 0, binary_mask > 0).sum()
        iou = intersection / (union + 1e-8)
        
        tp = np.logical_and(ground_truth > 0, binary_mask > 0).sum()
        fp = np.logical_and(ground_truth == 0, binary_mask > 0).sum()
        fn = np.logical_and(ground_truth > 0, binary_mask == 0).sum()
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        print(f"\nMetrics:")
        print(f"  IoU:       {iou:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
    
    # Calculate flood statistics
    total_pixels = binary_mask.size
    flood_pixels = binary_mask.sum()
    flood_percentage = (flood_pixels / total_pixels) * 100
    
    print(f"\nFlood Statistics:")
    print(f"  Flooded area: {flood_percentage:.2f}%")
    print(f"  Flood pixels: {flood_pixels:,}")
    print(f"  Total pixels: {total_pixels:,}")
    
    # Visualize
    print("\nGenerating visualization...")
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # VV channel
    vv_vis = np.clip(vv, -25, 0)
    vv_vis = (vv_vis + 25) / 25
    axes[0, 0].imshow(vv_vis, cmap='gray')
    axes[0, 0].set_title('VV Channel (SAR)', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # VH channel
    vh_vis = np.clip(vh, -25, 0)
    vh_vis = (vh_vis + 25) / 25
    axes[0, 1].imshow(vh_vis, cmap='gray')
    axes[0, 1].set_title('VH Channel (SAR)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    # RGB composite
    rgb = np.stack([vv_vis, vh_vis, vv_vis], axis=-1)
    axes[0, 2].imshow(rgb)
    axes[0, 2].set_title('RGB Composite', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    # Ground truth or probability
    if has_label:
        axes[1, 0].imshow(ground_truth, cmap='Blues', vmin=0, vmax=1)
        axes[1, 0].set_title('Ground Truth', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
    else:
        axes[1, 0].axis('off')
    
    # Probability map
    im = axes[1, 1].imshow(prob_map, cmap='Blues', vmin=0, vmax=1)
    axes[1, 1].set_title('Flood Probability', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    plt.colorbar(im, ax=axes[1, 1], fraction=0.046)
    
    # Binary mask overlay
    overlay = rgb.copy()
    flood_pixels_mask = binary_mask > 0
    overlay[flood_pixels_mask] = [0, 0.5, 1]  # Blue
    blended = 0.6 * overlay + 0.4 * rgb
    
    axes[1, 2].imshow(blended)
    axes[1, 2].set_title(f'Flood Overlay (threshold={threshold})', fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    
    # Title with metrics
    if has_label:
        title = f'Flood Segmentation Result\nIoU: {iou:.4f} | F1: {f1:.4f} | Flooded: {flood_percentage:.2f}%'
    else:
        title = f'Flood Segmentation Result\nFlooded Area: {flood_percentage:.2f}%'
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    # Save
    output_path = 'inference_demo_result.png'
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f"\n✓ Visualization saved to '{output_path}'")
    
    plt.show()
    
    print("\n✓ Inference complete!")


if __name__ == '__main__':
    run_inference_demo()
