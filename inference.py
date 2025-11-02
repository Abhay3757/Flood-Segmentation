"""
Inference script for flood segmentation on new SAR images
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import json
import rasterio

from resunet_model import ResUNet
from preprocessing import SARPreprocessor


class FloodSegmentationInference:
    """
    Inference class for flood segmentation from SAR imagery
    """
    def __init__(
        self,
        checkpoint_path: str,
        stats_path: str = 'dataset_stats.json',
        device: str = None,
        threshold: float = 0.5
    ):
        """
        Initialize inference pipeline
        
        Args:
            checkpoint_path: Path to trained model checkpoint
            stats_path: Path to dataset statistics JSON
            device: Device to use ('cuda' or 'cpu')
            threshold: Threshold for binary segmentation
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.stats_path = Path(stats_path)
        self.threshold = threshold
        
        # Set device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        print(f"Using device: {self.device}")
        
        # Load statistics
        self._load_statistics()
        
        # Create preprocessor
        self.preprocessor = SARPreprocessor(
            target_size=(512, 512),
            mean=self.mean,
            std=self.std
        )
        
        # Load model
        self._load_model()
        
        print("✓ Inference pipeline ready!")
    
    def _load_statistics(self):
        """Load dataset statistics"""
        if not self.stats_path.exists():
            print(f"Warning: Statistics file not found at '{self.stats_path}'")
            print("Using default statistics...")
            self.mean = np.array([0.637, 0.342])
            self.std = np.array([0.186, 0.145])
        else:
            with open(self.stats_path, 'r') as f:
                stats = json.load(f)
            self.mean = np.array(stats['mean'])
            self.std = np.array(stats['std'])
            print(f"✓ Loaded statistics from '{self.stats_path}'")
    
    def _load_model(self):
        """Load trained model"""
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at '{self.checkpoint_path}'")
        
        # Create model
        self.model = ResUNet(
            in_channels=2,
            out_channels=1,
            pretrained=False,
            return_logits=True
        )
        
        # Load checkpoint
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"✓ Loaded model from epoch {checkpoint['epoch']}")
        print(f"✓ Model validation IoU: {checkpoint['metrics']['iou']:.4f}")
    
    def preprocess_image(self, vv_path: str, vh_path: str):
        """
        Preprocess SAR image pair
        
        Args:
            vv_path: Path to VV band TIFF
            vh_path: Path to VH band TIFF
        
        Returns:
            Preprocessed tensor of shape (1, 2, H, W)
        """
        # Load and preprocess
        image = self.preprocessor.load_and_preprocess(vv_path, vh_path)
        
        # Convert to tensor and add batch dimension
        tensor = torch.from_numpy(image).float()
        tensor = tensor.unsqueeze(0)  # Add batch dimension
        
        return tensor
    
    def predict(self, vv_path: str, vh_path: str, return_probability: bool = False):
        """
        Predict flood segmentation for SAR image pair
        
        Args:
            vv_path: Path to VV band TIFF
            vh_path: Path to VH band TIFF
            return_probability: If True, return probability map; else binary mask
        
        Returns:
            Segmentation mask (H, W) as numpy array
        """
        # Preprocess
        tensor = self.preprocess_image(vv_path, vh_path)
        tensor = tensor.to(self.device)
        
        # Inference
        with torch.no_grad():
            output = self.model(tensor)
            prob = torch.sigmoid(output)
        
        # Convert to numpy
        prob_map = prob.squeeze().cpu().numpy()
        
        if return_probability:
            return prob_map
        else:
            # Apply threshold
            binary_mask = (prob_map > self.threshold).astype(np.uint8)
            return binary_mask
    
    def predict_and_visualize(
        self,
        vv_path: str,
        vh_path: str,
        save_path: str = None,
        show: bool = True
    ):
        """
        Predict and visualize results
        
        Args:
            vv_path: Path to VV band TIFF
            vh_path: Path to VH band TIFF
            save_path: Path to save visualization (optional)
            show: Whether to display the plot
        """
        # Load raw images for visualization
        with rasterio.open(vv_path) as src:
            vv_raw = src.read(1)
        with rasterio.open(vh_path) as src:
            vh_raw = src.read(1)
        
        # Get predictions
        prob_map = self.predict(vv_path, vh_path, return_probability=True)
        binary_mask = (prob_map > self.threshold).astype(np.uint8)
        
        # Normalize raw images for visualization
        vv_vis = np.clip(vv_raw, -25, 0)
        vv_vis = (vv_vis + 25) / 25  # Scale to [0, 1]
        
        vh_vis = np.clip(vh_raw, -25, 0)
        vh_vis = (vh_vis + 25) / 25  # Scale to [0, 1]
        
        # Create figure
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # VV channel
        axes[0, 0].imshow(vv_vis, cmap='gray')
        axes[0, 0].set_title('VV Channel (SAR)', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        # VH channel
        axes[0, 1].imshow(vh_vis, cmap='gray')
        axes[0, 1].set_title('VH Channel (SAR)', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        
        # RGB composite
        rgb = np.stack([vv_vis, vh_vis, vv_vis], axis=-1)
        axes[0, 2].imshow(rgb)
        axes[0, 2].set_title('RGB Composite', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')
        
        # Probability map
        im1 = axes[1, 0].imshow(prob_map, cmap='Blues', vmin=0, vmax=1)
        axes[1, 0].set_title('Flood Probability', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        plt.colorbar(im1, ax=axes[1, 0], fraction=0.046)
        
        # Binary mask
        axes[1, 1].imshow(binary_mask, cmap='Blues', vmin=0, vmax=1)
        axes[1, 1].set_title(f'Flood Mask (threshold={self.threshold})', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')
        
        # Overlay on RGB
        overlay = rgb.copy()
        flood_pixels = binary_mask > 0
        overlay[flood_pixels] = [0, 0.5, 1]  # Blue overlay for flood
        blended = 0.6 * overlay + 0.4 * rgb
        
        axes[1, 2].imshow(blended)
        axes[1, 2].set_title('Flood Overlay', fontsize=12, fontweight='bold')
        axes[1, 2].axis('off')
        
        # Calculate flood statistics
        total_pixels = binary_mask.size
        flood_pixels_count = binary_mask.sum()
        flood_percentage = (flood_pixels_count / total_pixels) * 100
        
        plt.suptitle(
            f'Flood Segmentation Result\nFlooded Area: {flood_percentage:.2f}% ({flood_pixels_count:,} pixels)',
            fontsize=14,
            fontweight='bold',
            y=0.98
        )
        
        plt.tight_layout()
        
        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            print(f"✓ Visualization saved to '{save_path}'")
        
        # Show if requested
        if show:
            plt.show()
        else:
            plt.close()
        
        return {
            'flood_percentage': flood_percentage,
            'flood_pixels': int(flood_pixels_count),
            'total_pixels': int(total_pixels)
        }
    
    def save_prediction(self, vv_path: str, vh_path: str, output_path: str):
        """
        Save prediction as GeoTIFF with same georeferencing as input
        
        Args:
            vv_path: Path to VV band TIFF
            vh_path: Path to VH band TIFF
            output_path: Path to save output GeoTIFF
        """
        # Get prediction
        binary_mask = self.predict(vv_path, vh_path, return_probability=False)
        
        # Read metadata from input
        with rasterio.open(vv_path) as src:
            meta = src.meta.copy()
        
        # Update metadata for single band output
        meta.update({
            'count': 1,
            'dtype': 'uint8'
        })
        
        # Write output
        with rasterio.open(output_path, 'w', **meta) as dst:
            dst.write(binary_mask.astype(np.uint8), 1)
        
        print(f"✓ Prediction saved to '{output_path}'")


def main():
    parser = argparse.ArgumentParser(description='Flood Segmentation Inference')
    parser.add_argument('--vv', type=str, required=True, help='Path to VV band TIFF')
    parser.add_argument('--vh', type=str, required=True, help='Path to VH band TIFF')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--output', type=str, help='Path to save output GeoTIFF')
    parser.add_argument('--visualize', type=str, help='Path to save visualization')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Threshold for binary segmentation')
    parser.add_argument('--no-display', action='store_true',
                        help='Do not display visualization')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("Flood Segmentation Inference")
    print("=" * 70)
    
    # Create inference pipeline
    inference = FloodSegmentationInference(
        checkpoint_path=args.checkpoint,
        threshold=args.threshold
    )
    
    print("\nProcessing image...")
    print(f"VV: {args.vv}")
    print(f"VH: {args.vh}")
    
    # Run prediction with visualization
    stats = inference.predict_and_visualize(
        vv_path=args.vv,
        vh_path=args.vh,
        save_path=args.visualize,
        show=not args.no_display
    )
    
    print("\nResults:")
    print(f"  Flooded area: {stats['flood_percentage']:.2f}%")
    print(f"  Flood pixels: {stats['flood_pixels']:,}")
    print(f"  Total pixels: {stats['total_pixels']:,}")
    
    # Save output GeoTIFF if requested
    if args.output:
        inference.save_prediction(args.vv, args.vh, args.output)
    
    print("\n✓ Inference complete!")


if __name__ == '__main__':
    main()
