"""
SEN1Floods11 Data Preprocessing Pipeline
Implements Lee filter, normalization, augmentation for SAR flood segmentation
"""

import numpy as np
import rasterio
from scipy.ndimage import uniform_filter
from scipy.ndimage import generic_filter
import cv2
from pathlib import Path
from typing import Tuple, Optional, List
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch


class LeeFilter:
    """
    Lee speckle filter for SAR imagery
    Reduces multiplicative noise while preserving edges
    """
    
    def __init__(self, window_size: int = 7):
        """
        Args:
            window_size: Size of the filter window (default 7x7)
        """
        self.window_size = window_size
        
    def apply(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Lee filter to SAR image
        
        Args:
            image: Input SAR image (H, W) or (H, W, C)
            
        Returns:
            Filtered image with same shape as input
        """
        if image.ndim == 2:
            return self._filter_single_channel(image)
        elif image.ndim == 3:
            # Apply to each channel separately
            filtered = np.zeros_like(image)
            for i in range(image.shape[2]):
                filtered[:, :, i] = self._filter_single_channel(image[:, :, i])
            return filtered
        else:
            raise ValueError(f"Expected 2D or 3D array, got {image.ndim}D")
    
    def _filter_single_channel(self, image: np.ndarray) -> np.ndarray:
        """Apply Lee filter to single channel"""
        # Convert to linear scale (from dB if needed)
        img = image.copy()
        
        # Handle any remaining NaN or inf values
        img = np.nan_to_num(img, nan=-30.0, posinf=0.0, neginf=-30.0)
        
        # Compute local mean
        mean = uniform_filter(img, size=self.window_size)
        
        # Compute local variance
        sqr_mean = uniform_filter(img**2, size=self.window_size)
        variance = sqr_mean - mean**2
        variance = np.maximum(variance, 0)  # Ensure non-negative
        
        # Compute noise variance (using the overall variance)
        overall_variance = np.var(img)
        if np.isnan(overall_variance) or overall_variance == 0:
            overall_variance = 1.0  # Default if variance is invalid
        
        # Lee filter formula
        # W = variance / (variance + overall_variance)
        weights = variance / (variance + overall_variance + 1e-10)
        
        # Filtered image
        filtered = mean + weights * (img - mean)
        
        return filtered


class SARPreprocessor:
    """
    Complete preprocessing pipeline for SEN1Floods11 SAR data
    """
    
    def __init__(
        self,
        lee_window_size: int = 7,
        clip_min: float = -25.0,
        clip_max: float = 0.0,
        target_size: Tuple[int, int] = (512, 512),
        normalize_method: str = 'zscore',  # 'zscore' or 'minmax'
    ):
        """
        Args:
            lee_window_size: Window size for Lee filter
            clip_min: Minimum dB value for clipping
            clip_max: Maximum dB value for clipping
            target_size: Target image size (H, W)
            normalize_method: Normalization method ('zscore' or 'minmax')
        """
        self.lee_filter = LeeFilter(window_size=lee_window_size)
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.target_size = target_size
        self.normalize_method = normalize_method
        
        # Statistics for z-score normalization (computed from training set)
        self.mean = None
        self.std = None
        
    def load_sar_image(self, image_path: str) -> np.ndarray:
        """
        Load SAR image from TIFF file
        
        Args:
            image_path: Path to TIFF file
            
        Returns:
            SAR image with shape (H, W, 2) for VV and VH bands
        """
        with rasterio.open(image_path) as src:
            # Read both bands (VV and VH)
            vv = src.read(1).astype(np.float32)
            vh = src.read(2).astype(np.float32)
            
        # Handle NaN values (replace with a reasonable default like -30 dB)
        vv = np.nan_to_num(vv, nan=-30.0)
        vh = np.nan_to_num(vh, nan=-30.0)
        
        # Stack VV and VH
        image = np.stack([vv, vh], axis=-1)
        
        return image
    
    def load_label(self, label_path: str) -> np.ndarray:
        """
        Load binary flood mask
        
        Args:
            label_path: Path to label TIFF file
            
        Returns:
            Binary mask with shape (H, W)
        """
        with rasterio.open(label_path) as src:
            label = src.read(1).astype(np.float32)
            
        # Ensure binary (0 or 1)
        label = (label > 0).astype(np.float32)
        
        return label
    
    def apply_lee_filter(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Lee filter to reduce speckle noise
        
        Args:
            image: SAR image (H, W, 2)
            
        Returns:
            Filtered image (H, W, 2)
        """
        return self.lee_filter.apply(image)
    
    def clip_and_scale(self, image: np.ndarray) -> np.ndarray:
        """
        Clip to dB range and scale to [0, 1]
        
        Args:
            image: SAR image in dB (H, W, 2)
            
        Returns:
            Scaled image in range [0, 1]
        """
        # Clip to specified range
        clipped = np.clip(image, self.clip_min, self.clip_max)
        
        # Scale to [0, 1]
        scaled = (clipped - self.clip_min) / (self.clip_max - self.clip_min)
        
        return scaled
    
    def resize(self, image: np.ndarray, label: Optional[np.ndarray] = None) -> Tuple:
        """
        Resize image and label to target size
        
        Args:
            image: SAR image (H, W, 2)
            label: Optional label mask (H, W)
            
        Returns:
            Resized image and label (if provided)
        """
        image_resized = cv2.resize(
            image, 
            self.target_size[::-1],  # cv2 uses (W, H)
            interpolation=cv2.INTER_LINEAR
        )
        
        if label is not None:
            label_resized = cv2.resize(
                label,
                self.target_size[::-1],
                interpolation=cv2.INTER_NEAREST  # Use nearest for labels
            )
            return image_resized, label_resized
        
        return image_resized, None
    
    def normalize_zscore(self, image: np.ndarray) -> np.ndarray:
        """
        Apply z-score normalization
        
        Args:
            image: SAR image (H, W, 2)
            
        Returns:
            Normalized image
        """
        if self.mean is None or self.std is None:
            # Compute statistics if not provided
            self.mean = np.mean(image, axis=(0, 1), keepdims=True)
            self.std = np.std(image, axis=(0, 1), keepdims=True) + 1e-8
        
        normalized = (image - self.mean) / self.std
        
        return normalized
    
    def normalize_minmax(self, image: np.ndarray) -> np.ndarray:
        """
        Min-max normalization (already done in clip_and_scale)
        
        Args:
            image: SAR image (H, W, 2)
            
        Returns:
            Normalized image
        """
        return image
    
    def compute_statistics(self, image_paths: List[str], sample_size: int = 100):
        """
        Compute mean and std from training set for z-score normalization
        
        Args:
            image_paths: List of training image paths
            sample_size: Number of images to sample for statistics
        """
        all_pixels = []
        
        sample_paths = image_paths[:sample_size] if len(image_paths) > sample_size else image_paths
        
        print(f"Computing statistics from {len(sample_paths)} images...")
        
        for img_path in sample_paths:
            # Load and preprocess up to scaling
            img = self.load_sar_image(img_path)
            img = self.apply_lee_filter(img)
            img = self.clip_and_scale(img)
            
            # Collect pixels
            all_pixels.append(img.reshape(-1, 2))
        
        # Concatenate all pixels
        all_pixels = np.concatenate(all_pixels, axis=0)
        
        # Compute statistics
        self.mean = np.mean(all_pixels, axis=0).reshape(1, 1, 2)
        self.std = np.std(all_pixels, axis=0).reshape(1, 1, 2)
        
        print(f"Mean: {self.mean.flatten()}")
        print(f"Std: {self.std.flatten()}")
    
    def preprocess(
        self, 
        image_path: str, 
        label_path: Optional[str] = None,
        apply_augmentation: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Complete preprocessing pipeline
        
        Args:
            image_path: Path to SAR image
            label_path: Optional path to label
            apply_augmentation: Whether to apply augmentations
            
        Returns:
            Preprocessed image and label (if provided)
        """
        # Load image
        image = self.load_sar_image(image_path)
        
        # Load label if provided
        label = None
        if label_path is not None:
            label = self.load_label(label_path)
        
        # Apply Lee filter
        image = self.apply_lee_filter(image)
        
        # Clip and scale to [0, 1]
        image = self.clip_and_scale(image)
        
        # Resize
        image, label = self.resize(image, label)
        
        # Apply normalization
        if self.normalize_method == 'zscore':
            image = self.normalize_zscore(image)
        elif self.normalize_method == 'minmax':
            image = self.normalize_minmax(image)
        
        return image, label


class AugmentationPipeline:
    """
    Data augmentation for SAR flood segmentation
    """
    
    def __init__(
        self,
        rotation_limit: int = 20,
        flip_prob: float = 0.5,
        noise_std: float = 0.01,
    ):
        """
        Args:
            rotation_limit: Maximum rotation angle in degrees
            flip_prob: Probability of flipping
            noise_std: Standard deviation of Gaussian noise
        """
        self.rotation_limit = rotation_limit
        self.flip_prob = flip_prob
        self.noise_std = noise_std
        
        # Define augmentation pipeline using albumentations
        self.transform = A.Compose([
            # Geometric transformations
            A.HorizontalFlip(p=flip_prob),
            A.VerticalFlip(p=flip_prob),
            A.Rotate(
                limit=rotation_limit,
                interpolation=cv2.INTER_LINEAR,
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.7
            ),
            
            # Add Gaussian noise
            A.GaussNoise(p=0.3),
            
            # Optional: additional transformations using Affine
            A.Affine(
                translate_percent={'x': (-0.05, 0.05), 'y': (-0.05, 0.05)},
                scale=(0.9, 1.1),
                rotate=0,
                interpolation=cv2.INTER_LINEAR,
                p=0.3
            ),
        ])
    
    def __call__(
        self, 
        image: np.ndarray, 
        mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Apply augmentations
        
        Args:
            image: SAR image (H, W, 2)
            mask: Optional label mask (H, W)
            
        Returns:
            Augmented image and mask
        """
        if mask is not None:
            # Ensure mask is 2D
            if mask.ndim == 3:
                mask = mask.squeeze()
            
            augmented = self.transform(image=image, mask=mask)
            return augmented['image'], augmented['mask']
        else:
            augmented = self.transform(image=image)
            return augmented['image'], None


def create_preprocessing_pipeline(
    dataset_root: str,
    output_dir: str,
    compute_stats: bool = True,
    target_size: Tuple[int, int] = (512, 512),
):
    """
    Create and configure preprocessing pipeline
    
    Args:
        dataset_root: Root directory of dataset
        output_dir: Output directory for preprocessed data
        compute_stats: Whether to compute statistics from training set
        target_size: Target image size
        
    Returns:
        Configured preprocessor and augmentation pipeline
    """
    # Initialize preprocessor
    preprocessor = SARPreprocessor(
        lee_window_size=7,
        clip_min=-25.0,
        clip_max=0.0,
        target_size=target_size,
        normalize_method='zscore'
    )
    
    # Compute statistics if needed
    if compute_stats:
        image_dir = Path(dataset_root) / 'images'
        image_paths = sorted(list(image_dir.glob('*_S1Hand.tif')))
        preprocessor.compute_statistics(image_paths, sample_size=100)
    
    # Initialize augmentation pipeline
    augmentor = AugmentationPipeline(
        rotation_limit=20,
        flip_prob=0.5,
        noise_std=0.01
    )
    
    return preprocessor, augmentor


if __name__ == "__main__":
    # Example usage
    import matplotlib.pyplot as plt
    
    # Setup paths
    dataset_root = "sen1floods_dataset_s1"
    
    # Create preprocessing pipeline
    preprocessor, augmentor = create_preprocessing_pipeline(
        dataset_root=dataset_root,
        output_dir="preprocessed_data",
        compute_stats=True,
        target_size=(512, 512)
    )
    
    # Test on one image
    image_path = Path(dataset_root) / "images" / "Bolivia_103757_S1Hand.tif"
    label_path = Path(dataset_root) / "labels" / "Bolivia_103757_LabelHand.tif"
    
    # Preprocess
    image, label = preprocessor.preprocess(str(image_path), str(label_path))
    
    print(f"Preprocessed image shape: {image.shape}")
    print(f"Preprocessed label shape: {label.shape}")
    print(f"Image range: [{image.min():.3f}, {image.max():.3f}]")
    
    # Apply augmentation
    aug_image, aug_label = augmentor(image, label)
    
    print(f"Augmented image shape: {aug_image.shape}")
    print(f"Augmented label shape: {aug_label.shape}")
    
    # Visualize
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original
    axes[0, 0].imshow(image[:, :, 0], cmap='gray')
    axes[0, 0].set_title('VV Band (Preprocessed)')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(image[:, :, 1], cmap='gray')
    axes[0, 1].set_title('VH Band (Preprocessed)')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(label, cmap='Blues')
    axes[0, 2].set_title('Flood Mask')
    axes[0, 2].axis('off')
    
    # Augmented
    axes[1, 0].imshow(aug_image[:, :, 0], cmap='gray')
    axes[1, 0].set_title('VV Band (Augmented)')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(aug_image[:, :, 1], cmap='gray')
    axes[1, 1].set_title('VH Band (Augmented)')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(aug_label, cmap='Blues')
    axes[1, 2].set_title('Flood Mask (Augmented)')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('preprocessing_example.png', dpi=150, bbox_inches='tight')
    print("\nVisualization saved to 'preprocessing_example.png'")
