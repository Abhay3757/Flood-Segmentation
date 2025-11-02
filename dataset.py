"""
PyTorch Dataset for SEN1Floods11
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional, Dict
import json

from preprocessing import SARPreprocessor, AugmentationPipeline


class SEN1FloodsDataset(Dataset):
    """
    PyTorch Dataset for SEN1Floods11 flood segmentation
    """
    
    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        preprocessor: Optional[SARPreprocessor] = None,
        augmentor: Optional[AugmentationPipeline] = None,
        transform: Optional[callable] = None,
    ):
        """
        Args:
            root_dir: Root directory containing 'images' and 'labels' folders
            split: Dataset split ('train', 'val', 'test')
            preprocessor: SARPreprocessor instance
            augmentor: AugmentationPipeline instance (applied only for training)
            transform: Additional transforms to apply
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.preprocessor = preprocessor
        self.augmentor = augmentor if split == 'train' else None
        self.transform = transform
        
        # Get image and label paths
        self.image_dir = self.root_dir / 'images'
        self.label_dir = self.root_dir / 'labels'
        
        # Get all image files
        self.image_paths = sorted(list(self.image_dir.glob('*_S1Hand.tif')))
        
        # Filter based on split (you can customize this based on your split strategy)
        self.image_paths = self._get_split_files()
        
        print(f"Loaded {len(self.image_paths)} images for {split} split")
    
    def _get_split_files(self) -> List[Path]:
        """
        Get files for specific split
        You can customize this based on your split strategy
        """
        all_images = sorted(list(self.image_dir.glob('*_S1Hand.tif')))
        
        # Simple split: 70% train, 15% val, 15% test
        n_total = len(all_images)
        n_train = int(0.7 * n_total)
        n_val = int(0.15 * n_total)
        
        if self.split == 'train':
            return all_images[:n_train]
        elif self.split == 'val':
            return all_images[n_train:n_train + n_val]
        elif self.split == 'test':
            return all_images[n_train + n_val:]
        else:
            raise ValueError(f"Unknown split: {self.split}")
    
    def _get_label_path(self, image_path: Path) -> Path:
        """Get corresponding label path for an image"""
        # Replace S1Hand with LabelHand
        label_name = image_path.name.replace('_S1Hand.tif', '_LabelHand.tif')
        return self.label_dir / label_name
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a sample from the dataset
        
        Returns:
            image: Tensor of shape (2, H, W) - VV and VH bands
            label: Tensor of shape (H, W) - binary flood mask
        """
        # Get paths
        image_path = self.image_paths[idx]
        label_path = self._get_label_path(image_path)
        
        # Preprocess
        if self.preprocessor is not None:
            image, label = self.preprocessor.preprocess(
                str(image_path),
                str(label_path)
            )
        else:
            # Load without preprocessing
            image = self.preprocessor.load_sar_image(str(image_path))
            label = self.preprocessor.load_label(str(label_path))
        
        # Apply augmentation (only for training)
        if self.augmentor is not None:
            image, label = self.augmentor(image, label)
        
        # Convert to torch tensors
        # Image: (H, W, C) -> (C, H, W)
        image = torch.from_numpy(image).permute(2, 0, 1).float()
        
        # Label: (H, W) -> (H, W)
        label = torch.from_numpy(label).float()
        
        # Apply additional transforms if provided
        if self.transform is not None:
            image = self.transform(image)
        
        return image, label
    
    def get_sample_info(self, idx: int) -> Dict[str, str]:
        """Get information about a sample"""
        image_path = self.image_paths[idx]
        label_path = self._get_label_path(image_path)
        
        return {
            'image_path': str(image_path),
            'label_path': str(label_path),
            'filename': image_path.name,
        }


def create_dataloaders(
    root_dir: str,
    batch_size: int = 8,
    num_workers: int = 4,
    target_size: Tuple[int, int] = (512, 512),
    compute_stats: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, val, and test dataloaders
    
    Args:
        root_dir: Root directory of dataset
        batch_size: Batch size
        num_workers: Number of worker processes
        target_size: Target image size
        compute_stats: Whether to compute statistics from training set
        
    Returns:
        train_loader, val_loader, test_loader
    """
    # Create preprocessor
    preprocessor = SARPreprocessor(
        lee_window_size=7,
        clip_min=-25.0,
        clip_max=0.0,
        target_size=target_size,
        normalize_method='zscore'
    )
    
    # Compute statistics from training images
    if compute_stats:
        print("Computing dataset statistics...")
        image_dir = Path(root_dir) / 'images'
        all_images = sorted(list(image_dir.glob('*_S1Hand.tif')))
        n_train = int(0.7 * len(all_images))
        train_images = all_images[:n_train]
        
        preprocessor.compute_statistics(
            [str(p) for p in train_images],
            sample_size=100
        )
        
        # Save statistics for later use
        stats = {
            'mean': preprocessor.mean.tolist(),
            'std': preprocessor.std.tolist(),
        }
        with open(Path(root_dir) / 'dataset_stats.json', 'w') as f:
            json.dump(stats, f, indent=2)
        print("Statistics saved to 'dataset_stats.json'")
    
    # Create augmentation pipeline for training
    augmentor = AugmentationPipeline(
        rotation_limit=20,
        flip_prob=0.5,
        noise_std=0.01
    )
    
    # Create datasets
    train_dataset = SEN1FloodsDataset(
        root_dir=root_dir,
        split='train',
        preprocessor=preprocessor,
        augmentor=augmentor,
    )
    
    val_dataset = SEN1FloodsDataset(
        root_dir=root_dir,
        split='val',
        preprocessor=preprocessor,
        augmentor=None,  # No augmentation for validation
    )
    
    test_dataset = SEN1FloodsDataset(
        root_dir=root_dir,
        split='test',
        preprocessor=preprocessor,
        augmentor=None,  # No augmentation for testing
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test dataset loading
    root_dir = "sen1floods_dataset_s1"
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        root_dir=root_dir,
        batch_size=4,
        num_workers=0,  # Use 0 for testing on Windows
        target_size=(512, 512),
        compute_stats=True,
    )
    
    print(f"\nDataset sizes:")
    print(f"Train: {len(train_loader.dataset)} images")
    print(f"Val: {len(val_loader.dataset)} images")
    print(f"Test: {len(test_loader.dataset)} images")
    
    # Test loading a batch
    print("\nLoading a batch from training set...")
    images, labels = next(iter(train_loader))
    
    print(f"\nBatch shapes:")
    print(f"Images: {images.shape}")  # Should be (batch_size, 2, 512, 512)
    print(f"Labels: {labels.shape}")  # Should be (batch_size, 512, 512)
    
    print(f"\nImage statistics:")
    print(f"Min: {images.min():.3f}")
    print(f"Max: {images.max():.3f}")
    print(f"Mean: {images.mean():.3f}")
    print(f"Std: {images.std():.3f}")
    
    print(f"\nLabel statistics:")
    print(f"Unique values: {torch.unique(labels)}")
    print(f"Flood pixels: {(labels > 0).sum().item()} / {labels.numel()}")
