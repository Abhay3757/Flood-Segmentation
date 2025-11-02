"""
Setup script for SEN1Floods11 preprocessing pipeline
Run this to install all dependencies and verify setup
"""

import subprocess
import sys
from pathlib import Path


def print_header(text):
    """Print formatted header"""
    print("\n" + "="*70)
    print(f" {text} ".center(70, "="))
    print("="*70 + "\n")


def check_python_version():
    """Check Python version"""
    print_header("Checking Python Version")
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required!")
        return False
    
    print("✓ Python version is compatible")
    return True


def install_requirements():
    """Install required packages"""
    print_header("Installing Dependencies")
    
    requirements_file = Path(__file__).parent / "requirements.txt"
    
    if not requirements_file.exists():
        print("❌ requirements.txt not found!")
        return False
    
    print("Installing packages from requirements.txt...")
    print("This may take several minutes...\n")
    
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", str(requirements_file)
        ])
        print("\n✓ All dependencies installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Installation failed: {e}")
        return False


def verify_imports():
    """Verify that all required packages can be imported"""
    print_header("Verifying Imports")
    
    packages = [
        ("numpy", "NumPy"),
        ("torch", "PyTorch"),
        ("cv2", "OpenCV"),
        ("rasterio", "Rasterio"),
        ("scipy", "SciPy"),
        ("albumentations", "Albumentations"),
        ("matplotlib", "Matplotlib"),
    ]
    
    all_ok = True
    for module_name, display_name in packages:
        try:
            __import__(module_name)
            print(f"✓ {display_name}")
        except ImportError:
            print(f"❌ {display_name} - Import failed!")
            all_ok = False
    
    return all_ok


def check_cuda():
    """Check CUDA availability"""
    print_header("Checking CUDA")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            print(f"✓ CUDA is available")
            print(f"  Device: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA Version: {torch.version.cuda}")
            print(f"  cuDNN Version: {torch.backends.cudnn.version()}")
            print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            print("⚠ CUDA is not available - will use CPU")
            print("  Training will be significantly slower on CPU")
    except Exception as e:
        print(f"⚠ Could not check CUDA: {e}")


def check_dataset():
    """Check if dataset exists"""
    print_header("Checking Dataset")
    
    dataset_root = Path("sen1floods_dataset_s1")
    
    if not dataset_root.exists():
        print(f"❌ Dataset not found at '{dataset_root}'")
        print("\nPlease ensure your dataset is organized as:")
        print("  sen1floods_dataset_s1/")
        print("    ├── images/")
        print("    │   ├── Bolivia_103757_S1Hand.tif")
        print("    │   └── ...")
        print("    └── labels/")
        print("        ├── Bolivia_103757_LabelHand.tif")
        print("        └── ...")
        return False
    
    # Check subdirectories
    images_dir = dataset_root / "images"
    labels_dir = dataset_root / "labels"
    
    if not images_dir.exists():
        print(f"❌ Images directory not found: {images_dir}")
        return False
    
    if not labels_dir.exists():
        print(f"❌ Labels directory not found: {labels_dir}")
        return False
    
    # Count files
    image_files = list(images_dir.glob("*_S1Hand.tif"))
    label_files = list(labels_dir.glob("*_LabelHand.tif"))
    
    print(f"✓ Dataset found at '{dataset_root}'")
    print(f"  Images: {len(image_files)} files")
    print(f"  Labels: {len(label_files)} files")
    
    if len(image_files) == 0:
        print("⚠ No image files found!")
        return False
    
    if len(label_files) == 0:
        print("⚠ No label files found!")
        return False
    
    return True


def create_directories():
    """Create necessary directories"""
    print_header("Creating Directories")
    
    dirs = [
        "preprocessed_data",
        "visualizations",
        "checkpoints",
        "logs",
    ]
    
    for dir_name in dirs:
        dir_path = Path(dir_name)
        if not dir_path.exists():
            dir_path.mkdir(parents=True)
            print(f"✓ Created: {dir_name}/")
        else:
            print(f"  Exists: {dir_name}/")


def print_next_steps():
    """Print next steps"""
    print_header("Setup Complete!")
    
    print("Next steps:")
    print("\n1. Test the preprocessing pipeline:")
    print("   python test_preprocessing.py")
    
    print("\n2. Create dataloaders and verify:")
    print("   python dataset.py")
    
    print("\n3. Review the configuration:")
    print("   config.yaml")
    
    print("\n4. Read the documentation:")
    print("   README_PREPROCESSING.md")
    
    print("\n5. Start implementing your ResNet-U-Net model")
    
    print("\n" + "="*70)


def main():
    """Main setup function"""
    print_header("SEN1Floods11 Preprocessing Setup")
    
    # Check Python version
    if not check_python_version():
        return
    
    # Install requirements
    if not install_requirements():
        return
    
    # Verify imports
    if not verify_imports():
        print("\n⚠ Some packages failed to import. Please check the errors above.")
        return
    
    # Check CUDA
    check_cuda()
    
    # Check dataset
    dataset_ok = check_dataset()
    
    # Create directories
    create_directories()
    
    # Print next steps
    print_next_steps()
    
    if not dataset_ok:
        print("\n⚠ Warning: Dataset not found or incomplete.")
        print("   Please organize your dataset before running preprocessing.")


if __name__ == "__main__":
    main()
