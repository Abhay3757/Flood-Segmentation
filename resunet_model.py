"""
ResNet-U-Net (ResUNet) for Flood Segmentation
Uses ResNet-34 pretrained encoder with U-Net decoder architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import List, Tuple


class ConvBlock(nn.Module):
    """
    Double convolution block: Conv-BN-ReLU -> Conv-BN-ReLU
    Used in decoder path
    """
    def __init__(self, in_channels: int, out_channels: int):
        super(ConvBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        
        return x


class DecoderBlock(nn.Module):
    """
    Decoder block: Upsample -> Concatenate with skip -> ConvBlock
    """
    def __init__(
        self, 
        in_channels: int, 
        skip_channels: int, 
        out_channels: int,
        use_transpose: bool = False
    ):
        super(DecoderBlock, self).__init__()
        
        # Upsampling layer
        if use_transpose:
            self.upsample = nn.ConvTranspose2d(
                in_channels, 
                in_channels, 
                kernel_size=2, 
                stride=2
            )
        else:
            self.upsample = nn.Upsample(
                scale_factor=2, 
                mode='bilinear', 
                align_corners=True
            )
        
        # Convolution block after concatenation
        self.conv_block = ConvBlock(
            in_channels + skip_channels, 
            out_channels
        )
    
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # Upsample
        x = self.upsample(x)
        
        # Handle size mismatch (crop or pad skip connection if needed)
        if x.shape != skip.shape:
            # Pad x to match skip if smaller
            diff_h = skip.size(2) - x.size(2)
            diff_w = skip.size(3) - x.size(3)
            x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2,
                         diff_h // 2, diff_h - diff_h // 2])
        
        # Concatenate with skip connection
        x = torch.cat([x, skip], dim=1)
        
        # Apply convolution block
        x = self.conv_block(x)
        
        return x


class ResUNet(nn.Module):
    """
    ResNet-U-Net for semantic segmentation
    
    Architecture:
    - Encoder: ResNet-34 pretrained on ImageNet
    - Bottleneck: Additional feature processing
    - Decoder: Upsampling path with skip connections
    - Output: Sigmoid activation for binary segmentation
    
    Args:
        in_channels: Number of input channels (2 for VV+VH SAR)
        out_channels: Number of output channels (1 for binary segmentation)
        pretrained: Use pretrained ResNet-34 weights
        use_transpose: Use transposed convolution instead of bilinear upsampling
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        pretrained: bool = True,
        use_transpose: bool = False,
        return_logits: bool = False
    ):
        super(ResUNet, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.return_logits = return_logits
        
        # Load pretrained ResNet-34
        resnet = models.resnet34(pretrained=pretrained)
        
        # Modify first conv layer if input channels != 3
        if in_channels != 3:
            # Create new first conv layer
            self.input_conv = nn.Conv2d(
                in_channels, 
                64, 
                kernel_size=7, 
                stride=2, 
                padding=3, 
                bias=False
            )
            
            # Initialize weights
            if pretrained and in_channels < 3:
                # Average pretrained RGB weights for grayscale/2-channel input
                with torch.no_grad():
                    pretrained_weight = resnet.conv1.weight
                    # Average across RGB channels
                    avg_weight = pretrained_weight.mean(dim=1, keepdim=True)
                    # Repeat for input channels
                    self.input_conv.weight = nn.Parameter(
                        avg_weight.repeat(1, in_channels, 1, 1) / in_channels
                    )
            elif pretrained:
                # For more than 3 channels, initialize new channels randomly
                with torch.no_grad():
                    self.input_conv.weight[:, :3] = resnet.conv1.weight
                    nn.init.kaiming_normal_(
                        self.input_conv.weight[:, 3:], 
                        mode='fan_out', 
                        nonlinearity='relu'
                    )
        else:
            self.input_conv = resnet.conv1
        
        # Encoder (ResNet-34 blocks)
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        self.encoder1 = resnet.layer1  # 64 channels, /4
        self.encoder2 = resnet.layer2  # 128 channels, /8
        self.encoder3 = resnet.layer3  # 256 channels, /16
        self.encoder4 = resnet.layer4  # 512 channels, /32
        
        # Bottleneck
        self.bottleneck = ConvBlock(512, 512)
        
        # Decoder
        self.decoder4 = DecoderBlock(512, 256, 256, use_transpose)  # /16
        self.decoder3 = DecoderBlock(256, 128, 128, use_transpose)  # /8
        self.decoder2 = DecoderBlock(128, 64, 64, use_transpose)    # /4
        self.decoder1 = DecoderBlock(64, 64, 64, use_transpose)     # /2
        
        # Final upsampling and output
        self.final_upsample = nn.Upsample(
            scale_factor=2, 
            mode='bilinear', 
            align_corners=True
        )
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        
        # Store encoder channel sizes for summary
        self.encoder_channels = [64, 64, 128, 256, 512]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (B, in_channels, H, W)
            
        Returns:
            Output segmentation mask of shape (B, out_channels, H, W)
        """
        # Store input size for final output
        input_size = x.shape[2:]
        
        # Encoder path with skip connections
        # Initial conv
        x0 = self.input_conv(x)      # /2
        x0 = self.bn1(x0)
        x0 = self.relu(x0)
        
        # MaxPool
        x1 = self.maxpool(x0)        # /4
        
        # ResNet blocks
        x1 = self.encoder1(x1)       # /4, 64 channels
        x2 = self.encoder2(x1)       # /8, 128 channels
        x3 = self.encoder3(x2)       # /16, 256 channels
        x4 = self.encoder4(x3)       # /32, 512 channels
        
        # Bottleneck
        x = self.bottleneck(x4)      # /32, 512 channels
        
        # Decoder path with skip connections
        x = self.decoder4(x, x3)     # /16, 256 channels
        x = self.decoder3(x, x2)     # /8, 128 channels
        x = self.decoder2(x, x1)     # /4, 64 channels
        x = self.decoder1(x, x0)     # /2, 64 channels
        
        # Final layers
        x = self.final_upsample(x)   # /1, 64 channels
        x = self.final_conv(x)       # /1, out_channels
        
        # Ensure output size matches input
        if x.shape[2:] != input_size:
            x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=True)
        
        # Apply sigmoid for binary segmentation (unless returning logits)
        if not self.return_logits:
            x = self.sigmoid(x)
        
        return x
    
    def get_encoder_output_shapes(self, input_size: Tuple[int, int] = (512, 512)) -> List[str]:
        """
        Get encoder output shapes for debugging
        
        Args:
            input_size: Input spatial dimensions (H, W)
            
        Returns:
            List of shape strings
        """
        shapes = []
        h, w = input_size
        
        shapes.append(f"Input: ({self.in_channels}, {h}, {w})")
        shapes.append(f"Conv1: (64, {h//2}, {w//2})")
        shapes.append(f"Encoder1: (64, {h//4}, {w//4})")
        shapes.append(f"Encoder2: (128, {h//8}, {w//8})")
        shapes.append(f"Encoder3: (256, {h//16}, {w//16})")
        shapes.append(f"Encoder4: (512, {h//32}, {w//32})")
        shapes.append(f"Bottleneck: (512, {h//32}, {w//32})")
        shapes.append(f"Decoder4: (256, {h//16}, {w//16})")
        shapes.append(f"Decoder3: (128, {h//8}, {w//8})")
        shapes.append(f"Decoder2: (64, {h//4}, {w//4})")
        shapes.append(f"Decoder1: (64, {h//2}, {w//2})")
        shapes.append(f"Output: ({self.out_channels}, {h}, {w})")
        
        return shapes
    
    def print_summary(self, input_size: Tuple[int, int] = (512, 512)):
        """Print model architecture summary"""
        print("="*70)
        print(" ResUNet Architecture Summary ".center(70, "="))
        print("="*70)
        print(f"\nInput channels: {self.in_channels}")
        print(f"Output channels: {self.out_channels}")
        print(f"Input size: {input_size}")
        print("\nLayer-wise output shapes:")
        print("-"*70)
        
        for shape_str in self.get_encoder_output_shapes(input_size):
            print(f"  {shape_str}")
        
        print("-"*70)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print(f"\nTotal parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print("="*70)


def test_resunet():
    """Test ResUNet model"""
    print("\nTesting ResUNet Model")
    print("="*70)
    
    # Test with 2-channel input (VV + VH)
    print("\n1. Testing with 2-channel input (SAR VV+VH):")
    model = ResUNet(in_channels=2, out_channels=1, pretrained=True)
    
    # Create dummy input
    x = torch.randn(2, 2, 512, 512)  # Batch of 2
    print(f"   Input shape: {x.shape}")
    
    # Forward pass
    with torch.no_grad():
        output = model(x)
    
    print(f"   Output shape: {output.shape}")
    print(f"   Output range: [{output.min():.4f}, {output.max():.4f}]")
    
    # Print model summary
    print("\n2. Model Architecture:")
    model.print_summary(input_size=(512, 512))
    
    # Test with different input sizes
    print("\n3. Testing with different input sizes:")
    test_sizes = [(256, 256), (384, 384), (512, 512), (640, 640)]
    
    for h, w in test_sizes:
        x_test = torch.randn(1, 2, h, w)
        with torch.no_grad():
            out_test = model(x_test)
        print(f"   Input: {x_test.shape} -> Output: {out_test.shape}")
        assert out_test.shape == (1, 1, h, w), f"Output shape mismatch!"
    
    print("   ✓ All size tests passed!")
    
    # Test GPU compatibility
    print("\n4. Testing GPU compatibility:")
    if torch.cuda.is_available():
        device = torch.device('cuda')
        model_gpu = model.to(device)
        x_gpu = torch.randn(1, 2, 512, 512).to(device)
        
        with torch.no_grad():
            output_gpu = model_gpu(x_gpu)
        
        print(f"   ✓ GPU test passed! Output shape: {output_gpu.shape}")
        print(f"   Device: {output_gpu.device}")
    else:
        print("   ⚠ CUDA not available, skipping GPU test")
    
    # Test mixed precision
    print("\n5. Testing mixed precision (AMP):")
    model_amp = ResUNet(in_channels=2, out_channels=1, pretrained=False)
    x_amp = torch.randn(1, 2, 512, 512)
    
    with torch.cuda.amp.autocast(enabled=True):
        with torch.no_grad():
            output_amp = model_amp(x_amp)
    
    print(f"   ✓ Mixed precision test passed! Output shape: {output_amp.shape}")
    
    # Test with 3-channel input (RGB)
    print("\n6. Testing with 3-channel input (RGB):")
    model_rgb = ResUNet(in_channels=3, out_channels=1, pretrained=True)
    x_rgb = torch.randn(1, 3, 512, 512)
    
    with torch.no_grad():
        output_rgb = model_rgb(x_rgb)
    
    print(f"   Input shape: {x_rgb.shape}")
    print(f"   Output shape: {output_rgb.shape}")
    
    # Test multi-class segmentation
    print("\n7. Testing multi-class segmentation:")
    model_multi = ResUNet(in_channels=2, out_channels=3, pretrained=True)
    x_multi = torch.randn(1, 2, 512, 512)
    
    with torch.no_grad():
        output_multi = model_multi(x_multi)
    
    print(f"   Input shape: {x_multi.shape}")
    print(f"   Output shape: {output_multi.shape}")
    print(f"   Output channels: {output_multi.shape[1]} (for {output_multi.shape[1]} classes)")
    
    print("\n" + "="*70)
    print(" All Tests Passed! ".center(70, "="))
    print("="*70)


if __name__ == "__main__":
    # Run tests
    test_resunet()
    
    # Example usage
    print("\n\nExample Usage:")
    print("-"*70)
    print("""
# Create model for flood segmentation
model = ResUNet(in_channels=2, out_channels=1, pretrained=True)

# Move to GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# Forward pass
input_image = torch.randn(4, 2, 512, 512).to(device)  # Batch of 4
output_mask = model(input_image)

# Output is binary segmentation mask with sigmoid activation
print(f"Input: {input_image.shape}")
print(f"Output: {output_mask.shape}")
print(f"Output range: [{output_mask.min():.4f}, {output_mask.max():.4f}]")
    """)
