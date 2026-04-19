"""Super-Resolution Enhancement for Pix2Pix.

Adds SRGAN-style super-resolution upsampling to improve output image quality.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualDenseBlock(nn.Module):
    """Residual Dense Block (RDB) from RRDB.
    
    Combines residual learning with dense connections for efficient
    feature propagation and gradient flow.
    
    Reference: Zhang et al., "ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks"
    """
    
    def __init__(self, num_features=64, num_grow_ch=32):
        super(ResidualDenseBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(num_features, num_grow_ch, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(num_features + num_grow_ch, num_grow_ch, 3, 1, 1, bias=True)
        self.conv3 = nn.Conv2d(num_features + 2 * num_grow_ch, num_grow_ch, 3, 1, 1, bias=True)
        self.conv4 = nn.Conv2d(num_features + 3 * num_grow_ch, num_grow_ch, 3, 1, 1, bias=True)
        self.conv5 = nn.Conv2d(num_features + 4 * num_grow_ch, num_features, 3, 1, 1, bias=True)
        
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
    
    def forward(self, x):
        """Apply residual dense block.
        
        Args:
            x (torch.Tensor): Input features
            
        Returns:
            Enhanced features with residual connection
        """
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        
        # Residual scaling
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block (RRDB).
    
    Stacks multiple RDBs with residual connections for very deep networks.
    """
    
    def __init__(self, num_features=64):
        super(RRDB, self).__init__()
        self.rdb1 = ResidualDenseBlock(num_features)
        self.rdb2 = ResidualDenseBlock(num_features)
        self.rdb3 = ResidualDenseBlock(num_features)
    
    def forward(self, x):
        """Apply RRDB block."""
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class PixelShuffle(nn.Module):
    """Pixel Shuffle for efficient upsampling.
    
    More efficient than transposed convolution, reduces checkerboard artifacts.
    Reference: Shi et al., "Real-Time Single Image and Video Super-Resolution
    Using an Efficient Sub-Pixel Convolutional Neural Network"
    """
    
    def __init__(self, channels, upscale_factor=2):
        super(PixelShuffle, self).__init__()
        self.upscale_factor = upscale_factor
        
        # Pre-convolution to prepare channels
        self.conv = nn.Conv2d(
            channels,
            channels * (upscale_factor ** 2),
            3, 1, 1
        )
    
    def forward(self, x):
        """Apply pixel shuffle upsampling.
        
        Args:
            x (torch.Tensor): Input tensor
            
        Returns:
            Upsampled tensor
        """
        x = self.conv(x)
        b, c, h, w = x.size()
        
        # Reshape and permute
        x = x.view(b, c // (self.upscale_factor ** 2), 
                   self.upscale_factor, self.upscale_factor, h, w)
        x = x.permute(0, 1, 4, 2, 5, 3).contiguous()
        x = x.view(b, c // (self.upscale_factor ** 2),
                   h * self.upscale_factor, w * self.upscale_factor)
        
        return x


class SRGANGenerator(nn.Module):
    """SRGAN-style Super-Resolution Generator.
    
    Enhances image resolution and quality using residual dense blocks
    and efficient upsampling.
    """
    
    def __init__(self, in_channels=1, out_channels=1, num_features=64, 
                 num_blocks=23, upscale_factor=2):
        """Initialize SRGAN Generator.
        
        Args:
            in_channels (int): Input channels (1 for grayscale, 3 for RGB)
            out_channels (int): Output channels
            num_features (int): Number of feature channels
            num_blocks (int): Number of RRDB blocks
            upscale_factor (int): Upsampling factor (2, 4, etc.)
        """
        super(SRGANGenerator, self).__init__()
        self.num_features = num_features
        
        # First convolution
        self.conv_first = nn.Conv2d(in_channels, num_features, 3, 1, 1)
        
        # RRDB blocks
        self.rrdb_trunk = nn.Sequential(
            *[RRDB(num_features) for _ in range(num_blocks)]
        )
        
        # Second convolution
        self.conv_body = nn.Conv2d(num_features, num_features, 3, 1, 1)
        
        # Upsampling
        self.upsampler = self._build_upsampler(num_features, upscale_factor)
        
        # Final convolution
        self.conv_hr = nn.Conv2d(num_features, num_features, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_features, out_channels, 3, 1, 1)
        
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
    
    def _build_upsampler(self, num_features, upscale_factor):
        """Build upsampling layers.
        
        Args:
            num_features (int): Feature channels
            upscale_factor (int): Total upsampling factor
            
        Returns:
            nn.Sequential: Upsampling layers
        """
        layers = []
        
        # Cascade upsampling (e.g., 4x = 2x + 2x)
        for _ in range(int(torch.log2(torch.tensor(upscale_factor)).item())):
            layers.append(PixelShuffle(num_features, upscale_factor=2))
            layers.append(nn.LeakyReLU(negative_slope=0.2, inplace=True))
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        """Apply super-resolution enhancement.
        
        Args:
            x (torch.Tensor): Low-resolution image
            
        Returns:
            Super-resolved image
        """
        # Feature extraction
        fea = self.lrelu(self.conv_first(x))
        body = self.lrelu(self.conv_body(self.rrdb_trunk(fea)))
        fea = fea + body
        
        # Upsampling
        out = self.upsampler(fea)
        
        # Final refinement
        out = self.lrelu(self.conv_hr(out))
        out = self.conv_last(out)
        
        return out


class SuperResolutionModule(nn.Module):
    """Plug-and-play super-resolution module for Pix2Pix.
    
    Can be integrated as a post-processing step after Pix2Pix generator.
    """
    
    def __init__(self, in_channels=1, out_channels=1, upscale_factor=2, num_blocks=16):
        """Initialize Super-Resolution Module.
        
        Args:
            in_channels (int): Input channels
            out_channels (int): Output channels
            upscale_factor (int): Upsampling factor
            num_blocks (int): Number of RRDB blocks
        """
        super(SuperResolutionModule, self).__init__()
        
        self.srgan = SRGANGenerator(
            in_channels=in_channels,
            out_channels=out_channels,
            num_blocks=num_blocks,
            upscale_factor=upscale_factor
        )
    
    def forward(self, x):
        """Apply super-resolution enhancement.
        
        Args:
            x (torch.Tensor): Input image from Pix2Pix
            
        Returns:
            Super-resolved image
        """
        return self.srgan(x)
    
    @staticmethod
    def apply_post_processing(image, brightness_factor=1.0, contrast_factor=1.0):
        """Apply post-processing adjustments.
        
        Args:
            image (torch.Tensor): Input image
            brightness_factor (float): Brightness adjustment (>1 = brighter)
            contrast_factor (float): Contrast adjustment (>1 = more contrast)
            
        Returns:
            Post-processed image
        """
        # Adjust brightness
        image = image * brightness_factor
        
        # Adjust contrast
        if contrast_factor != 1.0:
            mean = image.mean()
            image = (image - mean) * contrast_factor + mean
        
        # Clip values
        image = torch.clamp(image, 0, 1)
        
        return image
