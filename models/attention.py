"""Attention mechanisms to enhance Pix2Pix generator.

Includes channel attention, spatial attention, and self-attention blocks.
"""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """Channel Attention Module (SENet-like).
    
    Recalibrates channel-wise feature responses by explicitly modeling 
    interdependencies between channels.
    
    Reference: Hu et al., "Squeeze-and-Excitation Networks", CVPR 2018
    """
    
    def __init__(self, channels, reduction=16):
        """Initialize Channel Attention.
        
        Args:
            channels (int): Number of input channels
            reduction (int): Reduction ratio for bottleneck
        """
        super(ChannelAttention, self).__init__()
        
        # Global average pooling
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # FC layers for attention
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        """Apply channel attention.
        
        Args:
            x (torch.Tensor): Input feature map (B, C, H, W)
            
        Returns:
            Attention-weighted output
        """
        # Get channel statistics
        b, c, _, _ = x.size()
        
        # Channel attention
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        
        # Scale features
        return x * y.expand_as(x)


class SpatialAttention(nn.Module):
    """Spatial Attention Module.
    
    Generates attention maps by spatial dimension to highlight 
    important regions in the image.
    """
    
    def __init__(self, kernel_size=7):
        """Initialize Spatial Attention.
        
        Args:
            kernel_size (int): Size of attention kernel
        """
        super(SpatialAttention, self).__init__()
        
        padding = kernel_size // 2
        
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=kernel_size, 
                     padding=padding, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        """Apply spatial attention.
        
        Args:
            x (torch.Tensor): Input feature map (B, C, H, W)
            
        Returns:
            Attention-weighted output
        """
        # Channel statistics
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        # Concatenate and apply convolution
        x_att = torch.cat([avg_out, max_out], dim=1)
        x_att = self.conv(x_att)
        
        # Scale features
        return x * x_att


class CBAM(nn.Module):
    """Convolutional Block Attention Module (CBAM).
    
    Combines channel and spatial attention sequentially.
    
    Reference: Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018
    """
    
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_att = ChannelAttention(channels, reduction)
        self.spatial_att = SpatialAttention(kernel_size)
    
    def forward(self, x):
        """Apply channel and spatial attention.
        
        Args:
            x (torch.Tensor): Input feature map
            
        Returns:
            Attention-refined features
        """
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


class SelfAttention(nn.Module):
    """Self-Attention Block.
    
    Captures long-range dependencies between pixels.
    Useful for preserving global structure.
    
    Reference: Zhang et al., "Self-Attention Generative Adversarial Networks", ICML 2019
    """
    
    def __init__(self, channels):
        super(SelfAttention, self).__init__()
        self.query_conv = nn.Conv2d(channels, channels // 8, 1)
        self.key_conv = nn.Conv2d(channels, channels // 8, 1)
        self.value_conv = nn.Conv2d(channels, channels // 8, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
    
    def forward(self, x):
        """Apply self-attention.
        
        Args:
            x (torch.Tensor): Input feature map (B, C, H, W)
            
        Returns:
            Self-attention enhanced features
        """
        batch_size, channels, height, width = x.size()
        
        # Generate query, key, value
        proj_query = self.query_conv(x).view(batch_size, -1, width * height).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(batch_size, -1, width * height)
        proj_value = self.value_conv(x).view(batch_size, -1, width * height)
        
        # Attention map
        attention = torch.bmm(proj_query, proj_key)
        attention = attention / (channels // 8) ** 0.5
        attention = torch.softmax(attention, dim=-1)
        
        # Apply attention to values
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, channels // 8, height, width)
        
        # Upscale to original channels
        out = nn.functional.interpolate(out, size=(height, width), mode='nearest')
        
        # Residual connection with learned weight
        return x + self.gamma * out


class AttentionBlock(nn.Module):
    """Attention block wrapper for UNet decoder.
    
    Combines channel, spatial, and self-attention mechanisms.
    """
    
    def __init__(self, channels, use_cbam=True, use_self_att=True):
        """Initialize Attention Block.
        
        Args:
            channels (int): Number of channels
            use_cbam (bool): Use CBAM module
            use_self_att (bool): Use self-attention
        """
        super(AttentionBlock, self).__init__()
        self.use_cbam = use_cbam
        self.use_self_att = use_self_att
        
        if use_cbam:
            self.cbam = CBAM(channels)
        if use_self_att:
            self.self_att = SelfAttention(channels)
    
    def forward(self, x):
        """Apply all attention mechanisms.
        
        Args:
            x (torch.Tensor): Input features
            
        Returns:
            Attention-enhanced features
        """
        if self.use_cbam:
            x = self.cbam(x)
        if self.use_self_att:
            x = self.self_att(x)
        return x
