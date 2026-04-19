"""Advanced loss functions for enhanced image-to-image translation.

Includes perceptual loss, adversarial loss variants, and medical imaging-specific losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class PerceptualLoss(nn.Module):
    """VGG-based Perceptual Loss for better feature matching.
    
    Uses pre-trained VGG19 to compute perceptual distance between images.
    Improves visual quality by ensuring output matches input in semantic features.
    """
    
    def __init__(self, layer='relu5_1', use_cuda=True):
        """Initialize Perceptual Loss.
        
        Args:
            layer (str): Which VGG layer to use ('relu3_1', 'relu4_1', 'relu5_1')
            use_cuda (bool): Use GPU acceleration
        """
        super(PerceptualLoss, self).__init__()
        self.use_cuda = use_cuda
        
        # Load pre-trained VGG19
        vgg = models.vgg19(pretrained=True)
        
        # Layer mapping
        layer_dict = {
            'relu3_1': 15,
            'relu4_1': 25,
            'relu5_1': 34,
        }
        
        # Extract features up to specified layer
        self.features = nn.Sequential(*list(vgg.features.children())[:layer_dict[layer] + 1])
        
        # Freeze VGG weights
        for param in self.features.parameters():
            param.requires_grad = False
            
        # Normalization values (ImageNet)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        
        if use_cuda:
            self.features = self.features.cuda()
    
    def forward(self, x, y):
        """Compute perceptual loss between x and y.
        
        Args:
            x: Generated/output image
            y: Target/reference image
            
        Returns:
            Perceptual loss value
        """
        # Handle single-channel medical images
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        if y.shape[1] == 1:
            y = y.repeat(1, 3, 1, 1)
        
        # Normalize
        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std
        
        # Extract features
        x_feat = self.features(x)
        y_feat = self.features(y)
        
        # Compute L2 distance
        loss = F.mse_loss(x_feat, y_feat)
        
        return loss


class SSIMLoss(nn.Module):
    """Structural Similarity Index (SSIM) Loss.
    
    Measures perceived quality by comparing luminance, contrast, and structure.
    Better than MSE for perceptual quality.
    """
    
    def __init__(self, window_size=11, sigma=1.5):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.sigma = sigma
        
        # Create Gaussian kernel
        x = torch.arange(window_size).float() - (window_size - 1) / 2.0
        gauss = torch.exp(-x.pow(2.0) / (2 * sigma ** 2))
        self.register_buffer('kernel', gauss / gauss.sum())
    
    def forward(self, x, y):
        """Compute SSIM loss (1 - SSIM).
        
        Args:
            x: Generated image
            y: Target image
            
        Returns:
            SSIM loss (higher is better quality)
        """
        ssim = self._compute_ssim(x, y)
        return 1 - ssim
    
    def _compute_ssim(self, x, y, data_range=1.0):
        """Compute SSIM between two images."""
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        # Mean values
        mu1 = F.conv2d(x, self.kernel.view(1, 1, -1, 1), padding=(5, 0))
        mu2 = F.conv2d(y, self.kernel.view(1, 1, -1, 1), padding=(5, 0))
        
        # Variance
        sigma1_sq = F.conv2d(x ** 2, self.kernel.view(1, 1, -1, 1), padding=(5, 0)) - mu1 ** 2
        sigma2_sq = F.conv2d(y ** 2, self.kernel.view(1, 1, -1, 1), padding=(5, 0)) - mu2 ** 2
        sigma12 = F.conv2d(x * y, self.kernel.view(1, 1, -1, 1), padding=(5, 0)) - mu1 * mu2
        
        # SSIM formula
        numerator1 = 2 * mu1 * mu2 + C1
        denominator1 = mu1 ** 2 + mu2 ** 2 + C1
        numerator2 = 2 * sigma12 + C2
        denominator2 = sigma1_sq + sigma2_sq + C2
        
        ssim = (numerator1 / denominator1) * (numerator2 / denominator2)
        return ssim.mean()


class HuberLoss(nn.Module):
    """Huber Loss (smooth L1) - robust to outliers.
    
    Better than L1 loss for images with occasional outliers.
    """
    
    def __init__(self, delta=0.1):
        super(HuberLoss, self).__init__()
        self.delta = delta
    
    def forward(self, x, y):
        diff = torch.abs(x - y)
        condition = diff < self.delta
        
        small_loss = 0.5 * diff ** 2
        large_loss = self.delta * (diff - 0.5 * self.delta)
        
        return torch.where(condition, small_loss, large_loss).mean()


class CombinedLoss(nn.Module):
    """Combine multiple losses for better training.
    
    Example: L1 + Perceptual + Adversarial
    """
    
    def __init__(self, use_perceptual=True, use_ssim=False):
        super(CombinedLoss, self).__init__()
        self.use_perceptual = use_perceptual
        self.use_ssim = use_ssim
        
        if use_perceptual:
            self.perceptual = PerceptualLoss()
        if use_ssim:
            self.ssim = SSIMLoss()
        
        self.l1 = nn.L1Loss()
    
    def forward(self, fake, real, weights=None):
        """Compute combined loss.
        
        Args:
            fake: Generated image
            real: Target image
            weights: Loss weights (default: equal weight)
            
        Returns:
            Combined loss
        """
        loss = self.l1(fake, real)
        
        if self.use_perceptual:
            perc_loss = self.perceptual(fake, real)
            loss += 0.1 * perc_loss  # Scale down perceptual loss
        
        if self.use_ssim:
            ssim_loss = self.ssim(fake, real)
            loss += 0.2 * ssim_loss
        
        return loss
