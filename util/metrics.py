"""Advanced evaluation metrics for medical imaging quality assessment.

Includes PSNR, SSIM, MSE, MAE, and perceptual metrics.
"""

import torch
import torch.nn as nn
import numpy as np
from skimage import metrics as skmetrics
import torch.nn.functional as F


class MetricsCalculator:
    """Comprehensive metrics calculator for image quality assessment."""
    
    @staticmethod
    def psnr(img1, img2, data_range=1.0):
        """Peak Signal-to-Noise Ratio.
        
        Higher is better (typically 20-50 dB).
        
        Args:
            img1 (torch.Tensor or np.ndarray): Generated image
            img2 (torch.Tensor or np.ndarray): Reference image
            data_range (float): Maximum possible value range
            
        Returns:
            PSNR value in dB
        """
        if isinstance(img1, torch.Tensor):
            img1 = img1.detach().cpu().numpy()
        if isinstance(img2, torch.Tensor):
            img2 = img2.detach().cpu().numpy()
        
        # Ensure proper shape
        if img1.ndim == 4:  # Batch
            return np.mean([skmetrics.peak_signal_noise_ratio(
                img2[i], img1[i], data_range=data_range
            ) for i in range(img1.shape[0])])
        
        return skmetrics.peak_signal_noise_ratio(img2, img1, data_range=data_range)
    
    @staticmethod
    def ssim(img1, img2, data_range=1.0):
        """Structural Similarity Index.
        
        Ranges from -1 to 1, where 1 is perfect similarity.
        Considers luminance, contrast, and structure.
        
        Args:
            img1 (torch.Tensor or np.ndarray): Generated image
            img2 (torch.Tensor or np.ndarray): Reference image
            data_range (float): Maximum possible value range
            
        Returns:
            SSIM value
        """
        if isinstance(img1, torch.Tensor):
            img1 = img1.detach().cpu().numpy()
        if isinstance(img2, torch.Tensor):
            img2 = img2.detach().cpu().numpy()
        
        # Ensure single channel for medical images
        if img1.ndim == 4:  # Batch
            return np.mean([skmetrics.structural_similarity(
                img2[i, 0] if img2.shape[1] > 1 else img2[i],
                img1[i, 0] if img1.shape[1] > 1 else img1[i],
                data_range=data_range
            ) for i in range(img1.shape[0])])
        
        if img1.ndim == 3:  # Channel dimension
            return skmetrics.structural_similarity(img2[0], img1[0], data_range=data_range)
        
        return skmetrics.structural_similarity(img2, img1, data_range=data_range)
    
    @staticmethod
    def mse(img1, img2):
        """Mean Squared Error.
        
        Lower is better. Sensitive to pixel differences.
        
        Args:
            img1 (torch.Tensor or np.ndarray): Generated image
            img2 (torch.Tensor or np.ndarray): Reference image
            
        Returns:
            MSE value
        """
        if isinstance(img1, torch.Tensor):
            img1 = img1.detach().cpu().numpy()
        if isinstance(img2, torch.Tensor):
            img2 = img2.detach().cpu().numpy()
        
        return np.mean((img1 - img2) ** 2)
    
    @staticmethod
    def mae(img1, img2):
        """Mean Absolute Error.
        
        Lower is better. More robust to outliers than MSE.
        
        Args:
            img1 (torch.Tensor or np.ndarray): Generated image
            img2 (torch.Tensor or np.ndarray): Reference image
            
        Returns:
            MAE value
        """
        if isinstance(img1, torch.Tensor):
            img1 = img1.detach().cpu().numpy()
        if isinstance(img2, torch.Tensor):
            img2 = img2.detach().cpu().numpy()
        
        return np.mean(np.abs(img1 - img2))
    
    @staticmethod
    def rmse(img1, img2):
        """Root Mean Squared Error.
        
        Square root of MSE, same units as images.
        
        Args:
            img1 (torch.Tensor or np.ndarray): Generated image
            img2 (torch.Tensor or np.ndarray): Reference image
            
        Returns:
            RMSE value
        """
        return np.sqrt(MetricsCalculator.mse(img1, img2))
    
    @staticmethod
    def compute_all_metrics(generated, target, data_range=1.0):
        """Compute all metrics at once.
        
        Args:
            generated (torch.Tensor or np.ndarray): Generated image
            target (torch.Tensor or np.ndarray): Target/reference image
            data_range (float): Maximum possible value range
            
        Returns:
            dict: Dictionary with all metrics
        """
        return {
            'PSNR': MetricsCalculator.psnr(generated, target, data_range),
            'SSIM': MetricsCalculator.ssim(generated, target, data_range),
            'MSE': MetricsCalculator.mse(generated, target),
            'MAE': MetricsCalculator.mae(generated, target),
            'RMSE': MetricsCalculator.rmse(generated, target),
        }


class PerceptualMetrics:
    """Perceptual quality metrics using deep features."""
    
    @staticmethod
    def lpips(img1, img2, model='alex'):
        """Learned Perceptual Image Patch Similarity (LPIPS).
        
        Better correlation with human perception than L2 distance.
        Requires lpips package: pip install lpips
        
        Args:
            img1 (torch.Tensor): Generated image
            img2 (torch.Tensor): Reference image
            model (str): Backbone model ('alex', 'vgg', 'squeeze')
            
        Returns:
            LPIPS distance (lower is better)
        """
        try:
            import lpips
            
            # Create model
            loss_fn = lpips.LPIPS(net=model)
            
            # Ensure correct format
            if img1.ndim == 2:
                img1 = img1.unsqueeze(0).unsqueeze(0)
            if img1.ndim == 3:
                img1 = img1.unsqueeze(0)
            if img1.shape[1] == 1:
                img1 = img1.repeat(1, 3, 1, 1)
            
            if img2.ndim == 2:
                img2 = img2.unsqueeze(0).unsqueeze(0)
            if img2.ndim == 3:
                img2 = img2.unsqueeze(0)
            if img2.shape[1] == 1:
                img2 = img2.repeat(1, 3, 1, 1)
            
            # Compute LPIPS
            return loss_fn(img1, img2).item()
        
        except ImportError:
            print("LPIPS not installed. Install with: pip install lpips")
            return None


class MedicalImagingMetrics:
    """Medical imaging specific metrics."""
    
    @staticmethod
    def snr(signal, noise):
        """Signal-to-Noise Ratio.
        
        Higher is better. Typical range: 10-100 dB.
        
        Args:
            signal (np.ndarray): Signal intensity
            noise (np.ndarray): Noise intensity
            
        Returns:
            SNR in dB
        """
        snr_value = 20 * np.log10(np.mean(signal) / np.std(noise))
        return snr_value
    
    @staticmethod
    def contrast_to_noise(signal_region, noise_region):
        """Contrast-to-Noise Ratio (CNR).
        
        Common metric in medical imaging quality.
        Higher is better.
        
        Args:
            signal_region (np.ndarray): Intensity in signal region
            noise_region (np.ndarray): Intensity in noise region
            
        Returns:
            CNR value
        """
        cnr = abs(np.mean(signal_region) - np.mean(noise_region)) / np.std(noise_region)
        return cnr


class MetricsTracker:
    """Track metrics during training/validation."""
    
    def __init__(self):
        self.metrics_history = {
            'PSNR': [],
            'SSIM': [],
            'MSE': [],
            'MAE': [],
        }
    
    def update(self, generated, target, data_range=1.0):
        """Update metrics with new batch.
        
        Args:
            generated (torch.Tensor): Generated images
            target (torch.Tensor): Target images
            data_range (float): Maximum value range
        """
        metrics = MetricsCalculator.compute_all_metrics(
            generated, target, data_range
        )
        
        for key, value in metrics.items():
            if key in self.metrics_history:
                self.metrics_history[key].append(value)
    
    def get_average(self, metric_name):
        """Get average metric value.
        
        Args:
            metric_name (str): Metric name
            
        Returns:
            Average value
        """
        if metric_name in self.metrics_history:
            return np.mean(self.metrics_history[metric_name])
        return None
    
    def reset(self):
        """Reset all metrics."""
        for key in self.metrics_history:
            self.metrics_history[key] = []
    
    def summary(self):
        """Get summary of all metrics.
        
        Returns:
            dict: Summary statistics
        """
        summary = {}
        for key, values in self.metrics_history.items():
            if values:
                summary[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                }
        return summary
