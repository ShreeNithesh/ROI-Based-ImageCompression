"""
Evaluation metrics and visualization tools for ROI-based medical image compression
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional
import cv2
def precision_score(y_true, y_pred, zero_division=0):
    """Calculate precision score"""
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    
    if tp + fp == 0:
        return zero_division
    return tp / (tp + fp)

def recall_score(y_true, y_pred, zero_division=0):
    """Calculate recall score"""
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    
    if tp + fn == 0:
        return zero_division
    return tp / (tp + fn)

def f1_score(y_true, y_pred, zero_division=0):
    """Calculate F1 score"""
    precision = precision_score(y_true, y_pred, zero_division)
    recall = recall_score(y_true, y_pred, zero_division)
    
    if precision + recall == 0:
        return zero_division
    return 2 * (precision * recall) / (precision + recall)

def jaccard_score(y_true, y_pred, zero_division=0):
    """Calculate Jaccard score (IoU)"""
    intersection = np.sum((y_pred == 1) & (y_true == 1))
    union = np.sum((y_pred == 1) | (y_true == 1))
    
    if union == 0:
        return zero_division
    return intersection / union
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

class MetricsCalculator:
    """Class for calculating various evaluation metrics"""
    
    def __init__(self):
        """Initialize metrics calculator"""
        self.metrics_history = []
    
    def calculate_segmentation_metrics(self, pred: np.ndarray, target: np.ndarray, 
                                     threshold: float = 0.5) -> Dict[str, float]:
        """
        Calculate segmentation metrics
        
        Args:
            pred: Predicted segmentation mask
            target: Ground truth mask
            threshold: Threshold for binary conversion
            
        Returns:
            Dictionary of metrics
        """
        # Convert to binary
        pred_binary = (pred > threshold).astype(np.uint8)
        target_binary = target.astype(np.uint8)
        
        # Flatten arrays
        pred_flat = pred_binary.flatten()
        target_flat = target_binary.flatten()
        
        # Calculate metrics
        metrics = {}
        
        # Dice coefficient
        intersection = np.sum(pred_flat * target_flat)
        union = np.sum(pred_flat) + np.sum(target_flat)
        metrics['dice'] = (2.0 * intersection) / (union + 1e-8)
        
        # IoU (Jaccard Index)
        metrics['iou'] = intersection / (union - intersection + 1e-8)
        
        # Precision, Recall, F1
        metrics['precision'] = precision_score(target_flat, pred_flat, zero_division=0)
        metrics['recall'] = recall_score(target_flat, pred_flat, zero_division=0)
        metrics['f1'] = f1_score(target_flat, pred_flat, zero_division=0)
        
        # Sensitivity and Specificity
        tp = intersection
        fp = np.sum(pred_flat) - tp
        fn = np.sum(target_flat) - tp
        tn = len(pred_flat) - tp - fp - fn
        
        metrics['sensitivity'] = tp / (tp + fn + 1e-8)
        metrics['specificity'] = tn / (tn + fp + 1e-8)
        
        # Hausdorff distance (simplified version)
        metrics['hausdorff'] = self._calculate_hausdorff_distance(pred_binary, target_binary)
        
        return metrics
    
    def _calculate_hausdorff_distance(self, pred: np.ndarray, target: np.ndarray) -> float:
        """
        Calculate Hausdorff distance between two binary masks
        
        Args:
            pred: Predicted binary mask
            target: Ground truth binary mask
            
        Returns:
            Hausdorff distance
        """
        # Get contours
        pred_contours, _ = cv2.findContours(pred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        target_contours, _ = cv2.findContours(target, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(pred_contours) == 0 or len(target_contours) == 0:
            return float('inf')
        
        # Get points from contours
        pred_points = np.vstack([contour.reshape(-1, 2) for contour in pred_contours])
        target_points = np.vstack([contour.reshape(-1, 2) for contour in target_contours])
        
        # Calculate distances
        distances_pred_to_target = []
        for point in pred_points:
            distances = np.sqrt(np.sum((target_points - point) ** 2, axis=1))
            distances_pred_to_target.append(np.min(distances))
        
        distances_target_to_pred = []
        for point in target_points:
            distances = np.sqrt(np.sum((pred_points - point) ** 2, axis=1))
            distances_target_to_pred.append(np.min(distances))
        
        # Hausdorff distance is the maximum of the two directed distances
        hausdorff = max(np.max(distances_pred_to_target), np.max(distances_target_to_pred))
        
        return hausdorff
    
    def calculate_compression_metrics(self, original_size: float, compressed_size: float) -> Dict[str, float]:
        """
        Calculate compression metrics
        
        Args:
            original_size: Original file size in MB
            compressed_size: Compressed file size in MB
            
        Returns:
            Dictionary of compression metrics
        """
        metrics = {}
        
        # Compression ratio
        metrics['compression_ratio'] = original_size / compressed_size if compressed_size > 0 else 0
        
        # Compression percentage
        metrics['compression_percentage'] = (1 - compressed_size / original_size) * 100 if original_size > 0 else 0
        
        # Space saved
        metrics['space_saved_mb'] = original_size - compressed_size
        
        return metrics
    
    def calculate_image_quality_metrics(self, original: np.ndarray, compressed: np.ndarray) -> Dict[str, float]:
        """
        Calculate image quality metrics
        
        Args:
            original: Original image
            compressed: Compressed image
            
        Returns:
            Dictionary of quality metrics
        """
        metrics = {}
        
        # PSNR (Peak Signal-to-Noise Ratio)
        mse = np.mean((original - compressed) ** 2)
        if mse == 0:
            metrics['psnr'] = float('inf')
        else:
            max_pixel = 1.0  # Assuming normalized images
            metrics['psnr'] = 20 * np.log10(max_pixel / np.sqrt(mse))
        
        # SSIM (Structural Similarity Index)
        metrics['ssim'] = self._calculate_ssim(original, compressed)
        
        # Mean Squared Error
        metrics['mse'] = mse
        
        # Mean Absolute Error
        metrics['mae'] = np.mean(np.abs(original - compressed))
        
        return metrics
    
    def _calculate_ssim(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """
        Calculate Structural Similarity Index (SSIM)
        
        Args:
            img1: First image
            img2: Second image
            
        Returns:
            SSIM value
        """
        # Constants
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        
        # Calculate means
        mu1 = np.mean(img1)
        mu2 = np.mean(img2)
        
        # Calculate variances and covariance
        sigma1_sq = np.var(img1)
        sigma2_sq = np.var(img2)
        sigma12 = np.mean((img1 - mu1) * (img2 - mu2))
        
        # Calculate SSIM
        numerator = (2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)
        denominator = (mu1 ** 2 + mu2 ** 2 + c1) * (sigma1_sq + sigma2_sq + c2)
        
        ssim = numerator / denominator
        
        return ssim


class Visualizer:
    """Class for creating visualizations and plots"""
    
    def __init__(self, output_dir: str = "output"):
        """
        Initialize visualizer
        
        Args:
            output_dir: Output directory for saving plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_segmentation_results(self, image: np.ndarray, ground_truth: np.ndarray, 
                                 prediction: np.ndarray, save_path: Optional[str] = None):
        """
        Plot segmentation results
        
        Args:
            image: Original image
            ground_truth: Ground truth mask
            prediction: Predicted mask
            save_path: Optional path to save plot
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Original image
        axes[0, 0].imshow(image, cmap='gray')
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # Ground truth
        axes[0, 1].imshow(ground_truth, cmap='hot')
        axes[0, 1].set_title('Ground Truth')
        axes[0, 1].axis('off')
        
        # Prediction
        axes[0, 2].imshow(prediction, cmap='hot')
        axes[0, 2].set_title('Prediction')
        axes[0, 2].axis('off')
        
        # Overlay ground truth
        overlay_gt = image.copy()
        overlay_gt[ground_truth > 0] = overlay_gt[ground_truth > 0] * 0.7
        axes[1, 0].imshow(overlay_gt, cmap='gray')
        axes[1, 0].imshow(ground_truth, cmap='hot', alpha=0.3)
        axes[1, 0].set_title('Ground Truth Overlay')
        axes[1, 0].axis('off')
        
        # Overlay prediction
        overlay_pred = image.copy()
        overlay_pred[prediction > 0] = overlay_pred[prediction > 0] * 0.7
        axes[1, 1].imshow(overlay_pred, cmap='gray')
        axes[1, 1].imshow(prediction, cmap='hot', alpha=0.3)
        axes[1, 1].set_title('Prediction Overlay')
        axes[1, 1].axis('off')
        
        # Difference
        difference = np.abs(ground_truth - prediction)
        axes[1, 2].imshow(difference, cmap='viridis')
        axes[1, 2].set_title('Difference')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_metrics_comparison(self, metrics_data: Dict[str, List[float]], 
                              save_path: Optional[str] = None):
        """
        Plot metrics comparison
        
        Args:
            metrics_data: Dictionary with metrics data
            save_path: Optional path to save plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Dice coefficient
        if 'dice' in metrics_data:
            axes[0, 0].plot(metrics_data['dice'], marker='o')
            axes[0, 0].set_title('Dice Coefficient')
            axes[0, 0].set_xlabel('Sample')
            axes[0, 0].set_ylabel('Dice Score')
            axes[0, 0].grid(True)
        
        # IoU
        if 'iou' in metrics_data:
            axes[0, 1].plot(metrics_data['iou'], marker='s', color='orange')
            axes[0, 1].set_title('Intersection over Union (IoU)')
            axes[0, 1].set_xlabel('Sample')
            axes[0, 1].set_ylabel('IoU Score')
            axes[0, 1].grid(True)
        
        # Precision
        if 'precision' in metrics_data:
            axes[1, 0].plot(metrics_data['precision'], marker='^', color='green')
            axes[1, 0].set_title('Precision')
            axes[1, 0].set_xlabel('Sample')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].grid(True)
        
        # Recall
        if 'recall' in metrics_data:
            axes[1, 1].plot(metrics_data['recall'], marker='v', color='red')
            axes[1, 1].set_title('Recall')
            axes[1, 1].set_xlabel('Sample')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_compression_results(self, compression_data: List[Dict], 
                                save_path: Optional[str] = None):
        """
        Plot compression results
        
        Args:
            compression_data: List of compression results
            save_path: Optional path to save plot
        """
        if not compression_data:
            print("No compression data to plot")
            return
        
        # Extract data
        patients = [data.get('patient_id', f'Patient_{i}') for i, data in enumerate(compression_data)]
        roi_sizes = [data.get('roi_compression', {}).get('file_size_mb', 0) for data in compression_data]
        non_roi_sizes = [data.get('non_roi_compression', {}).get('file_size_mb', 0) for data in compression_data]
        total_sizes = [data.get('total_size_mb', 0) for data in compression_data]
        compression_ratios = [data.get('compression_ratio', 0) for data in compression_data]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # File sizes comparison
        x = np.arange(len(patients))
        width = 0.25
        
        axes[0, 0].bar(x - width, roi_sizes, width, label='ROI', alpha=0.8)
        axes[0, 0].bar(x, non_roi_sizes, width, label='Non-ROI', alpha=0.8)
        axes[0, 0].bar(x + width, total_sizes, width, label='Total', alpha=0.8)
        axes[0, 0].set_title('Compressed File Sizes')
        axes[0, 0].set_xlabel('Patients')
        axes[0, 0].set_ylabel('Size (MB)')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(patients, rotation=45)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Compression ratios
        axes[0, 1].bar(patients, compression_ratios, alpha=0.8, color='skyblue')
        axes[0, 1].set_title('Compression Ratios')
        axes[0, 1].set_xlabel('Patients')
        axes[0, 1].set_ylabel('Compression Ratio')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # ROI vs Non-ROI size comparison
        axes[1, 0].scatter(roi_sizes, non_roi_sizes, alpha=0.7, s=100)
        axes[1, 0].set_title('ROI vs Non-ROI File Sizes')
        axes[1, 0].set_xlabel('ROI Size (MB)')
        axes[1, 0].set_ylabel('Non-ROI Size (MB)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add correlation line
        if len(roi_sizes) > 1:
            z = np.polyfit(roi_sizes, non_roi_sizes, 1)
            p = np.poly1d(z)
            axes[1, 0].plot(roi_sizes, p(roi_sizes), "r--", alpha=0.8)
        
        # Total size distribution
        axes[1, 1].hist(total_sizes, bins=10, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[1, 1].set_title('Total Compressed Size Distribution')
        axes[1, 1].set_xlabel('Size (MB)')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_summary_report(self, metrics_data: Dict, compression_data: List[Dict], 
                            save_path: Optional[str] = None):
        """
        Create a summary report with all metrics
        
        Args:
            metrics_data: Dictionary with metrics data
            compression_data: List of compression results
            save_path: Optional path to save report
        """
        fig, axes = plt.subplots(3, 3, figsize=(20, 15))
        
        # Segmentation metrics
        if 'dice' in metrics_data:
            axes[0, 0].boxplot(metrics_data['dice'])
            axes[0, 0].set_title('Dice Coefficient Distribution')
            axes[0, 0].set_ylabel('Dice Score')
            axes[0, 0].grid(True, alpha=0.3)
        
        if 'iou' in metrics_data:
            axes[0, 1].boxplot(metrics_data['iou'])
            axes[0, 1].set_title('IoU Distribution')
            axes[0, 1].set_ylabel('IoU Score')
            axes[0, 1].grid(True, alpha=0.3)
        
        if 'precision' in metrics_data:
            axes[0, 2].boxplot(metrics_data['precision'])
            axes[0, 2].set_title('Precision Distribution')
            axes[0, 2].set_ylabel('Precision')
            axes[0, 2].grid(True, alpha=0.3)
        
        # Compression metrics
        if compression_data:
            roi_sizes = [data.get('roi_compression', {}).get('file_size_mb', 0) for data in compression_data]
            non_roi_sizes = [data.get('non_roi_compression', {}).get('file_size_mb', 0) for data in compression_data]
            compression_ratios = [data.get('compression_ratio', 0) for data in compression_data]
            
            axes[1, 0].boxplot(roi_sizes)
            axes[1, 0].set_title('ROI Compressed Size Distribution')
            axes[1, 0].set_ylabel('Size (MB)')
            axes[1, 0].grid(True, alpha=0.3)
            
            axes[1, 1].boxplot(non_roi_sizes)
            axes[1, 1].set_title('Non-ROI Compressed Size Distribution')
            axes[1, 1].set_ylabel('Size (MB)')
            axes[1, 1].grid(True, alpha=0.3)
            
            axes[1, 2].boxplot(compression_ratios)
            axes[1, 2].set_title('Compression Ratio Distribution')
            axes[1, 2].set_ylabel('Compression Ratio')
            axes[1, 2].grid(True, alpha=0.3)
        
        # Summary statistics
        axes[2, 0].text(0.1, 0.8, 'Segmentation Metrics Summary:', fontsize=14, fontweight='bold')
        if 'dice' in metrics_data:
            dice_mean = np.mean(metrics_data['dice'])
            dice_std = np.std(metrics_data['dice'])
            axes[2, 0].text(0.1, 0.6, f'Dice: {dice_mean:.3f} ± {dice_std:.3f}', fontsize=12)
        
        if 'iou' in metrics_data:
            iou_mean = np.mean(metrics_data['iou'])
            iou_std = np.std(metrics_data['iou'])
            axes[2, 0].text(0.1, 0.4, f'IoU: {iou_mean:.3f} ± {iou_std:.3f}', fontsize=12)
        
        axes[2, 0].set_xlim(0, 1)
        axes[2, 0].set_ylim(0, 1)
        axes[2, 0].axis('off')
        
        # Compression summary
        axes[2, 1].text(0.1, 0.8, 'Compression Summary:', fontsize=14, fontweight='bold')
        if compression_data:
            total_sizes = [data.get('total_size_mb', 0) for data in compression_data]
            avg_size = np.mean(total_sizes)
            avg_ratio = np.mean([data.get('compression_ratio', 0) for data in compression_data])
            axes[2, 1].text(0.1, 0.6, f'Avg Size: {avg_size:.2f} MB', fontsize=12)
            axes[2, 1].text(0.1, 0.4, f'Avg Ratio: {avg_ratio:.2f}x', fontsize=12)
        
        axes[2, 1].set_xlim(0, 1)
        axes[2, 1].set_ylim(0, 1)
        axes[2, 1].axis('off')
        
        # Hide unused subplots
        axes[2, 2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


def save_metrics_to_csv(metrics_data: Dict, filename: str):
    """
    Save metrics data to CSV file
    
    Args:
        metrics_data: Dictionary with metrics data
        filename: Output filename
    """
    # Convert to DataFrame
    df = pd.DataFrame(metrics_data)
    
    # Save to CSV
    df.to_csv(filename, index=False)
    print(f"Metrics saved to {filename}")


if __name__ == "__main__":
    # Test metrics and visualization
    print("Testing metrics and visualization...")
    
    # Create dummy data
    dummy_pred = np.random.rand(128, 128)
    dummy_target = np.random.randint(0, 2, (128, 128)).astype(np.float32)
    dummy_image = np.random.rand(128, 128)
    
    # Test metrics calculator
    calculator = MetricsCalculator()
    metrics = calculator.calculate_segmentation_metrics(dummy_pred, dummy_target)
    print("Segmentation metrics:", metrics)
    
    # Test visualizer
    visualizer = Visualizer()
    visualizer.plot_segmentation_results(dummy_image, dummy_target, dummy_pred)
    
    print("Metrics and visualization test completed!")
