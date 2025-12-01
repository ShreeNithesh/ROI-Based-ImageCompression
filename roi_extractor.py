"""
ROI (Region of Interest) extraction and processing module
Handles bounding box extraction, ROI centering, and image preparation for compression
"""

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import nibabel as nib
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')

class ROIExtractor:
    """Class for extracting and processing Regions of Interest from medical images"""
    
    def __init__(self, target_size: int = 128, padding: int = 10):
        """
        Initialize ROI extractor
        
        Args:
            target_size: Target size for ROI extraction (square)
            padding: Padding around ROI in pixels
        """
        self.target_size = target_size
        self.padding = padding
    
    def extract_bounding_box(self, mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Extract bounding box coordinates from binary mask
        
        Args:
            mask: Binary mask array
            
        Returns:
            Tuple of (x_min, y_min, x_max, y_max) or None if no ROI found
        """
        # Find non-zero pixels
        coords = np.where(mask > 0)
        
        if len(coords[0]) == 0:
            return None
        
        # Get bounding box coordinates
        y_min, y_max = coords[0].min(), coords[0].max()
        x_min, x_max = coords[1].min(), coords[1].max()
        
        return (x_min, y_min, x_max, y_max)
    
    def extract_roi(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
        """
        Extract ROI from image using mask
        
        Args:
            image: Input image array
            mask: Binary mask array
            
        Returns:
            Tuple of (roi_image, roi_mask, bounding_box)
        """
        # Get bounding box
        bbox = self.extract_bounding_box(mask)
        
        if bbox is None:
            # Return empty arrays if no ROI found
            empty_roi = np.zeros((self.target_size, self.target_size), dtype=np.float32)
            empty_mask = np.zeros((self.target_size, self.target_size), dtype=np.float32)
            return empty_roi, empty_mask, (0, 0, 0, 0)
        
        x_min, y_min, x_max, y_max = bbox
        
        # Add padding
        x_min = max(0, x_min - self.padding)
        y_min = max(0, y_min - self.padding)
        x_max = min(image.shape[1], x_max + self.padding)
        y_max = min(image.shape[0], y_max + self.padding)
        
        # Extract ROI
        roi_image = image[y_min:y_max, x_min:x_max]
        roi_mask = mask[y_min:y_max, x_min:x_max]
        
        # Resize to target size
        roi_image = cv2.resize(roi_image, (self.target_size, self.target_size))
        roi_mask = cv2.resize(roi_mask, (self.target_size, self.target_size))
        
        return roi_image, roi_mask, bbox
    
    def center_roi(self, roi_image: np.ndarray, roi_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Center ROI in the target size
        
        Args:
            roi_image: ROI image
            roi_mask: ROI mask
            
        Returns:
            Tuple of (centered_image, centered_mask)
        """
        # Create centered arrays
        centered_image = np.zeros((self.target_size, self.target_size), dtype=np.float32)
        centered_mask = np.zeros((self.target_size, self.target_size), dtype=np.float32)
        
        # Calculate center position
        center_x = self.target_size // 2
        center_y = self.target_size // 2
        
        # Calculate offset
        offset_x = center_x - roi_image.shape[1] // 2
        offset_y = center_y - roi_image.shape[0] // 2
        
        # Place ROI in center
        start_x = max(0, offset_x)
        start_y = max(0, offset_y)
        end_x = min(self.target_size, offset_x + roi_image.shape[1])
        end_y = min(self.target_size, offset_y + roi_image.shape[0])
        
        roi_start_x = max(0, -offset_x)
        roi_start_y = max(0, -offset_y)
        roi_end_x = roi_start_x + (end_x - start_x)
        roi_end_y = roi_start_y + (end_y - start_y)
        
        centered_image[start_y:end_y, start_x:end_x] = roi_image[roi_start_y:roi_end_y, roi_start_x:roi_end_x]
        centered_mask[start_y:end_y, start_x:end_x] = roi_mask[roi_start_y:roi_end_y, roi_start_x:roi_end_x]
        
        return centered_image, centered_mask
    
    def create_non_roi_image(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Create image with ROI regions zeroed out
        
        Args:
            image: Original image
            mask: Binary mask
            
        Returns:
            Image with ROI regions set to zero
        """
        non_roi_image = image.copy()
        non_roi_image[mask > 0] = 0
        return non_roi_image
    
    def process_slice(self, image: np.ndarray, mask: np.ndarray) -> dict:
        """
        Process a single slice to extract ROI and non-ROI regions
        
        Args:
            image: Input image slice
            mask: Binary mask slice
            
        Returns:
            Dictionary containing processed regions
        """
        # Extract ROI
        roi_image, roi_mask, bbox = self.extract_roi(image, mask)
        
        # Center ROI
        centered_roi_image, centered_roi_mask = self.center_roi(roi_image, roi_mask)
        
        # Create non-ROI image
        non_roi_image = self.create_non_roi_image(image, mask)
        
        return {
            'original_image': image,
            'original_mask': mask,
            'roi_image': centered_roi_image,
            'roi_mask': centered_roi_mask,
            'non_roi_image': non_roi_image,
            'bounding_box': bbox
        }


class VolumeProcessor:
    """Class for processing 3D volumes and extracting slices"""
    
    def __init__(self, roi_extractor: ROIExtractor):
        """
        Initialize volume processor
        
        Args:
            roi_extractor: ROI extractor instance
        """
        self.roi_extractor = roi_extractor
    
    def load_nifti_volume(self, file_path: str) -> np.ndarray:
        """
        Load NIfTI volume
        
        Args:
            file_path: Path to NIfTI file
            
        Returns:
            3D volume array
        """
        try:
            nifti_img = nib.load(file_path)
            return nifti_img.get_fdata()
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None
    
    def extract_slices_with_roi(self, image_volume: np.ndarray, mask_volume: np.ndarray) -> List[dict]:
        """
        Extract slices that contain ROI
        
        Args:
            image_volume: 3D image volume
            mask_volume: 3D mask volume
            
        Returns:
            List of processed slice dictionaries
        """
        processed_slices = []
        
        # Get middle slices (skip first and last few slices)
        start_slice = image_volume.shape[2] // 4
        end_slice = 3 * image_volume.shape[2] // 4
        
        for i in range(start_slice, end_slice):
            slice_image = image_volume[:, :, i]
            slice_mask = mask_volume[:, :, i]
            
            # Only process slices with ROI
            if np.sum(slice_mask) > 0:
                processed_slice = self.roi_extractor.process_slice(slice_image, slice_mask)
                processed_slice['slice_index'] = i
                processed_slices.append(processed_slice)
        
        return processed_slices
    
    def process_volume(self, image_path: str, mask_path: str) -> List[dict]:
        """
        Process entire volume
        
        Args:
            image_path: Path to image NIfTI file
            mask_path: Path to mask NIfTI file
            
        Returns:
            List of processed slices
        """
        # Load volumes
        image_volume = self.load_nifti_volume(image_path)
        mask_volume = self.load_nifti_volume(mask_path)
        
        if image_volume is None or mask_volume is None:
            return []
        
        # Extract slices with ROI
        processed_slices = self.extract_slices_with_roi(image_volume, mask_volume)
        
        return processed_slices


def visualize_roi_extraction(processed_slice: dict, save_path: Optional[str] = None):
    """
    Visualize ROI extraction results
    
    Args:
        processed_slice: Processed slice dictionary
        save_path: Optional path to save visualization
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original image
    axes[0, 0].imshow(processed_slice['original_image'], cmap='gray')
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # Original mask
    axes[0, 1].imshow(processed_slice['original_mask'], cmap='hot')
    axes[0, 1].set_title('Original Mask')
    axes[0, 1].axis('off')
    
    # Overlay
    overlay = processed_slice['original_image'].copy()
    overlay[processed_slice['original_mask'] > 0] = overlay[processed_slice['original_mask'] > 0] * 0.7
    axes[0, 2].imshow(overlay, cmap='gray')
    axes[0, 2].imshow(processed_slice['original_mask'], cmap='hot', alpha=0.3)
    axes[0, 2].set_title('Overlay')
    axes[0, 2].axis('off')
    
    # ROI image
    axes[1, 0].imshow(processed_slice['roi_image'], cmap='gray')
    axes[1, 0].set_title('Extracted ROI')
    axes[1, 0].axis('off')
    
    # ROI mask
    axes[1, 1].imshow(processed_slice['roi_mask'], cmap='hot')
    axes[1, 1].set_title('ROI Mask')
    axes[1, 1].axis('off')
    
    # Non-ROI image
    axes[1, 2].imshow(processed_slice['non_roi_image'], cmap='gray')
    axes[1, 2].set_title('Non-ROI Image')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def create_roi_video_frames(processed_slices: List[dict], output_dir: str):
    """
    Create video frames for ROI and non-ROI regions
    
    Args:
        processed_slices: List of processed slices
        output_dir: Output directory for frames
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    roi_frames_dir = output_path / 'roi_frames'
    non_roi_frames_dir = output_path / 'non_roi_frames'
    
    roi_frames_dir.mkdir(exist_ok=True)
    non_roi_frames_dir.mkdir(exist_ok=True)
    
    for i, slice_data in enumerate(processed_slices):
        # Save ROI frame
        roi_frame_path = roi_frames_dir / f'roi_frame_{i:04d}.png'
        cv2.imwrite(str(roi_frame_path), (slice_data['roi_image'] * 255).astype(np.uint8))
        
        # Save non-ROI frame
        non_roi_frame_path = non_roi_frames_dir / f'non_roi_frame_{i:04d}.png'
        cv2.imwrite(str(non_roi_frame_path), (slice_data['non_roi_image'] * 255).astype(np.uint8))
    
    print(f"Created {len(processed_slices)} ROI frames in {roi_frames_dir}")
    print(f"Created {len(processed_slices)} non-ROI frames in {non_roi_frames_dir}")


if __name__ == "__main__":
    # Test ROI extraction
    print("Testing ROI extraction...")
    
    # Create dummy data
    dummy_image = np.random.rand(256, 256).astype(np.float32)
    dummy_mask = np.zeros((256, 256), dtype=np.float32)
    
    # Add a rectangular ROI
    dummy_mask[100:150, 100:150] = 1.0
    
    # Test ROI extractor
    roi_extractor = ROIExtractor(target_size=128, padding=10)
    processed_slice = roi_extractor.process_slice(dummy_image, dummy_mask)
    
    print(f"Original image shape: {processed_slice['original_image'].shape}")
    print(f"ROI image shape: {processed_slice['roi_image'].shape}")
    print(f"Bounding box: {processed_slice['bounding_box']}")
    
    # Visualize results
    visualize_roi_extraction(processed_slice)
    
    print("ROI extraction test completed!")

