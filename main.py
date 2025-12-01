"""
Main execution script for ROI-based medical image compression
Implements the complete pipeline from segmentation to compression
"""

import os
import sys
import argparse
import torch
import numpy as np
import cv2
from pathlib import Path
import json
import time
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from config import config
from unet_model import create_model
from data_loader import create_data_loaders, BratsDataset
from trainer import Trainer, load_model
from roi_extractor import ROIExtractor, VolumeProcessor, create_roi_video_frames
from hevc_compressor import HEVCCompressor
from evaluation import MetricsCalculator, Visualizer, save_metrics_to_csv

class ROIMedicalCompressionPipeline:
    """Main pipeline for ROI-based medical image compression"""
    
    def __init__(self, config):
        """
        Initialize the pipeline
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize components
        self.model = None
        self.roi_extractor = ROIExtractor(target_size=config.IMAGE_SIZE, padding=10)
        self.volume_processor = VolumeProcessor(self.roi_extractor)
        self.hevc_compressor = HEVCCompressor(
            roi_crf=config.ROI_CRF, 
            non_roi_crf=config.NON_ROI_CRF
        )
        self.metrics_calculator = MetricsCalculator()
        self.visualizer = Visualizer(config.OUTPUT_DIR)
        
        print(f"Pipeline initialized on device: {self.device}")
    
    def train_model(self, data_dir: str, resume_from: Optional[str] = None, max_samples: Optional[int] = None):
        """
        Train the UNet model
        
        Args:
            data_dir: Directory containing BRaTS dataset
            resume_from: Optional path to resume training from checkpoint
        """
        print("Starting model training...")
        
        # Create data loaders
        train_loader, val_loader = create_data_loaders(
            data_dir=data_dir,
            batch_size=self.config.BATCH_SIZE,
            image_size=self.config.IMAGE_SIZE,
            max_samples=max_samples
        )

        # Infer number of input channels from the dataset (handles multi-modal HDF5 inputs)
        try:
            sample_batch = next(iter(train_loader))[0]
            inferred_channels = int(sample_batch.shape[1])
            # Update config to match dataset channels
            print(f"Detected input channels from data loader: {inferred_channels}")
            self.config.NUM_CHANNELS = inferred_channels
        except Exception as e:
            print(f"Could not infer input channels from data loader, using config.NUM_CHANNELS={self.config.NUM_CHANNELS}: {e}")
        
        # Create model
        self.model = create_model(
            n_channels=self.config.NUM_CHANNELS,
            n_classes=self.config.NUM_CLASSES
        )
        
        # Load checkpoint if resuming
        if resume_from and os.path.exists(resume_from):
            self.model, checkpoint = load_model(self.model, resume_from, self.device)
            print(f"Resumed training from {resume_from}")
        
        # Create trainer
        trainer = Trainer(
            model=self.model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=self.device,
            config=self.config
        )
        
        # Train model
        history = trainer.train(self.config.NUM_EPOCHS)
        
        # Plot training history
        trainer.plot_training_history()
        trainer.save_history()
        
        print("Model training completed!")
        return history
    
    def load_trained_model(self, model_path: str):
        """
        Load a trained model
        
        Args:
            model_path: Path to trained model checkpoint
        """
        print(f"Loading trained model from {model_path}")
        
        self.model = create_model(
            n_channels=self.config.NUM_CHANNELS,
            n_classes=self.config.NUM_CLASSES
        )
        
        self.model, checkpoint = load_model(self.model, model_path, self.device)
        self.model.eval()
        
        print("Model loaded successfully!")
    
    def process_patient(self, image_path: str, mask_path: str, patient_id: str) -> Dict:
        """
        Process a single patient's data
        
        Args:
            image_path: Path to patient's image NIfTI file
            mask_path: Path to patient's mask NIfTI file
            patient_id: Patient identifier
            
        Returns:
            Dictionary with processing results
        """
        print(f"Processing patient: {patient_id}")
        
        # Process volume to extract slices
        processed_slices = self.volume_processor.process_volume(image_path, mask_path)
        
        if not processed_slices:
            print(f"No valid slices found for patient {patient_id}")
            return {'success': False, 'error': 'No valid slices found'}
        
        print(f"Found {len(processed_slices)} slices with ROI")
        
        # Create output directories
        patient_output_dir = Path(self.config.OUTPUT_DIR) / patient_id
        frames_dir = patient_output_dir / 'frames'
        compressed_dir = patient_output_dir / 'compressed'
        
        frames_dir.mkdir(parents=True, exist_ok=True)
        compressed_dir.mkdir(parents=True, exist_ok=True)
        
        # Create video frames
        create_roi_video_frames(processed_slices, str(frames_dir))
        
        # Compress sequences
        roi_frames_dir = frames_dir / 'roi_frames'
        non_roi_frames_dir = frames_dir / 'non_roi_frames'
        
        compression_results = self.hevc_compressor.compress_combined_sequence(
            str(roi_frames_dir),
            str(non_roi_frames_dir),
            str(compressed_dir),
            patient_id
        )
        
        # Calculate metrics
        metrics_results = self._calculate_patient_metrics(processed_slices)
        
        # Save compressed images
        compressed_images_dir = self.save_compressed_images(
            processed_slices, patient_id, str(patient_output_dir)
        )
        
        # Combine results
        results = {
            'patient_id': patient_id,
            'num_slices': len(processed_slices),
            'compression': compression_results,
            'metrics': metrics_results,
            'compressed_images_dir': compressed_images_dir,
            'success': True
        }
        
        # Save results
        results_path = patient_output_dir / 'results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Patient {patient_id} processing completed!")
        print(f"Compressed images saved to: {compressed_images_dir}")
        return results
    
    def _calculate_patient_metrics(self, processed_slices: List[Dict]) -> Dict:
        """
        Calculate metrics for a patient
        
        Args:
            processed_slices: List of processed slices
            
        Returns:
            Dictionary with calculated metrics
        """
        metrics = {
            'dice_scores': [],
            'iou_scores': [],
            'precision_scores': [],
            'recall_scores': []
        }
        
        for slice_data in processed_slices:
            # Calculate segmentation metrics
            roi_mask = slice_data['roi_mask']
            original_mask = slice_data['original_mask']
            
            # Resize original mask to match ROI mask
            original_mask_resized = cv2.resize(
                original_mask, 
                (roi_mask.shape[1], roi_mask.shape[0])
            )
            
            # Calculate metrics
            slice_metrics = self.metrics_calculator.calculate_segmentation_metrics(
                roi_mask, original_mask_resized
            )
            
            metrics['dice_scores'].append(slice_metrics['dice'])
            metrics['iou_scores'].append(slice_metrics['iou'])
            metrics['precision_scores'].append(slice_metrics['precision'])
            metrics['recall_scores'].append(slice_metrics['recall'])
        
        # Calculate average metrics
        avg_metrics = {
            'avg_dice': np.mean(metrics['dice_scores']),
            'avg_iou': np.mean(metrics['iou_scores']),
            'avg_precision': np.mean(metrics['precision_scores']),
            'avg_recall': np.mean(metrics['recall_scores']),
            'std_dice': np.std(metrics['dice_scores']),
            'std_iou': np.std(metrics['iou_scores']),
            'std_precision': np.std(metrics['precision_scores']),
            'std_recall': np.std(metrics['recall_scores'])
        }
        
        return {**metrics, **avg_metrics}
    
    def save_compressed_images(self, processed_slices: List[Dict], patient_id: str, output_dir: str):
        """
        Save compressed images for a patient
        
        Args:
            processed_slices: List of processed slices
            patient_id: Patient identifier
            output_dir: Output directory
        """
        compressed_dir = Path(output_dir) / 'compressed_images' / patient_id
        compressed_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Saving compressed images for patient {patient_id}...")
        
        for i, slice_data in enumerate(processed_slices):
            # Get ROI and non-ROI images
            roi_image = slice_data['roi_image']
            non_roi_image = slice_data['non_roi_image']
            
            # Convert to uint8 for compression
            roi_uint8 = (roi_image * 255).astype(np.uint8)
            non_roi_uint8 = (non_roi_image * 255).astype(np.uint8)
            
            # Save ROI image with different compression levels
            roi_jpeg_path = compressed_dir / f'roi_slice_{i:03d}_high_quality.jpg'
            roi_png_path = compressed_dir / f'roi_slice_{i:03d}_lossless.png'
            
            # High quality JPEG for ROI
            cv2.imwrite(str(roi_jpeg_path), roi_uint8, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            # Lossless PNG for ROI
            cv2.imwrite(str(roi_png_path), roi_uint8)
            
            # Save non-ROI image with lower quality
            non_roi_jpeg_path = compressed_dir / f'non_roi_slice_{i:03d}_low_quality.jpg'
            non_roi_png_path = compressed_dir / f'non_roi_slice_{i:03d}_compressed.png'
            
            # Lower quality JPEG for non-ROI
            cv2.imwrite(str(non_roi_jpeg_path), non_roi_uint8, [cv2.IMWRITE_JPEG_QUALITY, 60])
            
            # Compressed PNG for non-ROI
            cv2.imwrite(str(non_roi_png_path), non_roi_uint8, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        
        print(f"Compressed images saved to {compressed_dir}")
        return str(compressed_dir)
    
    def process_dataset(self, data_dir: str, max_patients: Optional[int] = None):
        """
        Process entire dataset
        
        Args:
            data_dir: Directory containing BRaTS dataset
            max_patients: Maximum number of patients to process
        """
        print("Starting dataset processing...")
        
        # Get list of patients
        data_path = Path(data_dir)
        patient_dirs = [d for d in data_path.iterdir() if d.is_dir()]
        
        if max_patients:
            patient_dirs = patient_dirs[:max_patients]
        
        print(f"Processing {len(patient_dirs)} patients")
        
        all_results = []
        compression_data = []
        metrics_data = {'dice': [], 'iou': [], 'precision': [], 'recall': []}
        
        for i, patient_dir in enumerate(patient_dirs):
            patient_id = patient_dir.name
            
            # Look for FLAIR and mask files
            flair_file = patient_dir / f"{patient_id}_flair.nii.gz"
            mask_file = patient_dir / f"{patient_id}_seg.nii.gz"
            
            if flair_file.exists() and mask_file.exists():
                try:
                    # Process patient
                    results = self.process_patient(
                        str(flair_file), 
                        str(mask_file), 
                        patient_id
                    )
                    
                    if results['success']:
                        all_results.append(results)
                        compression_data.append(results['compression'])
                        
                        # Collect metrics
                        patient_metrics = results['metrics']
                        metrics_data['dice'].extend(patient_metrics['dice_scores'])
                        metrics_data['iou'].extend(patient_metrics['iou_scores'])
                        metrics_data['precision'].extend(patient_metrics['precision_scores'])
                        metrics_data['recall'].extend(patient_metrics['recall_scores'])
                        
                        print(f"Completed {i+1}/{len(patient_dirs)} patients")
                    else:
                        print(f"Failed to process patient {patient_id}")
                        
                except Exception as e:
                    print(f"Error processing patient {patient_id}: {e}")
            else:
                print(f"Skipping patient {patient_id} - missing files")
        
        # Create visualizations
        print("Creating visualizations...")
        self.visualizer.plot_compression_results(compression_data)
        self.visualizer.create_summary_report(metrics_data, compression_data)
        
        # Save results
        results_path = Path(self.config.OUTPUT_DIR) / 'dataset_results.json'
        with open(results_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        # Save metrics to CSV
        save_metrics_to_csv(metrics_data, str(Path(self.config.OUTPUT_DIR) / 'metrics.csv'))
        
        print(f"Dataset processing completed! Results saved to {self.config.OUTPUT_DIR}")
        return all_results


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='ROI-based Medical Image Compression')
    parser.add_argument('--mode', choices=['train', 'process', 'evaluate'], 
                       default='process', help='Mode to run')
    parser.add_argument('--data_dir', type=str, default='data/brats2020',
                       help='Path to BRaTS dataset')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to trained model (for process/evaluate modes)')
    parser.add_argument('--patient_id', type=str, default=None,
                       help='Specific patient ID to process')
    parser.add_argument('--max_patients', type=int, default=None,
                       help='Maximum number of patients to process')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum number of samples/slices to use for training (useful for flattened h5 datasets)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume training from checkpoint')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = ROIMedicalCompressionPipeline(config)
    
    if args.mode == 'train':
        # Training mode
        print("Starting training mode...")
        pipeline.train_model(args.data_dir, args.resume, max_samples=args.max_samples)
        
    elif args.mode == 'process':
        # Processing mode
        print("Starting processing mode...")
        
        if args.model_path and os.path.exists(args.model_path):
            pipeline.load_trained_model(args.model_path)
        else:
            print("Warning: No trained model loaded. Using random weights.")
        
        if args.patient_id:
            # Process specific patient
            patient_dir = Path(args.data_dir) / args.patient_id
            if patient_dir.exists():
                flair_file = patient_dir / f"{args.patient_id}_flair.nii.gz"
                mask_file = patient_dir / f"{args.patient_id}_seg.nii.gz"
                
                if flair_file.exists() and mask_file.exists():
                    results = pipeline.process_patient(
                        str(flair_file), 
                        str(mask_file), 
                        args.patient_id
                    )
                    print(f"Processing results: {results}")
                else:
                    print(f"Required files not found for patient {args.patient_id}")
            else:
                print(f"Patient directory {patient_dir} not found")
        else:
            # Process entire dataset
            pipeline.process_dataset(args.data_dir, args.max_patients)
    
    elif args.mode == 'evaluate':
        # Evaluation mode
        print("Starting evaluation mode...")
        
        if args.model_path and os.path.exists(args.model_path):
            pipeline.load_trained_model(args.model_path)
            
            # Run evaluation on dataset
            pipeline.process_dataset(args.data_dir, args.max_patients)
        else:
            print("Error: Model path required for evaluation mode")


if __name__ == "__main__":
    main()

