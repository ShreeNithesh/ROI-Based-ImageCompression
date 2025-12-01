"""
Test script for ROI-based medical image compression system
Verifies that all components work correctly
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def test_imports():
    """Test that all modules can be imported"""
    print("Testing imports...")
    
    try:
        from config import config
        print("[OK] Config imported successfully")
        
        from unet_model import create_model
        print("[OK] UNet model imported successfully")
        
        from data_loader import BratsDataset, create_data_loaders
        print("[OK] Data loader imported successfully")
        
        from trainer import Trainer, CombinedLoss, calculate_dice_coefficient
        print("[OK] Trainer imported successfully")
        
        from roi_extractor import ROIExtractor, VolumeProcessor
        print("[OK] ROI extractor imported successfully")
        
        from hevc_compressor import HEVCCompressor
        print("[OK] HEVC compressor imported successfully")
        
        from evaluation import MetricsCalculator, Visualizer
        print("[OK] Evaluation tools imported successfully")
        
        from main import ROIMedicalCompressionPipeline
        print("[OK] Main pipeline imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"[ERROR] Import error: {e}")
        return False

def test_model_creation():
    """Test UNet model creation"""
    print("\nTesting UNet model creation...")
    
    try:
        from unet_model import create_model
        
        model = create_model(n_channels=1, n_classes=1)
        
        # Test forward pass
        dummy_input = torch.randn(1, 1, 128, 128)
        output = model(dummy_input)
        
        assert output.shape == (1, 1, 128, 128), f"Expected shape (1, 1, 128, 128), got {output.shape}"
        
        print(f"[OK] Model created successfully")
        print(f"[OK] Forward pass successful: {output.shape}")
        print(f"[OK] Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        return True
        
    except Exception as e:
        print(f"[ERROR] Model creation error: {e}")
        return False

def test_loss_functions():
    """Test loss functions"""
    print("\nTesting loss functions...")
    
    try:
        from trainer import CombinedLoss, calculate_dice_coefficient, calculate_iou
        
        criterion = CombinedLoss()
        
        # Create dummy data
        dummy_pred = torch.randn(2, 1, 128, 128)
        dummy_target = torch.randint(0, 2, (2, 1, 128, 128)).float()
        
        # Test loss calculation
        loss = criterion(dummy_pred, dummy_target)
        assert loss.item() > 0, "Loss should be positive"
        
        # Test metrics
        dice = calculate_dice_coefficient(dummy_pred, dummy_target)
        iou = calculate_iou(dummy_pred, dummy_target)
        
        print(f"[OK] Loss calculation successful: {loss.item():.4f}")
        print(f"[OK] Dice coefficient: {dice:.4f}")
        print(f"[OK] IoU: {iou:.4f}")
        
        return True
        
    except Exception as e:
        print(f"[ERROR] Loss function error: {e}")
        return False

def test_roi_extraction():
    """Test ROI extraction"""
    print("\nTesting ROI extraction...")
    
    try:
        from roi_extractor import ROIExtractor
        
        roi_extractor = ROIExtractor(target_size=128, padding=10)
        
        # Create dummy data
        dummy_image = np.random.rand(256, 256).astype(np.float32)
        dummy_mask = np.zeros((256, 256), dtype=np.float32)
        
        # Add a rectangular ROI
        dummy_mask[100:150, 100:150] = 1.0
        
        # Test ROI extraction
        processed_slice = roi_extractor.process_slice(dummy_image, dummy_mask)
        
        assert 'roi_image' in processed_slice, "ROI image not found in results"
        assert 'roi_mask' in processed_slice, "ROI mask not found in results"
        assert 'bounding_box' in processed_slice, "Bounding box not found in results"
        
        print(f"[OK] ROI extraction successful")
        print(f"[OK] ROI image shape: {processed_slice['roi_image'].shape}")
        print(f"[OK] Bounding box: {processed_slice['bounding_box']}")
        
        return True
        
    except Exception as e:
        print(f"[ERROR] ROI extraction error: {e}")
        return False

def test_metrics_calculation():
    """Test metrics calculation"""
    print("\nTesting metrics calculation...")
    
    try:
        from evaluation import MetricsCalculator
        
        calculator = MetricsCalculator()
        
        # Create dummy data
        dummy_pred = np.random.rand(128, 128)
        dummy_target = np.random.randint(0, 2, (128, 128)).astype(np.float32)
        
        # Test segmentation metrics
        metrics = calculator.calculate_segmentation_metrics(dummy_pred, dummy_target)
        
        required_metrics = ['dice', 'iou', 'precision', 'recall', 'sensitivity', 'specificity']
        for metric in required_metrics:
            assert metric in metrics, f"Metric {metric} not found"
            assert 0 <= metrics[metric] <= 1, f"Metric {metric} out of range: {metrics[metric]}"
        
        # Test compression metrics
        comp_metrics = calculator.calculate_compression_metrics(100.0, 20.0)
        
        assert 'compression_ratio' in comp_metrics, "Compression ratio not found"
        assert comp_metrics['compression_ratio'] == 5.0, f"Expected compression ratio 5.0, got {comp_metrics['compression_ratio']}"
        
        print(f"[OK] Metrics calculation successful")
        print(f"[OK] Dice: {metrics['dice']:.4f}")
        print(f"[OK] IoU: {metrics['iou']:.4f}")
        print(f"[OK] Compression ratio: {comp_metrics['compression_ratio']:.2f}")
        
        return True
        
    except Exception as e:
        print(f"[ERROR] Metrics calculation error: {e}")
        return False

def test_hevc_compressor():
    """Test HEVC compressor (without actual compression)"""
    print("\nTesting HEVC compressor...")
    
    try:
        from hevc_compressor import HEVCCompressor, create_sample_frames
        
        # Test compressor initialization
        compressor = HEVCCompressor(roi_crf=20, non_roi_crf=40)
        
        print(f"[OK] HEVC compressor initialized successfully")
        print(f"[OK] ROI CRF: {compressor.roi_crf}")
        print(f"[OK] Non-ROI CRF: {compressor.non_roi_crf}")
        
        # Test sample frame creation
        test_dir = "test_frames"
        create_sample_frames(test_dir, num_frames=3)
        
        # Check if frames were created
        frames_path = Path(test_dir)
        roi_frames = list((frames_path / 'roi_frames').glob('*.png'))
        non_roi_frames = list((frames_path / 'non_roi_frames').glob('*.png'))
        
        assert len(roi_frames) == 3, f"Expected 3 ROI frames, got {len(roi_frames)}"
        assert len(non_roi_frames) == 3, f"Expected 3 non-ROI frames, got {len(non_roi_frames)}"
        
        print(f"[OK] Sample frames created successfully")
        print(f"[OK] ROI frames: {len(roi_frames)}")
        print(f"[OK] Non-ROI frames: {len(non_roi_frames)}")
        
        # Clean up test files
        import shutil
        if os.path.exists(test_dir):
            shutil.rmtree(test_dir)
        
        return True
        
    except Exception as e:
        print(f"[ERROR] HEVC compressor error: {e}")
        return False

def test_pipeline_initialization():
    """Test pipeline initialization"""
    print("\nTesting pipeline initialization...")
    
    try:
        from main import ROIMedicalCompressionPipeline
        from config import config
        
        pipeline = ROIMedicalCompressionPipeline(config)
        
        assert pipeline.device is not None, "Device not initialized"
        assert pipeline.roi_extractor is not None, "ROI extractor not initialized"
        assert pipeline.hevc_compressor is not None, "HEVC compressor not initialized"
        assert pipeline.metrics_calculator is not None, "Metrics calculator not initialized"
        
        print(f"[OK] Pipeline initialized successfully")
        print(f"[OK] Device: {pipeline.device}")
        print(f"[OK] Components initialized: {len([pipeline.roi_extractor, pipeline.hevc_compressor, pipeline.metrics_calculator])}")
        
        return True
        
    except Exception as e:
        print(f"[ERROR] Pipeline initialization error: {e}")
        return False

def run_all_tests():
    """Run all tests"""
    print("=" * 60)
    print("ROI Medical Image Compression - System Tests")
    print("=" * 60)
    
    tests = [
        test_imports,
        test_model_creation,
        test_loss_functions,
        test_roi_extraction,
        test_metrics_calculation,
        test_hevc_compressor,
        test_pipeline_initialization
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"[ERROR] Test {test.__name__} failed with exception: {e}")
    
    print("\n" + "=" * 60)
    print(f"Test Results: {passed}/{total} tests passed")
    print("=" * 60)
    
    if passed == total:
        print("[SUCCESS] All tests passed! System is ready to use.")
        return True
    else:
        print("[FAILED] Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
