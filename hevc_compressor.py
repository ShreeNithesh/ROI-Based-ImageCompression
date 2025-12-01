"""
HEVC Compression module for medical images
Uses ffmpeg for High Efficiency Video Coding compression
"""

import os
import subprocess
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
import json
import time
import warnings
warnings.filterwarnings('ignore')

class HEVCCompressor:
    """Class for HEVC compression of medical image sequences"""
    
    def __init__(self, roi_crf: int = 20, non_roi_crf: int = 40):
        """
        Initialize HEVC compressor
        
        Args:
            roi_crf: CRF value for ROI compression (lower = higher quality)
            non_roi_crf: CRF value for non-ROI compression (higher = lower quality)
        """
        self.roi_crf = roi_crf
        self.non_roi_crf = non_roi_crf
        self.check_ffmpeg()
    
    def check_ffmpeg(self):
        """Check if ffmpeg is available"""
        try:
            result = subprocess.run(['ffmpeg', '-version'], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                print("FFmpeg is available")
            else:
                raise RuntimeError("FFmpeg not found or not working properly")
        except (subprocess.TimeoutExpired, FileNotFoundError):
            raise RuntimeError("FFmpeg not found. Please install FFmpeg to use HEVC compression.")
    
    def create_video_from_frames(self, frames_dir: str, output_video: str, crf: int, 
                               fps: int = 30, preset: str = 'medium') -> bool:
        """
        Create HEVC video from image frames
        
        Args:
            frames_dir: Directory containing image frames
            output_video: Output video file path
            crf: Constant Rate Factor (lower = higher quality)
            fps: Frames per second
            preset: Encoding preset (ultrafast, fast, medium, slow, veryslow)
            
        Returns:
            True if successful, False otherwise
        """
        frames_path = Path(frames_dir)
        if not frames_path.exists():
            print(f"Frames directory {frames_dir} does not exist")
            return False
        
        # Get list of image files
        image_files = sorted(frames_path.glob('*.png'))
        if not image_files:
            print(f"No PNG files found in {frames_dir}")
            return False
        
        # Create temporary file list for ffmpeg
        temp_list_file = frames_path / 'temp_file_list.txt'
        with open(temp_list_file, 'w') as f:
            for img_file in image_files:
                f.write(f"file '{img_file.absolute()}'\n")
                f.write(f"duration 1\n")  # 1 second per frame
        
        try:
            # FFmpeg command for HEVC encoding
            cmd = [
                'ffmpeg',
                '-f', 'concat',
                '-safe', '0',
                '-i', str(temp_list_file),
                '-c:v', 'libx265',  # HEVC encoder
                '-crf', str(crf),
                '-preset', preset,
                '-r', str(fps),
                '-pix_fmt', 'yuv420p',
                '-y',  # Overwrite output file
                str(output_video)
            ]
            
            print(f"Running FFmpeg command: {' '.join(cmd)}")
            
            # Run ffmpeg
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                print(f"Successfully created video: {output_video}")
                return True
            else:
                print(f"FFmpeg error: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            print("FFmpeg command timed out")
            return False
        except Exception as e:
            print(f"Error running FFmpeg: {e}")
            return False
        finally:
            # Clean up temporary file
            if temp_list_file.exists():
                temp_list_file.unlink()
    
    def compress_roi_sequence(self, roi_frames_dir: str, output_dir: str, 
                            patient_id: str = "patient") -> Dict[str, str]:
        """
        Compress ROI sequence with high quality
        
        Args:
            roi_frames_dir: Directory containing ROI frames
            output_dir: Output directory for compressed video
            patient_id: Patient identifier
            
        Returns:
            Dictionary with compression results
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        roi_video_path = output_path / f"{patient_id}_roi_compressed.mp4"
        
        success = self.create_video_from_frames(
            roi_frames_dir, 
            str(roi_video_path), 
            self.roi_crf,
            fps=30,
            preset='medium'
        )
        
        if success:
            # Get file size
            file_size = roi_video_path.stat().st_size / (1024 * 1024)  # MB
            return {
                'success': True,
                'video_path': str(roi_video_path),
                'file_size_mb': file_size,
                'crf': self.roi_crf
            }
        else:
            return {
                'success': False,
                'error': 'Failed to compress ROI sequence'
            }
    
    def compress_non_roi_sequence(self, non_roi_frames_dir: str, output_dir: str, 
                                 patient_id: str = "patient") -> Dict[str, str]:
        """
        Compress non-ROI sequence with lower quality
        
        Args:
            non_roi_frames_dir: Directory containing non-ROI frames
            output_dir: Output directory for compressed video
            patient_id: Patient identifier
            
        Returns:
            Dictionary with compression results
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        non_roi_video_path = output_path / f"{patient_id}_non_roi_compressed.mp4"
        
        success = self.create_video_from_frames(
            non_roi_frames_dir, 
            str(non_roi_video_path), 
            self.non_roi_crf,
            fps=30,
            preset='fast'  # Faster encoding for non-ROI
        )
        
        if success:
            # Get file size
            file_size = non_roi_video_path.stat().st_size / (1024 * 1024)  # MB
            return {
                'success': True,
                'video_path': str(non_roi_video_path),
                'file_size_mb': file_size,
                'crf': self.non_roi_crf
            }
        else:
            return {
                'success': False,
                'error': 'Failed to compress non-ROI sequence'
            }
    
    def compress_combined_sequence(self, roi_frames_dir: str, non_roi_frames_dir: str, 
                                 output_dir: str, patient_id: str = "patient") -> Dict[str, any]:
        """
        Compress both ROI and non-ROI sequences
        
        Args:
            roi_frames_dir: Directory containing ROI frames
            non_roi_frames_dir: Directory containing non-ROI frames
            output_dir: Output directory for compressed videos
            patient_id: Patient identifier
            
        Returns:
            Dictionary with compression results
        """
        results = {
            'patient_id': patient_id,
            'roi_compression': {},
            'non_roi_compression': {},
            'total_size_mb': 0,
            'compression_ratio': 0
        }
        
        # Compress ROI sequence
        print(f"Compressing ROI sequence for {patient_id}...")
        roi_result = self.compress_roi_sequence(roi_frames_dir, output_dir, patient_id)
        results['roi_compression'] = roi_result
        
        # Compress non-ROI sequence
        print(f"Compressing non-ROI sequence for {patient_id}...")
        non_roi_result = self.compress_non_roi_sequence(non_roi_frames_dir, output_dir, patient_id)
        results['non_roi_compression'] = non_roi_result
        
        # Calculate total size
        if roi_result['success'] and non_roi_result['success']:
            results['total_size_mb'] = roi_result['file_size_mb'] + non_roi_result['file_size_mb']
            
            # Calculate compression ratio (assuming original size)
            original_size_mb = self._estimate_original_size(roi_frames_dir, non_roi_frames_dir)
            if original_size_mb > 0:
                results['compression_ratio'] = original_size_mb / results['total_size_mb']
        
        return results
    
    def _estimate_original_size(self, roi_frames_dir: str, non_roi_frames_dir: str) -> float:
        """
        Estimate original size of uncompressed frames
        
        Args:
            roi_frames_dir: Directory containing ROI frames
            non_roi_frames_dir: Directory containing non-ROI frames
            
        Returns:
            Estimated original size in MB
        """
        total_size = 0
        
        # Count ROI frames
        roi_path = Path(roi_frames_dir)
        if roi_path.exists():
            roi_files = list(roi_path.glob('*.png'))
            total_size += len(roi_files) * 0.5  # Estimate 0.5MB per frame
        
        # Count non-ROI frames
        non_roi_path = Path(non_roi_frames_dir)
        if non_roi_path.exists():
            non_roi_files = list(non_roi_path.glob('*.png'))
            total_size += len(non_roi_files) * 0.5  # Estimate 0.5MB per frame
        
        return total_size
    
    def get_video_info(self, video_path: str) -> Dict[str, any]:
        """
        Get information about compressed video
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with video information
        """
        try:
            cmd = [
                'ffprobe',
                '-v', 'quiet',
                '-print_format', 'json',
                '-show_format',
                '-show_streams',
                str(video_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode == 0:
                info = json.loads(result.stdout)
                return {
                    'success': True,
                    'info': info
                }
            else:
                return {
                    'success': False,
                    'error': result.stderr
                }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }


def create_sample_frames(output_dir: str, num_frames: int = 10):
    """
    Create sample frames for testing compression
    
    Args:
        output_dir: Output directory for frames
        num_frames: Number of frames to create
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    roi_frames_dir = output_path / 'roi_frames'
    non_roi_frames_dir = output_path / 'non_roi_frames'
    
    roi_frames_dir.mkdir(exist_ok=True)
    non_roi_frames_dir.mkdir(exist_ok=True)
    
    for i in range(num_frames):
        # Create sample ROI frame (smaller, high detail)
        roi_frame = np.random.rand(128, 128) * 255
        roi_frame = roi_frame.astype(np.uint8)
        roi_path = roi_frames_dir / f'roi_frame_{i:04d}.png'
        cv2.imwrite(str(roi_path), roi_frame)
        
        # Create sample non-ROI frame (larger, lower detail)
        non_roi_frame = np.random.rand(256, 256) * 255
        non_roi_frame = non_roi_frame.astype(np.uint8)
        non_roi_path = non_roi_frames_dir / f'non_roi_frame_{i:04d}.png'
        cv2.imwrite(str(non_roi_path), non_roi_frame)
    
    print(f"Created {num_frames} sample frames in {roi_frames_dir} and {non_roi_frames_dir}")


if __name__ == "__main__":
    # Test HEVC compression
    print("Testing HEVC compression...")
    
    try:
        # Create sample frames
        test_dir = "test_compression"
        create_sample_frames(test_dir, num_frames=5)
        
        # Test compression
        compressor = HEVCCompressor(roi_crf=20, non_roi_crf=40)
        
        roi_frames_dir = f"{test_dir}/roi_frames"
        non_roi_frames_dir = f"{test_dir}/non_roi_frames"
        output_dir = f"{test_dir}/compressed"
        
        # Compress sequences
        results = compressor.compress_combined_sequence(
            roi_frames_dir, non_roi_frames_dir, output_dir, "test_patient"
        )
        
        print("Compression results:")
        print(json.dumps(results, indent=2))
        
        # Get video info
        if results['roi_compression']['success']:
            roi_info = compressor.get_video_info(results['roi_compression']['video_path'])
            print(f"ROI video info: {roi_info}")
        
        print("HEVC compression test completed!")
        
    except Exception as e:
        print(f"Error during compression test: {e}")
        print("Make sure FFmpeg is installed and available in PATH")

