"""
Demo script for ROI-based medical image compression
Shows compressed image output functionality
"""

import os
import sys
import torch
import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def create_sample_medical_image():
    """Create a sample medical image for demonstration"""
    # Create a 256x256 medical image simulation
    image = np.zeros((256, 256), dtype=np.float32)
    
    # Add brain-like structure
    center = (128, 128)
    y, x = np.ogrid[:256, :256]
    
    # Create brain outline
    brain_mask = ((x - center[0])**2 + (y - center[1])**2) < 100**2
    image[brain_mask] = np.random.normal(0.3, 0.1, np.sum(brain_mask))
    
    # Add tumor region (ROI)
    tumor_center = (100, 150)
    tumor_mask = ((x - tumor_center[0])**2 + (y - tumor_center[1])**2) < 30**2
    image[tumor_mask] = np.random.normal(0.8, 0.1, np.sum(tumor_mask))
    
    # Add some noise
    image += np.random.normal(0, 0.05, image.shape)
    
    # Normalize to [0, 1]
    image = np.clip(image, 0, 1)
    
    return image

def create_sample_mask():
    """Create a sample mask for the tumor region"""
    mask = np.zeros((256, 256), dtype=np.float32)
    
    # Add tumor region
    center = (100, 150)
    y, x = np.ogrid[:256, :256]
    tumor_mask = ((x - center[0])**2 + (y - center[1])**2) < 30**2
    mask[tumor_mask] = 1.0
    
    return mask

def demonstrate_compression():
    """Demonstrate different compression methods"""
    print("=" * 60)
    print("ROI-based Medical Image Compression Demo")
    print("=" * 60)
    
    # Create sample data
    print("\n1. Creating sample medical image...")
    image = create_sample_medical_image()
    mask = create_sample_mask()
    
    print(f"   [OK] Image shape: {image.shape}")
    print(f"   [OK] Image range: [{image.min():.3f}, {image.max():.3f}]")
    print(f"   [OK] Tumor pixels: {np.sum(mask > 0)}")
    
    # Create ROI and non-ROI regions
    print("\n2. Extracting ROI and non-ROI regions...")
    
    # Find bounding box of tumor
    coords = np.where(mask > 0)
    if len(coords[0]) > 0:
        y_min, y_max = coords[0].min(), coords[0].max()
        x_min, x_max = coords[1].min(), coords[1].max()
        
        # Add padding
        padding = 20
        y_min = max(0, y_min - padding)
        y_max = min(image.shape[0], y_max + padding)
        x_min = max(0, x_min - padding)
        x_max = min(image.shape[1], x_max + padding)
        
        # Extract ROI region
        roi_image = image[y_min:y_max, x_min:x_max]
        roi_mask = mask[y_min:y_max, x_min:x_max]
        
        # Create non-ROI region (rest of the image)
        non_roi_image = image.copy()
        non_roi_image[y_min:y_max, x_min:x_max] = 0  # Remove ROI from non-ROI
        
        print(f"   [OK] ROI region: {roi_image.shape}")
        print(f"   [OK] Non-ROI region: {non_roi_image.shape}")
        print(f"   [OK] Bounding box: ({x_min}, {y_min}) to ({x_max}, {y_max})")
    else:
        print("   [WARNING] No tumor region found, using full image")
        roi_image = image
        roi_mask = mask
        non_roi_image = image
    
    # Create output directory
    output_dir = Path("demo_output")
    output_dir.mkdir(exist_ok=True)
    
    # Convert to uint8 for compression
    image_uint8 = (image * 255).astype(np.uint8)
    roi_uint8 = (roi_image * 255).astype(np.uint8)
    non_roi_uint8 = (non_roi_image * 255).astype(np.uint8)
    
    print("\n3. Testing different compression methods...")
    
    # Original image size
    original_size = image.nbytes
    print(f"   [INFO] Original image size: {original_size:,} bytes")
    
    # Test different compression methods
    compression_results = {}
    
    # 1. High quality JPEG for ROI (medical quality)
    roi_high_quality_path = output_dir / "roi_high_quality.jpg"
    cv2.imwrite(str(roi_high_quality_path), roi_uint8, [cv2.IMWRITE_JPEG_QUALITY, 95])
    roi_hq_size = roi_high_quality_path.stat().st_size
    compression_results['roi_high_quality'] = roi_hq_size
    
    # 2. Lossless PNG for ROI
    roi_lossless_path = output_dir / "roi_lossless.png"
    cv2.imwrite(str(roi_lossless_path), roi_uint8)
    roi_lossless_size = roi_lossless_path.stat().st_size
    compression_results['roi_lossless'] = roi_lossless_size
    
    # 3. Lower quality JPEG for non-ROI
    non_roi_low_quality_path = output_dir / "non_roi_low_quality.jpg"
    cv2.imwrite(str(non_roi_low_quality_path), non_roi_uint8, [cv2.IMWRITE_JPEG_QUALITY, 60])
    non_roi_lq_size = non_roi_low_quality_path.stat().st_size
    compression_results['non_roi_low_quality'] = non_roi_lq_size
    
    # 4. Compressed PNG for non-ROI
    non_roi_compressed_path = output_dir / "non_roi_compressed.png"
    cv2.imwrite(str(non_roi_compressed_path), non_roi_uint8, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    non_roi_compressed_size = non_roi_compressed_path.stat().st_size
    compression_results['non_roi_compressed'] = non_roi_compressed_size
    
    # 5. Standard compression for comparison
    standard_jpeg_path = output_dir / "standard_compression.jpg"
    cv2.imwrite(str(standard_jpeg_path), image_uint8, [cv2.IMWRITE_JPEG_QUALITY, 80])
    standard_size = standard_jpeg_path.stat().st_size
    compression_results['standard'] = standard_size
    
    print("\n4. Compression Results:")
    print("   " + "-" * 50)
    for method, size in compression_results.items():
        ratio = original_size / size if size > 0 else 0
        print(f"   {method:20s}: {size:8,} bytes (ratio: {ratio:.2f}x)")
    
    # Calculate total compression
    total_roi_size = roi_hq_size + roi_lossless_size
    total_non_roi_size = non_roi_lq_size + non_roi_compressed_size
    total_compressed_size = total_roi_size + total_non_roi_size
    
    print(f"\n   Total ROI size: {total_roi_size:,} bytes")
    print(f"   Total non-ROI size: {total_non_roi_size:,} bytes")
    print(f"   Total compressed size: {total_compressed_size:,} bytes")
    print(f"   Overall compression ratio: {original_size / total_compressed_size:.2f}x")
    
    # Create visualization
    print("\n5. Creating visualization...")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original image
    axes[0, 0].imshow(image, cmap='gray')
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # ROI region
    axes[0, 1].imshow(roi_image, cmap='gray')
    axes[0, 1].set_title('ROI Region')
    axes[0, 1].axis('off')
    
    # Non-ROI region
    axes[0, 2].imshow(non_roi_image, cmap='gray')
    axes[0, 2].set_title('Non-ROI Region')
    axes[0, 2].axis('off')
    
    # Load and display compressed images
    roi_hq_img = cv2.imread(str(roi_high_quality_path), cv2.IMREAD_GRAYSCALE)
    non_roi_lq_img = cv2.imread(str(non_roi_low_quality_path), cv2.IMREAD_GRAYSCALE)
    standard_img = cv2.imread(str(standard_jpeg_path), cv2.IMREAD_GRAYSCALE)
    
    axes[1, 0].imshow(roi_hq_img, cmap='gray')
    axes[1, 0].set_title(f'ROI High Quality\n({roi_hq_size:,} bytes)')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(non_roi_lq_img, cmap='gray')
    axes[1, 1].set_title(f'Non-ROI Low Quality\n({non_roi_lq_size:,} bytes)')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(standard_img, cmap='gray')
    axes[1, 2].set_title(f'Standard Compression\n({standard_size:,} bytes)')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'compression_demo.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   [OK] Visualization saved to {output_dir / 'compression_demo.png'}")
    
    # Save results to JSON
    results = {
        'original_size': int(original_size),
        'compression_results': {k: int(v) for k, v in compression_results.items()},
        'total_compressed_size': int(total_compressed_size),
        'overall_compression_ratio': float(original_size / total_compressed_size)
    }
    
    import json
    with open(output_dir / 'compression_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"   [OK] Results saved to {output_dir / 'compression_results.json'}")
    
    print("\n" + "=" * 60)
    print("[SUCCESS] Compression demo completed!")
    print("=" * 60)
    print(f"\nOutput files saved to: {output_dir}")
    print("Files created:")
    for file in output_dir.glob('*'):
        print(f"  - {file.name}")
    
    return results

if __name__ == "__main__":
    print("Starting ROI-based Medical Image Compression Demo...")
    
    try:
        results = demonstrate_compression()
        print(f"\nDemo completed successfully!")
        print(f"Overall compression ratio: {results['overall_compression_ratio']:.2f}x")
        
    except Exception as e:
        print(f"\n[ERROR] Demo failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
