# Region of Interest Based Medical Image Compression

This implementation provides a complete pipeline for ROI-based medical image compression using UNet segmentation and HEVC compression, as described in the research paper by Utkarsh Prakash Srivastava.

## Overview

The system implements the following components:

1. **UNet Segmentation**: Deep learning model for brain tumor segmentation
2. **ROI Extraction**: Identifies and extracts regions of interest from medical images
3. **HEVC Compression**: High Efficiency Video Coding for medical image compression
4. **Evaluation Metrics**: Comprehensive evaluation of segmentation and compression performance

## Features

- ✅ UNet model implementation for brain tumor segmentation
- ✅ BRaTS 2020 dataset support with NIfTI file handling
- ✅ ROI extraction with bounding box detection
- ✅ HEVC compression using ffmpeg
- ✅ Comprehensive evaluation metrics (Dice, IoU, PSNR, SSIM)
- ✅ Visualization tools for results analysis
- ✅ Training pipeline with TensorBoard logging
- ✅ Configurable compression parameters

## Installation

### Prerequisites

1. **Python 3.8+**
2. **FFmpeg** (for HEVC compression)
3. **CUDA** (optional, for GPU acceleration)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Install FFmpeg

**Windows:**
```bash
# Using chocolatey
choco install ffmpeg

# Or download from https://ffmpeg.org/download.html
```

**Linux:**
```bash
sudo apt update
sudo apt install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

## Dataset Setup

### BRaTS 2020 Dataset

1. Download the BRaTS 2020 dataset from the official website
2. Extract the dataset to `data/brats2020/`
3. Ensure the directory structure is:
   ```
   data/brats2020/
   ├── BraTS20_Training_001/
   │   ├── BraTS20_Training_001_flair.nii.gz
   │   ├── BraTS20_Training_001_seg.nii.gz
   │   └── ...
   ├── BraTS20_Training_002/
   │   └── ...
   ```

## Usage

### 1. Training the Model

Train the UNet model on the BRaTS dataset:

```bash
python main.py --mode train --data_dir data/brats2020
```

**Training Parameters:**
- `--data_dir`: Path to BRaTS dataset
- `--resume`: Resume training from checkpoint (optional)

### 2. Processing Medical Images

Process medical images with ROI extraction and compression:

```bash
# Process specific patient
python main.py --mode process --data_dir data/brats2020 --model_path models/best_model.pth --patient_id BraTS20_Training_001

# Process entire dataset
python main.py --mode process --data_dir data/brats2020 --model_path models/best_model.pth --max_patients 10
```

**Processing Parameters:**
- `--model_path`: Path to trained model
- `--patient_id`: Specific patient to process
- `--max_patients`: Maximum number of patients to process

### 3. Evaluation

Run comprehensive evaluation on the dataset:

```bash
python main.py --mode evaluate --data_dir data/brats2020 --model_path models/best_model.pth
```

## Configuration

Edit `config.py` to modify system parameters:

```python
class Config:
    # Data parameters
    IMAGE_SIZE = 128
    BATCH_SIZE = 8
    NUM_EPOCHS = 81
    LEARNING_RATE = 0.001
    
    # Compression parameters
    ROI_CRF = 20      # Higher quality for ROI
    NON_ROI_CRF = 40  # Lower quality for non-ROI
    
    # Paths
    DATA_DIR = "data/brats2020"
    MODEL_SAVE_DIR = "models"
    OUTPUT_DIR = "output"
```

## Output Structure

The system generates the following outputs:

```
output/
├── training_history.png          # Training curves
├── training_history.json         # Training metrics
├── dataset_results.json          # Overall results
├── metrics.csv                   # Detailed metrics
├── Patient_001/
│   ├── frames/
│   │   ├── roi_frames/           # ROI image frames
│   │   └── non_roi_frames/       # Non-ROI image frames
│   ├── compressed/
│   │   ├── Patient_001_roi_compressed.mp4
│   │   └── Patient_001_non_roi_compressed.mp4
│   └── results.json              # Patient-specific results
└── compression_results.png       # Compression analysis
```

## Key Components

### 1. UNet Model (`unet_model.py`)
- Implements the UNet architecture for medical image segmentation
- Supports skip connections and multi-scale feature extraction
- Configurable input/output channels

### 2. Data Loader (`data_loader.py`)
- Handles BRaTS 2020 dataset loading
- NIfTI file processing and preprocessing
- Data augmentation for training
- Slice extraction from 3D volumes

### 3. Training Pipeline (`trainer.py`)
- Combined BCE and Dice loss
- Adam optimizer with learning rate scheduling
- TensorBoard logging
- Model checkpointing

### 4. ROI Extraction (`roi_extractor.py`)
- Bounding box detection from segmentation masks
- ROI centering and resizing
- Non-ROI region processing

### 5. HEVC Compression (`hevc_compressor.py`)
- FFmpeg-based HEVC encoding
- Different quality settings for ROI and non-ROI
- Video frame generation from image sequences

### 6. Evaluation (`evaluation.py`)
- Segmentation metrics (Dice, IoU, Precision, Recall)
- Compression metrics (compression ratio, file sizes)
- Image quality metrics (PSNR, SSIM)
- Comprehensive visualization tools

## Results

The system achieves the following performance metrics as described in the paper:

- **Segmentation**: Dice coefficient ~0.15 (validation)
- **Compression**: ~6.89x compression ratio
- **Quality**: High-quality preservation of ROI regions

## Troubleshooting

### Common Issues

1. **FFmpeg not found**
   - Ensure FFmpeg is installed and in PATH
   - Test with: `ffmpeg -version`

2. **CUDA out of memory**
   - Reduce batch size in config
   - Use CPU: Set `device = torch.device('cpu')`

3. **Dataset not found**
   - Verify BRaTS dataset path
   - Check file naming convention

4. **Model loading errors**
   - Ensure model checkpoint exists
   - Check model architecture compatibility

### Performance Tips

1. **GPU Acceleration**: Use CUDA for faster training
2. **Batch Size**: Adjust based on available memory
3. **Data Loading**: Use multiple workers for faster data loading
4. **Compression**: Adjust CRF values based on quality requirements

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{srivastava2023roi,
  title={Region of Interest Based Medical Image Compression},
  author={Srivastava, Utkarsh Prakash},
  journal={JUACEP Independent Research Report},
  year={2023},
  institution={Nagoya University, Japan}
}
```

## License

This implementation is provided for research purposes. Please ensure compliance with the BRaTS dataset license and FFmpeg licensing terms.

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## Contact

For questions or support, please refer to the original paper or create an issue in this repository.

