"""
Region of Interest Based Medical Image Compression
Implementation based on the research paper by Utkarsh Prakash Srivastava

This implementation includes:
1. UNet model for brain tumor segmentation
2. ROI extraction and processing
3. HEVC compression for medical images
4. Evaluation metrics and visualization
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import nibabel as nib
import cv2
import matplotlib.pyplot as plt
# from sklearn.metrics import dice_score  # Not available in sklearn
import json
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class Config:
    """Configuration class for the ROI compression system"""
    
    # Data parameters
    IMAGE_SIZE = 128
    BATCH_SIZE = 8
    NUM_EPOCHS = 81
    LEARNING_RATE = 0.001
    
    # Model parameters
    NUM_CHANNELS = 1  # For grayscale medical images
    NUM_CLASSES = 1   # Binary segmentation
    
    # Compression parameters
    ROI_CRF = 20      # Higher quality for ROI
    NON_ROI_CRF = 40  # Lower quality for non-ROI
    
    # Paths
    DATA_DIR = "data/brats2020"
    MODEL_SAVE_DIR = "models"
    OUTPUT_DIR = "output"
    # Limit dataset samples for quick runs (reduced for faster training)
    MAX_SAMPLES = 50  # Reduced from None to 50 for faster training
    
    def __init__(self):
        # Create directories
        for dir_path in [self.DATA_DIR, self.MODEL_SAVE_DIR, self.OUTPUT_DIR]:
            os.makedirs(dir_path, exist_ok=True)

config = Config()
