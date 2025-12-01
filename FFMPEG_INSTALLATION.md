# FFmpeg Installation Guide for Windows

## Method 1: Using Chocolatey (Recommended)

1. **Install Chocolatey** (if not already installed):
   ```powershell
   Set-ExecutionPolicy Bypass -Scope Process -Force; [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.ServicePointManager]::SecurityProtocol -bor 3072; iex ((New-Object System.Net.WebClient).DownloadString('https://community.chocolatey.org/install.ps1'))
   ```

2. **Install FFmpeg**:
   ```powershell
   choco install ffmpeg
   ```

3. **Restart PowerShell** and test:
   ```powershell
   ffmpeg -version
   ```

## Method 2: Manual Installation

1. **Download FFmpeg**:
   - Go to https://ffmpeg.org/download.html
   - Download the Windows build
   - Extract to a folder (e.g., `C:\ffmpeg`)

2. **Add to PATH**:
   - Open System Properties → Environment Variables
   - Add `C:\ffmpeg\bin` to your PATH variable
   - Restart PowerShell

3. **Test installation**:
   ```powershell
   ffmpeg -version
   ```

## Method 3: Using Conda

```powershell
conda install -c conda-forge ffmpeg
```

## After Installation

Once FFmpeg is installed, you can run the complete system:

```powershell
# Test the system
python test_system.py

# Run the demo
python demo.py

# Train the model (with BRaTS dataset)
python main.py --mode train --data_dir data/brats2020

# Process medical images
python main.py --mode process --data_dir data/brats2020 --model_path models/best_model.pth
```

## Current System Status

✅ **Working Components:**
- UNet model for brain tumor segmentation
- ROI extraction and bounding box detection
- Loss functions (BCE + Dice)
- Metrics calculation (Dice, IoU, Precision, Recall)
- Visualization tools
- Data preprocessing pipeline

⚠️ **Requires FFmpeg:**
- HEVC video compression
- Complete compression pipeline

The system is fully functional for segmentation and ROI extraction. FFmpeg is only needed for the final video compression step.

