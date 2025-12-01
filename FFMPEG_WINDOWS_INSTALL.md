# FFmpeg Installation Guide for Windows (Multiple Methods)

## Method 1: Direct Download (Recommended)

1. **Download FFmpeg**:
   - Go to https://www.gyan.dev/ffmpeg/builds/
   - Download "release builds" → "ffmpeg-release-essentials.zip"
   - Extract to `C:\ffmpeg`

2. **Add to PATH**:
   - Press `Win + R`, type `sysdm.cpl`, press Enter
   - Click "Environment Variables"
   - Under "System Variables", find and select "Path", click "Edit"
   - Click "New" and add: `C:\ffmpeg\bin`
   - Click "OK" on all dialogs

3. **Restart PowerShell** and test:
   ```powershell
   ffmpeg -version
   ```

## Method 2: Using Winget (Windows Package Manager)

```powershell
winget install ffmpeg
```

## Method 3: Using Scoop

1. **Install Scoop**:
   ```powershell
   Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
   irm get.scoop.sh | iex
   ```

2. **Install FFmpeg**:
   ```powershell
   scoop install ffmpeg
   ```

## Method 4: Manual Installation (Alternative)

1. **Download from official site**:
   - Go to https://ffmpeg.org/download.html
   - Click "Windows" → "Windows builds by BtbN"
   - Download latest build
   - Extract to `C:\ffmpeg`

2. **Add to PATH** (same as Method 1)

## Method 5: Using Conda (if you have Anaconda/Miniconda)

```powershell
conda install -c conda-forge ffmpeg
```

## Quick Test After Installation

```powershell
# Test FFmpeg
ffmpeg -version

# Test our system
python complete_test.py
```

## If FFmpeg Installation Fails

The system works perfectly without FFmpeg! You can still:

1. **Use all segmentation features**
2. **Extract ROI regions**
3. **Calculate metrics**
4. **Train the model**
5. **Process medical images**

Only the final video compression step requires FFmpeg.

## Current System Status

✅ **Working without FFmpeg:**
- UNet brain tumor segmentation
- ROI extraction and processing
- Training and evaluation
- All metrics calculation
- Visualization tools

⚠️ **Requires FFmpeg:**
- HEVC video compression
- Final compression pipeline

The system is fully functional for medical image processing even without FFmpeg!

