"""Generate MRI slice images (grayscale and overlay) from dataset files.

This script supports HDF5 (.h5) slice files and NIfTI volumes (.nii, .nii.gz).
It will pick a reasonable default file from `data/brats2020/` if none is provided.

Usage examples:
  python generate_mri_image.py
  python generate_mri_image.py --file "data/brats2020/volume_1_slice_100.h5" --overlay
  python generate_mri_image.py --file "data/brats2020/BraTS20_Training_001/BraTS20_Training_001_flair.nii.gz" --slice 50 --overlay
"""

import argparse
from pathlib import Path
import sys
import os

try:
    import h5py
    import numpy as np
except Exception:
    print('Required packages missing: h5py, numpy')
    sys.exit(1)

try:
    import nibabel as nib
except Exception:
    nib = None

try:
    import cv2
except Exception:
    cv2 = None

from typing import Optional


def find_default_file(data_dir: Path) -> Optional[Path]:
    # Prefer .h5 files in data_dir
    for ext in ('*.h5', '*.nii', '*.nii.gz'):
        files = sorted(data_dir.glob(ext))
        if files:
            return files[0]

    # Search patient subdirs for NIfTI
    for d in sorted(data_dir.iterdir()):
        if d.is_dir():
            for ext in ('*_flair.nii.gz', '*_flair.nii', '*_seg.nii.gz'):
                found = list(d.glob(ext))
                if found:
                    return found[0]
    return None


def load_h5_slice(path: Path):
    """Load an HDF5 slice file. Returns (image, mask_or_none)."""
    with h5py.File(str(path), 'r') as f:
        keys = list(f.keys())
        # heuristics: look for 'image' and 'mask' or first dataset
        image = None
        mask = None
        if 'image' in f:
            image = np.array(f['image'])
        elif 'flair' in f:
            image = np.array(f['flair'])
        else:
            # take first numeric dataset
            for k in keys:
                try:
                    arr = np.array(f[k])
                    if np.issubdtype(arr.dtype, np.number):
                        image = arr
                        break
                except Exception:
                    continue

        # mask heuristics
        for k in ('mask', 'seg', 'segmentation'):
            if k in f:
                mask = np.array(f[k])
                break

        return image, mask


def load_nifti_slice(path: Path, slice_idx: Optional[int] = None):
    img = nib.load(str(path))
    vol = img.get_fdata()
    # If 3D volume, choose slice
    if vol.ndim == 3:
        z = slice_idx if slice_idx is not None else vol.shape[2] // 2
        slice_img = vol[:, :, int(z)]
        return slice_img
    elif vol.ndim == 2:
        return vol
    else:
        return None


def normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    if img is None:
        return None
    arr = img.astype(np.float64)
    arr = np.nan_to_num(arr)
    mn = arr.min()
    mx = arr.max()
    if mx <= mn:
        out = np.zeros_like(arr, dtype=np.uint8)
    else:
        out = ((arr - mn) / (mx - mn) * 255.0).astype(np.uint8)
    return out


def save_images(base_name: Path, image_u8: np.ndarray, mask: Optional[np.ndarray], overlay: bool):
    out_dir = Path('demo_output')
    out_dir.mkdir(parents=True, exist_ok=True)

    gray_path = out_dir / f"{base_name.stem}_gray.png"
    if cv2 is not None:
        cv2.imwrite(str(gray_path), image_u8)
    else:
        # fallback using imageio
        try:
            import imageio
            imageio.imwrite(str(gray_path), image_u8)
        except Exception as e:
            print('Could not save image:', e)

    print(f'Saved grayscale image: {gray_path}')

    if overlay and mask is not None:
        mask_u8 = normalize_to_uint8(mask)
        # create color overlay: convert gray to BGR
        if image_u8.ndim == 2:
            img_bgr = cv2.cvtColor(image_u8, cv2.COLOR_GRAY2BGR) if cv2 is not None else np.stack([image_u8]*3, -1)
        else:
            img_bgr = image_u8

        # create red mask
        red = np.zeros_like(img_bgr)
        red[:, :, 2] = mask_u8

        # blend
        alpha = 0.5
        overlay_img = (img_bgr * (1 - alpha) + red * alpha).astype(np.uint8)

        overlay_path = out_dir / f"{base_name.stem}_overlay.png"
        if cv2 is not None:
            cv2.imwrite(str(overlay_path), overlay_img)
        else:
            import imageio
            imageio.imwrite(str(overlay_path), overlay_img)

        print(f'Saved overlay image: {overlay_path}')


def main():
    parser = argparse.ArgumentParser(description='Generate MRI slice images from dataset files')
    parser.add_argument('--file', '-f', type=str, default=None, help='Path to .h5 or .nii file')
    parser.add_argument('--slice', '-s', type=int, default=None, help='Slice index for NIfTI volumes')
    parser.add_argument('--overlay', action='store_true', help='Create overlay image with mask if available')

    args = parser.parse_args()

    data_dir = Path('data/brats2020')
    file_path = Path(args.file) if args.file else find_default_file(data_dir)

    if file_path is None or not file_path.exists():
        print('No suitable file found in data/brats2020. Please provide --file path to an .h5 or .nii file.')
        sys.exit(1)

    print(f'Using file: {file_path}')

    if file_path.suffix in ('.h5',):
        image, mask = load_h5_slice(file_path)
        if image is None:
            print('Could not find numeric image dataset in HDF5 file')
            sys.exit(1)

        # If mask shape equals image shape or broadcastable, keep it; else set None
        if mask is not None and mask.shape != image.shape:
            # try to squeeze or pick first channel
            try:
                if mask.ndim > image.ndim:
                    mask = np.squeeze(mask)
            except Exception:
                mask = None

        img_u8 = normalize_to_uint8(image)
        save_images(file_path, img_u8, mask, args.overlay)

    elif file_path.suffix in ('.nii', '.gz') or file_path.suffixes[-1] in ('.nii', '.gz'):
        if nib is None:
            print('nibabel not available. Install nibabel to read NIfTI files: pip install nibabel')
            sys.exit(1)

        slice_img = load_nifti_slice(file_path, args.slice)
        if slice_img is None:
            print('Could not extract slice from NIfTI file')
            sys.exit(1)

        img_u8 = normalize_to_uint8(slice_img)
        save_images(file_path, img_u8, None, False)
    else:
        print('Unsupported file type:', file_path.suffix)


if __name__ == '__main__':
    main()
