"""
Data preprocessing pipeline for BRaTS 2020 dataset
Handles NIfTI file loading, preprocessing, and augmentation
"""

import os
import torch
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Try to import h5py once to avoid repeated import errors during iteration
try:
    import h5py  # type: ignore
    _HAS_H5PY = True
except Exception:
    h5py = None  # type: ignore
    _HAS_H5PY = False
    print("h5py is not installed. To load .h5 data please install it: pip install h5py")

class BratsDataset(Dataset):
    """
    Dataset class for BRaTS 2020 brain tumor segmentation
    """
    
    def __init__(self, data_dir, image_size=128, mode='train', transform=None):
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.mode = mode
        self.transform = transform
        
        # Support two layouts:
        # 1) BRaTS directory structure with patient subfolders containing NIfTI files
        # 2) Flattened directory of pre-extracted HDF5 slice files (volume_X_slice_Y.h5)
        if any(p.suffix == '.h5' for p in self.data_dir.iterdir()):
            # We'll treat each .h5 file as a "slice" entry
            self.patient_dirs = []
            self.data_pairs = self._prepare_h5_pairs()
        else:
            # Get list of patient directories
            self.patient_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
            # Prepare data pairs
            self.data_pairs = self._prepare_data_pairs()
        
    def _prepare_data_pairs(self):
        """Prepare image-mask pairs from BRaTS dataset"""
        data_pairs = []
        
        for patient_dir in self.patient_dirs:
            # Look for FLAIR sequence and corresponding mask
            flair_file = patient_dir / f"{patient_dir.name}_flair.nii.gz"
            mask_file = patient_dir / f"{patient_dir.name}_seg.nii.gz"
            
            if flair_file.exists() and mask_file.exists():
                data_pairs.append({
                    'flair': str(flair_file),
                    'mask': str(mask_file),
                    'patient_id': patient_dir.name
                })
        
        print(f"Found {len(data_pairs)} valid data pairs")
        return data_pairs

    def _prepare_h5_pairs(self):
        """Prepare data pairs from a flattened directory of .h5 slice files
        Expected h5 files to contain datasets named 'image' and 'mask' or similar.
        """
        data_pairs = []
        for p in sorted(self.data_dir.iterdir()):
            if p.suffix != '.h5':
                continue
            data_pairs.append({'h5_path': str(p), 'patient_id': p.stem})
        print(f"Found {len(data_pairs)} h5 slice files")
        return data_pairs
    
    def _load_nifti(self, file_path):
        """Load NIfTI file and return numpy array"""
        try:
            nifti_img = nib.load(file_path)
            data = nifti_img.get_fdata()
            return data
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None

    def _load_h5(self, file_path):
        """Load h5 file and try to extract image and mask arrays."""
        # If h5py is not available, silently return None so caller can
        # provide a dummy sample. We already printed a single warning at
        # module import time to avoid spamming the console during long
        # dataset iterations.
        if not _HAS_H5PY:
            return None, None

        try:
            with h5py.File(file_path, 'r') as f:
                # heuristics: look for typical keys
                if 'image' in f:
                    image = f['image'][()]
                elif 'flair' in f:
                    image = f['flair'][()]
                else:
                    # try first dataset
                    key = list(f.keys())[0]
                    image = f[key][()]

                # mask may be stored as 'mask' or 'seg'
                mask = None
                for k in ['mask', 'seg', 'segmentation']:
                    if k in f:
                        mask = f[k][()]
                        break

                return image, mask
        except Exception as e:
            print(f"Error loading h5 {file_path}: {e}")
            return None, None
    
    def _normalize_image(self, image):
        """Normalize image to [0, 1] range"""
        # Remove background (very low intensity values)
        image = np.clip(image, 0, np.percentile(image, 99))
        
        # Normalize to [0, 1]
        if image.max() > image.min():
            image = (image - image.min()) / (image.max() - image.min())
        
        return image
    
    def _extract_slices(self, volume, mask_volume):
        """Extract 2D slices from 3D volume"""
        slices = []
        masks = []
        
        # Get middle slices (skip first and last few slices)
        start_slice = volume.shape[2] // 4
        end_slice = 3 * volume.shape[2] // 4
        
        for i in range(start_slice, end_slice):
            slice_img = volume[:, :, i]
            slice_mask = mask_volume[:, :, i]
            
            # Skip slices with no tumor
            if np.sum(slice_mask) > 0:
                # Resize to target size
                slice_img = cv2.resize(slice_img, (self.image_size, self.image_size))
                slice_mask = cv2.resize(slice_mask, (self.image_size, self.image_size))
                
                # Normalize image
                slice_img = self._normalize_image(slice_img)
                
                # Convert mask to binary (any tumor region)
                slice_mask = (slice_mask > 0).astype(np.float32)
                
                slices.append(slice_img)
                masks.append(slice_mask)
        
        return slices, masks
    
    def __len__(self):
        return len(self.data_pairs)
    
    def __getitem__(self, idx):
        """Get a single data sample"""
        data_pair = self.data_pairs[idx]
        # HDF5 slice path format
        if 'h5_path' in data_pair:
            image_arr, mask_arr = self._load_h5(data_pair['h5_path'])

            if image_arr is None:
                dummy_image = np.zeros((self.image_size, self.image_size), dtype=np.float32)
                dummy_mask = np.zeros((self.image_size, self.image_size), dtype=np.float32)
                return torch.FloatTensor(dummy_image).unsqueeze(0), torch.FloatTensor(dummy_mask).unsqueeze(0)

            # If mask is None, set dummy mask
            if mask_arr is None:
                mask_arr = np.zeros_like(image_arr)

            # Resize to target
            import cv2
            image = cv2.resize(image_arr, (self.image_size, self.image_size))
            mask = cv2.resize(mask_arr, (self.image_size, self.image_size))

            image = self._normalize_image(image)
            # If mask has multiple channels (e.g., one-hot or multi-class), collapse to binary mask
            if mask.ndim == 3:
                mask = (np.sum(mask, axis=2) > 0).astype(np.float32)
            else:
                mask = (mask > 0).astype(np.float32)

            # Convert to tensors and ensure channel-first format (C,H,W)
            # Handle multi-channel HDF5 slices which may be HxWxC
            if image.ndim == 3:
                # move channels to first dimension
                image = np.transpose(image, (2, 0, 1))
                image = torch.FloatTensor(image)
            else:
                # single-channel HxW -> 1xHxW
                image = torch.FloatTensor(image).unsqueeze(0)

            mask = torch.FloatTensor(mask).unsqueeze(0)

            return image, mask

        # default NIfTI loading path
        
        # Load volumes
        flair_volume = self._load_nifti(data_pair['flair'])
        mask_volume = self._load_nifti(data_pair['mask'])
        
        if flair_volume is None or mask_volume is None:
            # Return a dummy sample if loading fails
            dummy_image = np.zeros((self.image_size, self.image_size), dtype=np.float32)
            dummy_mask = np.zeros((self.image_size, self.image_size), dtype=np.float32)
            return torch.FloatTensor(dummy_image).unsqueeze(0), torch.FloatTensor(dummy_mask).unsqueeze(0)
        
        # Extract slices
        slices, masks = self._extract_slices(flair_volume, mask_volume)
        
        if len(slices) == 0:
            # If no tumor slices found, return dummy
            dummy_image = np.zeros((self.image_size, self.image_size), dtype=np.float32)
            dummy_mask = np.zeros((self.image_size, self.image_size), dtype=np.float32)
            return torch.FloatTensor(dummy_image).unsqueeze(0), torch.FloatTensor(dummy_mask).unsqueeze(0)
        
        # Randomly select one slice
        slice_idx = np.random.randint(0, len(slices))
        image = slices[slice_idx]
        mask = masks[slice_idx]
        
        # Apply transforms if provided
        if self.transform:
            # Convert numpy arrays to PIL Images for transforms
            from PIL import Image
            
            # Convert to uint8 for PIL
            image_uint8 = (image * 255).astype(np.uint8)
            mask_uint8 = (mask * 255).astype(np.uint8)
            
            image_pil = Image.fromarray(image_uint8, mode='L')
            mask_pil = Image.fromarray(mask_uint8, mode='L')
            
            # Apply transforms
            image = self.transform(image_pil)
            mask = transforms.ToTensor()(mask_pil)
        
        # Convert to tensors
        image = torch.FloatTensor(image).unsqueeze(0)  # Add channel dimension
        mask = torch.FloatTensor(mask).unsqueeze(0)    # Add channel dimension
        
        return image, mask


class DataAugmentation:
    """Data augmentation transforms for medical images"""
    
    def __init__(self, image_size=128):
        self.image_size = image_size
        
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(degrees=10),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),
        ])
    
    def __call__(self, image):
        return self.transform(image)


def create_data_loaders(data_dir, batch_size=8, image_size=128, test_size=0.2, random_state=42, num_workers=None, max_samples=None):
    """
    Create train and validation data loaders
    """
    # Create dataset
    dataset = BratsDataset(data_dir, image_size=image_size, mode='train')
    
    # Optionally limit the number of samples for quick/smoke runs
    data_pairs = dataset.data_pairs
    if max_samples is not None:
        data_pairs = data_pairs[:max_samples]

    # Split data
    train_pairs, val_pairs = train_test_split(
        data_pairs,
        test_size=test_size,
        random_state=random_state
    )
    
    # Create train dataset with augmentation
    train_dataset = BratsDataset(
        data_dir, 
        image_size=image_size, 
        mode='train',
        transform=DataAugmentation(image_size)
    )
    train_dataset.data_pairs = train_pairs
    
    # Create validation dataset without augmentation
    val_dataset = BratsDataset(
        data_dir, 
        image_size=image_size, 
        mode='val'
    )
    val_dataset.data_pairs = val_pairs
    
    # Choose sensible default for num_workers
    if num_workers is None:
        # On Windows, multiprocessing for DataLoader uses 'spawn' and requires
        # the ``if __name__ == '__main__'`` guard. To avoid errors when users
        # run training quickly (or forget the guard), default to 0 on Windows.
        try:
            import platform
            if platform.system().lower().startswith('win'):
                num_workers = 0
            else:
                num_workers = 2
        except Exception:
            num_workers = 0

    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def visualize_sample(dataset, num_samples=4):
    """Visualize sample images and masks from dataset"""
    fig, axes = plt.subplots(2, num_samples, figsize=(15, 6))
    
    for i in range(num_samples):
        image, mask = dataset[i]
        
        # Convert tensors to numpy
        image_np = image.squeeze().numpy()
        mask_np = mask.squeeze().numpy()
        
        # Plot image
        axes[0, i].imshow(image_np, cmap='gray')
        axes[0, i].set_title(f'Sample {i+1} - Image')
        axes[0, i].axis('off')
        
        # Plot mask
        axes[1, i].imshow(mask_np, cmap='hot')
        axes[1, i].set_title(f'Sample {i+1} - Mask')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Test the dataset
    data_dir = "data/brats2020"  # Update this path
    
    if os.path.exists(data_dir):
        dataset = BratsDataset(data_dir)
        print(f"Dataset size: {len(dataset)}")
        
        if len(dataset) > 0:
            # Test data loading
            image, mask = dataset[0]
            print(f"Image shape: {image.shape}")
            print(f"Mask shape: {mask.shape}")
            print(f"Image range: [{image.min():.3f}, {image.max():.3f}]")
            print(f"Mask range: [{mask.min():.3f}, {mask.max():.3f}]")
            
            # Create data loaders
            train_loader, val_loader = create_data_loaders(data_dir)
            print(f"Train batches: {len(train_loader)}")
            print(f"Validation batches: {len(val_loader)}")
    else:
        print(f"Data directory {data_dir} not found. Please download BRaTS 2020 dataset.")
