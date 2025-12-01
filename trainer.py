"""
Training module for UNet brain tumor segmentation
Includes loss functions, metrics, and training loop
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
import json
import time


class DiceLoss(nn.Module):
    """Dice Loss for segmentation tasks"""
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        intersection = (inputs * targets).sum()
        dice = (2. * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)
        return 1 - dice


class CombinedLoss(nn.Module):
    """Combined BCE and Dice Loss"""
    def __init__(self, bce_weight=1.0, dice_weight=1.0):
        super(CombinedLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss()

    def forward(self, inputs, targets):
        if targets.dtype != inputs.dtype:
            targets = targets.type_as(inputs)
        bce = self.bce_loss(inputs, targets)
        dice = self.dice_loss(inputs, targets)
        return self.bce_weight * bce + self.dice_weight * dice


def calculate_dice_coefficient(pred, target, threshold=0.5):
    """Calculate Dice coefficient"""
    pred = torch.sigmoid(pred)
    pred = (pred > threshold).float()
    pred = pred.view(-1).cpu().numpy()
    target = target.view(-1).cpu().numpy()
    intersection = np.sum(pred * target)
    union = np.sum(pred) + np.sum(target)
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    else:
        return (2.0 * intersection) / union


def calculate_iou(pred, target, threshold=0.5):
    """Calculate Intersection over Union"""
    pred = torch.sigmoid(pred)
    pred = (pred > threshold).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return intersection / union


class Trainer:
    """Trainer class for UNet model"""
    
    def __init__(self, model, train_loader, val_loader, device, config):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        self.criterion = CombinedLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10
        )
        self.writer = SummaryWriter(f'runs/unet_training_{int(time.time())}')
        self.history = {
            'train_loss': [], 'val_loss': [], 
            'train_dice': [], 'val_dice': [], 
            'train_iou': [], 'val_iou': []
        }
        self.best_val_dice = 0.0
        self.best_model_path = None

    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = total_dice = total_iou = 0.0
        n = 0
        
        for images, masks in tqdm(self.train_loader, desc='Training'):
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            loss.backward()
            self.optimizer.step()
            
            with torch.no_grad():
                dice = calculate_dice_coefficient(outputs, masks)
                iou = calculate_iou(outputs, masks)
            
            total_loss += loss.item()
            total_dice += dice
            total_iou += iou
            n += 1
        
        if n == 0:
            return 0.0, 0.0, 0.0
        return total_loss / n, total_dice / n, total_iou / n

    def validate_epoch(self):
        """Validate for one epoch"""
        self.model.eval()
        total_loss = total_dice = total_iou = 0.0
        n = 0
        
        with torch.no_grad():
            for images, masks in tqdm(self.val_loader, desc='Validation'):
                images = images.to(self.device)
                masks = masks.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                dice = calculate_dice_coefficient(outputs, masks)
                iou = calculate_iou(outputs, masks)
                
                total_loss += loss.item()
                total_dice += dice
                total_iou += iou
                n += 1
        
        if n == 0:
            return 0.0, 0.0, 0.0
        return total_loss / n, total_dice / n, total_iou / n

    def train(self, num_epochs):
        """Train the model for specified number of epochs"""
        for epoch in range(num_epochs):
            print(f"Epoch {epoch+1}/{num_epochs}")
            
            train_loss, train_dice, train_iou = self.train_epoch()
            val_loss, val_dice, val_iou = self.validate_epoch()
            
            # Update learning rate
            try:
                self.scheduler.step(val_loss)
            except Exception:
                pass
            
            # Log metrics
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_dice'].append(train_dice)
            self.history['val_dice'].append(val_dice)
            self.history['train_iou'].append(train_iou)
            self.history['val_iou'].append(val_iou)
            
            # Save best model
            if val_dice > self.best_val_dice:
                self.best_val_dice = val_dice
                self.best_model_path = Path(self.config.MODEL_SAVE_DIR) / f'best_model_epoch_{epoch+1}.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_dice': val_dice
                }, self.best_model_path)
                print(f"New best model saved with Dice: {val_dice:.4f}")
            
            print(f"Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}")
            print("-" * 50)
        
        return self.history

    def plot_training_history(self):
        """Plot training history"""
        try:
            epochs = range(1, len(self.history['train_loss']) + 1)
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Loss plot
            axes[0].plot(epochs, self.history['train_loss'], label='Train Loss')
            axes[0].plot(epochs, self.history['val_loss'], label='Val Loss')
            axes[0].set_title('Training and Validation Loss')
            axes[0].set_xlabel('Epoch')
            axes[0].set_ylabel('Loss')
            axes[0].legend()
            axes[0].grid(True)
            
            # Dice plot
            axes[1].plot(epochs, self.history['train_dice'], label='Train Dice')
            axes[1].plot(epochs, self.history['val_dice'], label='Val Dice')
            axes[1].set_title('Training and Validation Dice')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Dice Score')
            axes[1].legend()
            axes[1].grid(True)
            
            # IoU plot
            axes[2].plot(epochs, self.history['train_iou'], label='Train IoU')
            axes[2].plot(epochs, self.history['val_iou'], label='Val IoU')
            axes[2].set_title('Training and Validation IoU')
            axes[2].set_xlabel('Epoch')
            axes[2].set_ylabel('IoU Score')
            axes[2].legend()
            axes[2].grid(True)
            
            plt.tight_layout()
            
            # Save plot
            out_dir = Path(self.config.OUTPUT_DIR)
            out_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(out_dir / 'training_history.png', dpi=300, bbox_inches='tight')
            plt.close()
            print('Training history plot saved')
            
        except Exception as e:
            print(f'Could not plot training history: {e}')

    def save_history(self):
        """Save training history to JSON"""
        try:
            out_dir = Path(self.config.OUTPUT_DIR)
            out_dir.mkdir(parents=True, exist_ok=True)
            
            # Convert numpy types to native Python types for JSON
            def _make_serializable(obj):
                if isinstance(obj, dict):
                    return {k: _make_serializable(v) for k, v in obj.items()}
                if isinstance(obj, list):
                    return [_make_serializable(v) for v in obj]
                try:
                    import numpy as np
                    if isinstance(obj, (np.floating, np.integer)):
                        return float(obj)
                    if isinstance(obj, np.ndarray):
                        return obj.tolist()
                except Exception:
                    pass
                return obj

            serializable = _make_serializable(self.history)
            with open(out_dir / 'training_history.json', 'w') as f:
                json.dump(serializable, f, indent=2)
            print('Training history saved to JSON')
            
        except Exception as e:
            print(f'Could not save training history: {e}')


def load_model(model, checkpoint_path, device):
    """Load model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model, checkpoint


if __name__ == '__main__':
    # Quick smoke test
    from unet_model import create_model
    model = create_model()
    x = torch.randn(1, 1, 128, 128)
    y = model(x)
    print(f'Model output shape: {y.shape}')
    print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')