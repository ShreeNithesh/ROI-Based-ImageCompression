import torch
from torch.utils.data import DataLoader, TensorDataset
from unet_model import create_model
from trainer import Trainer
from config import config

# Use CPU/GPU as available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device for smoke train: {device}")

# Synthetic dataset (small)
n_train = 16
n_val = 8
C = getattr(config, 'NUM_CHANNELS', 1)
H = W = getattr(config, 'IMAGE_SIZE', 128)

x_train = torch.randn(n_train, C, H, W)
y_train = (torch.rand(n_train, 1, H, W) > 0.5).float()

x_val = torch.randn(n_val, C, H, W)
y_val = (torch.rand(n_val, 1, H, W) > 0.5).float()

train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=4, shuffle=True)
val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=4)

# Create model and trainer
model = create_model(n_channels=C, n_classes=1)
trainer = Trainer(model=model, train_loader=train_loader, val_loader=val_loader, device=device, config=config)

# Run a single-epoch smoke training
history = trainer.train(1)
print('Smoke training history:', history)
