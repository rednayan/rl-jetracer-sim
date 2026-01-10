"""
VAE (Variational Autoencoder) Training Script
==============================================
Trains a VAE on collected images for feature extraction.
The encoder can then be used with PPO for efficient RL training.

Usage:
    python train_vae.py --data_dir ./vae_data/collection_XXXX --epochs 100
    python train_vae.py --data_dir ./vae_data/collection_XXXX --latent_dim 64 --batch_size 64
"""

import argparse
import os
import json
import time
from datetime import datetime
import numpy as np
from PIL import Image
import logging
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torchvision.transforms as transforms
from torch.utils.tensorboard import SummaryWriter


# Image dimensions
IMG_HEIGHT = 120
IMG_WIDTH = 160


def setup_logging(log_dir):
    """Configure logging."""
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'training.log')),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


class DonkeyImageDataset(Dataset):
    """Dataset for loading collected DonkeySim images."""
    
    def __init__(self, data_dir, transform=None, augment=True):
        self.data_dir = data_dir
        self.images_dir = os.path.join(data_dir, 'images')
        self.transform = transform
        self.augment = augment
        
        # Load metadata
        metadata_file = os.path.join(data_dir, 'metadata.json')
        with open(metadata_file, 'r') as f:
            self.metadata = json.load(f)
        
        self.samples = self.metadata['samples']
        self.image_size = tuple(self.metadata['image_size'])
        
        # Augmentation transforms
        self.augment_transform = transforms.Compose([
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        ])
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = os.path.join(self.images_dir, sample['filename'])
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Apply augmentation during training
        if self.augment and np.random.random() > 0.5:
            image = self.augment_transform(image)
        
        # Convert to tensor and normalize
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)
        
        return image


class Encoder(nn.Module):
    """CNN Encoder for VAE."""
    
    def __init__(self, input_channels=3, latent_dim=32):
        super().__init__()
        self.latent_dim = latent_dim
        
        # CNN layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)
        
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        
        # Calculate flattened size: for 120x160 input -> 7x10x256 = 17920
        # 120 -> 60 -> 30 -> 15 -> 7 (height)
        # 160 -> 80 -> 40 -> 20 -> 10 (width)
        self.flatten_size = 256 * 7 * 10
        
        # Latent space
        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_size, latent_dim)
        
    def forward(self, x):
        # CNN feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Latent parameters
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        
        return mu, logvar


class Decoder(nn.Module):
    """CNN Decoder for VAE."""
    
    def __init__(self, latent_dim=32, output_channels=3):
        super().__init__()
        self.latent_dim = latent_dim
        
        # Project latent to CNN input
        self.fc = nn.Linear(latent_dim, 256 * 7 * 10)
        
        # Transposed CNN layers
        # Need output_padding=(1,0) on first deconv to go from 7->15 (not 14)
        self.deconv1 = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, output_padding=(1, 0))
        self.deconv2 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.deconv3 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)
        self.deconv4 = nn.ConvTranspose2d(32, output_channels, kernel_size=4, stride=2, padding=1)
        
        self.bn1 = nn.BatchNorm2d(128)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(32)
        
    def forward(self, z):
        # Project and reshape
        x = self.fc(z)
        x = x.view(x.size(0), 256, 7, 10)
        
        # Transposed convolutions
        # 7x10 -> 15x20 -> 30x40 -> 60x80 -> 120x160
        x = F.relu(self.bn1(self.deconv1(x)))
        x = F.relu(self.bn2(self.deconv2(x)))
        x = F.relu(self.bn3(self.deconv3(x)))
        x = torch.sigmoid(self.deconv4(x))
        
        return x


class VAE(nn.Module):
    """Variational Autoencoder for image feature extraction."""
    
    def __init__(self, input_channels=3, latent_dim=32):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(input_channels, latent_dim)
        self.decoder = Decoder(latent_dim, input_channels)
        
    def reparameterize(self, mu, logvar):
        """Reparameterization trick for VAE training."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar
    
    def encode(self, x):
        """Encode image to latent space (for inference)."""
        mu, logvar = self.encoder(x)
        return mu  # Use mean for deterministic encoding
    
    def encode_sample(self, x):
        """Encode with sampling (for training)."""
        mu, logvar = self.encoder(x)
        return self.reparameterize(mu, logvar)


def vae_loss(recon_x, x, mu, logvar, kl_weight=1.0):
    """
    VAE loss = Reconstruction loss + KL divergence
    """
    # Reconstruction loss (MSE or BCE)
    recon_loss = F.mse_loss(recon_x, x, reduction='sum') / x.size(0)
    
    # KL divergence
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    
    total_loss = recon_loss + kl_weight * kl_loss
    
    return total_loss, recon_loss, kl_loss


def train_epoch(model, dataloader, optimizer, device, kl_weight=1.0):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    total_recon = 0
    total_kl = 0
    
    for batch in dataloader:
        batch = batch.to(device)
        
        optimizer.zero_grad()
        recon, mu, logvar = model(batch)
        loss, recon_loss, kl_loss = vae_loss(recon, batch, mu, logvar, kl_weight)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_recon += recon_loss.item()
        total_kl += kl_loss.item()
    
    n_batches = len(dataloader)
    return total_loss / n_batches, total_recon / n_batches, total_kl / n_batches


def validate(model, dataloader, device, kl_weight=1.0):
    """Validate model."""
    model.eval()
    total_loss = 0
    total_recon = 0
    total_kl = 0
    
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            recon, mu, logvar = model(batch)
            loss, recon_loss, kl_loss = vae_loss(recon, batch, mu, logvar, kl_weight)
            
            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
    
    n_batches = len(dataloader)
    return total_loss / n_batches, total_recon / n_batches, total_kl / n_batches


def save_reconstruction_samples(model, dataloader, device, save_path, n_samples=8):
    """Save sample reconstructions for visualization."""
    model.eval()
    
    # Get a batch
    batch = next(iter(dataloader))[:n_samples].to(device)
    
    with torch.no_grad():
        recon, _, _ = model(batch)
    
    # Convert to numpy images
    originals = batch.cpu().numpy().transpose(0, 2, 3, 1)
    reconstructions = recon.cpu().numpy().transpose(0, 2, 3, 1)
    
    # Create comparison image (original | reconstruction)
    fig_height = n_samples * IMG_HEIGHT
    fig_width = IMG_WIDTH * 2
    comparison = np.zeros((fig_height, fig_width, 3), dtype=np.uint8)
    
    for i in range(n_samples):
        orig = (originals[i] * 255).astype(np.uint8)
        rec = (reconstructions[i] * 255).astype(np.uint8)
        
        y_start = i * IMG_HEIGHT
        comparison[y_start:y_start+IMG_HEIGHT, :IMG_WIDTH] = orig
        comparison[y_start:y_start+IMG_HEIGHT, IMG_WIDTH:] = rec
    
    Image.fromarray(comparison).save(save_path)


def main():
    parser = argparse.ArgumentParser(description="Train VAE on DonkeySim images")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to collected data")
    parser.add_argument("--output_dir", type=str, default="./vae_models", help="Output directory")
    parser.add_argument("--latent_dim", type=int, default=32, help="Latent dimension size")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--kl_weight", type=float, default=1.0, help="KL divergence weight")
    parser.add_argument("--val_split", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--no_augment", action="store_true", help="Disable augmentation")
    parser.add_argument("--save_freq", type=int, default=10, help="Save checkpoint every N epochs")
    
    args = parser.parse_args()
    
    # Setup directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"vae_{timestamp}")
    log_dir = os.path.join(output_dir, "logs")
    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    samples_dir = os.path.join(output_dir, "samples")
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(samples_dir, exist_ok=True)
    
    logger = setup_logging(log_dir)
    writer = SummaryWriter(log_dir=os.path.join(log_dir, "tensorboard"))
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info("=" * 60)
    logger.info("VAE Training")
    logger.info("=" * 60)
    logger.info(f"Device: {device}")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Image size: {IMG_HEIGHT}x{IMG_WIDTH}")
    logger.info(f"Latent dimension: {args.latent_dim}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Learning rate: {args.lr}")
    logger.info(f"KL weight: {args.kl_weight}")
    logger.info(f"Augmentation: {not args.no_augment}")
    
    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
    ])
    
    # Create dataset
    full_dataset = DonkeyImageDataset(
        args.data_dir,
        transform=transform,
        augment=not args.no_augment
    )
    
    # Split into train/val
    n_val = int(len(full_dataset) * args.val_split)
    n_train = len(full_dataset) - n_val
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [n_train, n_val]
    )
    
    # Disable augmentation for validation
    val_dataset.dataset.augment = False
    
    logger.info(f"Training samples: {n_train}")
    logger.info(f"Validation samples: {n_val}")
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Create model
    model = VAE(input_channels=3, latent_dim=args.latent_dim).to(device)
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params:,}")
    
    # Optimizer and scheduler
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    
    # Training loop
    best_val_loss = float('inf')
    start_time = time.time()
    
    logger.info("-" * 60)
    logger.info("Starting training...")
    
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        
        # Train
        train_loss, train_recon, train_kl = train_epoch(
            model, train_loader, optimizer, device, args.kl_weight
        )
        
        # Validate
        val_loss, val_recon, val_kl = validate(
            model, val_loader, device, args.kl_weight
        )
        
        # Update scheduler
        scheduler.step(val_loss)
        
        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']
        
        # Logging
        logger.info(f"Epoch {epoch:3d}/{args.epochs} | "
                   f"Train Loss: {train_loss:.4f} (Recon: {train_recon:.4f}, KL: {train_kl:.4f}) | "
                   f"Val Loss: {val_loss:.4f} | "
                   f"LR: {current_lr:.6f} | "
                   f"Time: {epoch_time:.1f}s")
        
        # TensorBoard logging
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Loss/train_recon', train_recon, epoch)
        writer.add_scalar('Loss/train_kl', train_kl, epoch)
        writer.add_scalar('Loss/val_recon', val_recon, epoch)
        writer.add_scalar('Loss/val_kl', val_kl, epoch)
        writer.add_scalar('LR', current_lr, epoch)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = os.path.join(output_dir, "best_vae.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'latent_dim': args.latent_dim,
                'image_size': (IMG_HEIGHT, IMG_WIDTH),
            }, best_model_path)
            logger.info(f">>> New best model saved! Val loss: {val_loss:.4f}")
        
        # Periodic checkpoint
        if epoch % args.save_freq == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f"vae_epoch_{epoch}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'latent_dim': args.latent_dim,
                'image_size': (IMG_HEIGHT, IMG_WIDTH),
            }, checkpoint_path)
            
            # Save reconstruction samples
            sample_path = os.path.join(samples_dir, f"recon_epoch_{epoch}.png")
            save_reconstruction_samples(model, val_loader, device, sample_path)
            logger.info(f"Checkpoint and samples saved at epoch {epoch}")
    
    # Training complete
    total_time = time.time() - start_time
    
    # Save final model
    final_model_path = os.path.join(output_dir, "final_vae.pth")
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
        'latent_dim': args.latent_dim,
        'image_size': (IMG_HEIGHT, IMG_WIDTH),
    }, final_model_path)
    
    # Save encoder only (for PPO usage)
    encoder_path = os.path.join(output_dir, "encoder.pth")
    torch.save({
        'encoder_state_dict': model.encoder.state_dict(),
        'latent_dim': args.latent_dim,
        'image_size': (IMG_HEIGHT, IMG_WIDTH),
    }, encoder_path)
    
    writer.close()
    
    logger.info("=" * 60)
    logger.info("Training complete!")
    logger.info(f"Total time: {total_time/60:.1f} minutes")
    logger.info(f"Best validation loss: {best_val_loss:.4f}")
    logger.info(f"Models saved to: {output_dir}")
    logger.info(f"  - best_vae.pth (full VAE)")
    logger.info(f"  - final_vae.pth (full VAE)")
    logger.info(f"  - encoder.pth (encoder only, for PPO)")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
# """
# VAE (Variational Autoencoder) Training Script
# ==============================================
# Trains a VAE on collected images for feature extraction.
# The encoder can then be used with PPO for efficient RL training.
# 
# Usage:
#     python train_vae.py --data_dir ./vae_data/collection_XXXX --epochs 100
#     python train_vae.py --data_dir ./vae_data/collection_XXXX --latent_dim 64 --batch_size 64
# """
# 
# import argparse
# import os
# import json
# import time
# from datetime import datetime
# import numpy as np
# from PIL import Image
# import logging
# from tqdm import tqdm
# 
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.utils.data import Dataset, DataLoader
# from torch.optim import Adam
# from torch.optim.lr_scheduler import ReduceLROnPlateau
# import torchvision.transforms as transforms
# from torch.utils.tensorboard import SummaryWriter
# 
# 
# def setup_logging(log_dir):
#     """Configure logging."""
#     os.makedirs(log_dir, exist_ok=True)
#     logging.basicConfig(
#         level=logging.INFO,
#         format='%(asctime)s | %(levelname)s | %(message)s',
#         handlers=[
#             logging.FileHandler(os.path.join(log_dir, 'training.log')),
#             logging.StreamHandler()
#         ]
#     )
#     return logging.getLogger(__name__)
# 
# 
# class DonkeyImageDataset(Dataset):
#     """Dataset for loading collected DonkeySim images."""
#     
#     def __init__(self, data_dir, transform=None, augment=True):
#         self.data_dir = data_dir
#         self.images_dir = os.path.join(data_dir, 'images')
#         self.transform = transform
#         self.augment = augment
#         
#         # Load metadata
#         metadata_file = os.path.join(data_dir, 'metadata.json')
#         with open(metadata_file, 'r') as f:
#             self.metadata = json.load(f)
#         
#         self.samples = self.metadata['samples']
#         self.image_size = tuple(self.metadata['image_size'])
#         
#         # Augmentation transforms
#         self.augment_transform = transforms.Compose([
#             transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
#             transforms.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05)),
#         ])
#         
#     def __len__(self):
#         return len(self.samples)
#     
#     def __getitem__(self, idx):
#         sample = self.samples[idx]
#         img_path = os.path.join(self.images_dir, sample['filename'])
#         
#         # Load image
#         image = Image.open(img_path).convert('RGB')
#         
#         # Apply augmentation during training
#         if self.augment and np.random.random() > 0.5:
#             image = self.augment_transform(image)
#         
#         # Convert to tensor and normalize
#         if self.transform:
#             image = self.transform(image)
#         else:
#             image = transforms.ToTensor()(image)
#         
#         return image
# 
# 
# class Encoder(nn.Module):
#     """CNN Encoder for VAE."""
#     
#     def __init__(self, input_channels=3, latent_dim=32):
#         super().__init__()
#         self.latent_dim = latent_dim
#         
#         # CNN layers
#         self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=4, stride=2, padding=1)
#         self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
#         self.conv3 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)
#         self.conv4 = nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)
#         
#         self.bn1 = nn.BatchNorm2d(32)
#         self.bn2 = nn.BatchNorm2d(64)
#         self.bn3 = nn.BatchNorm2d(128)
#         self.bn4 = nn.BatchNorm2d(256)
#         
#         # Calculate flattened size: for 80x160 input -> 5x10x256 = 12800
#         self.flatten_size = 256 * 5 * 10
#         
#         # Latent space
#         self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
#         self.fc_logvar = nn.Linear(self.flatten_size, latent_dim)
#         
#     def forward(self, x):
#         # CNN feature extraction
#         x = F.relu(self.bn1(self.conv1(x)))
#         x = F.relu(self.bn2(self.conv2(x)))
#         x = F.relu(self.bn3(self.conv3(x)))
#         x = F.relu(self.bn4(self.conv4(x)))
#         
#         # Flatten
#         x = x.view(x.size(0), -1)
#         
#         # Latent parameters
#         mu = self.fc_mu(x)
#         logvar = self.fc_logvar(x)
#         
#         return mu, logvar
# 
# 
# class Decoder(nn.Module):
#     """CNN Decoder for VAE."""
#     
#     def __init__(self, latent_dim=32, output_channels=3):
#         super().__init__()
#         self.latent_dim = latent_dim
#         
#         # Project latent to CNN input
#         self.fc = nn.Linear(latent_dim, 256 * 5 * 10)
#         
#         # Transposed CNN layers
#         self.deconv1 = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1)
#         self.deconv2 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
#         self.deconv3 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)
#         self.deconv4 = nn.ConvTranspose2d(32, output_channels, kernel_size=4, stride=2, padding=1)
#         
#         self.bn1 = nn.BatchNorm2d(128)
#         self.bn2 = nn.BatchNorm2d(64)
#         self.bn3 = nn.BatchNorm2d(32)
#         
#     def forward(self, z):
#         # Project and reshape
#         x = self.fc(z)
#         x = x.view(x.size(0), 256, 5, 10)
#         
#         # Transposed convolutions
#         x = F.relu(self.bn1(self.deconv1(x)))
#         x = F.relu(self.bn2(self.deconv2(x)))
#         x = F.relu(self.bn3(self.deconv3(x)))
#         x = torch.sigmoid(self.deconv4(x))
#         
#         return x
# 
# 
# class VAE(nn.Module):
#     """Variational Autoencoder for image feature extraction."""
#     
#     def __init__(self, input_channels=3, latent_dim=32):
#         super().__init__()
#         self.latent_dim = latent_dim
#         self.encoder = Encoder(input_channels, latent_dim)
#         self.decoder = Decoder(latent_dim, input_channels)
#         
#     def reparameterize(self, mu, logvar):
#         """Reparameterization trick for VAE training."""
#         std = torch.exp(0.5 * logvar)
#         eps = torch.randn_like(std)
#         return mu + eps * std
#     
#     def forward(self, x):
#         mu, logvar = self.encoder(x)
#         z = self.reparameterize(mu, logvar)
#         recon = self.decoder(z)
#         return recon, mu, logvar
#     
#     def encode(self, x):
#         """Encode image to latent space (for inference)."""
#         mu, logvar = self.encoder(x)
#         return mu  # Use mean for deterministic encoding
#     
#     def encode_sample(self, x):
#         """Encode with sampling (for training)."""
#         mu, logvar = self.encoder(x)
#         return self.reparameterize(mu, logvar)
# 
# 
# def vae_loss(recon_x, x, mu, logvar, kl_weight=1.0):
#     """
#     VAE loss = Reconstruction loss + KL divergence
#     """
#     # Reconstruction loss (MSE or BCE)
#     recon_loss = F.mse_loss(recon_x, x, reduction='sum') / x.size(0)
#     
#     # KL divergence
#     kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
#     
#     total_loss = recon_loss + kl_weight * kl_loss
#     
#     return total_loss, recon_loss, kl_loss
# 
# 
# def train_epoch(model, dataloader, optimizer, device, kl_weight=1.0):
#     """Train for one epoch."""
#     model.train()
#     total_loss = 0
#     total_recon = 0
#     total_kl = 0
#     
#     for batch in dataloader:
#         batch = batch.to(device)
#         
#         optimizer.zero_grad()
#         recon, mu, logvar = model(batch)
#         loss, recon_loss, kl_loss = vae_loss(recon, batch, mu, logvar, kl_weight)
#         
#         loss.backward()
#         optimizer.step()
#         
#         total_loss += loss.item()
#         total_recon += recon_loss.item()
#         total_kl += kl_loss.item()
#     
#     n_batches = len(dataloader)
#     return total_loss / n_batches, total_recon / n_batches, total_kl / n_batches
# 
# 
# def validate(model, dataloader, device, kl_weight=1.0):
#     """Validate model."""
#     model.eval()
#     total_loss = 0
#     total_recon = 0
#     total_kl = 0
#     
#     with torch.no_grad():
#         for batch in dataloader:
#             batch = batch.to(device)
#             recon, mu, logvar = model(batch)
#             loss, recon_loss, kl_loss = vae_loss(recon, batch, mu, logvar, kl_weight)
#             
#             total_loss += loss.item()
#             total_recon += recon_loss.item()
#             total_kl += kl_loss.item()
#     
#     n_batches = len(dataloader)
#     return total_loss / n_batches, total_recon / n_batches, total_kl / n_batches
# 
# 
# def save_reconstruction_samples(model, dataloader, device, save_path, n_samples=8):
#     """Save sample reconstructions for visualization."""
#     model.eval()
#     
#     # Get a batch
#     batch = next(iter(dataloader))[:n_samples].to(device)
#     
#     with torch.no_grad():
#         recon, _, _ = model(batch)
#     
#     # Convert to numpy images
#     originals = batch.cpu().numpy().transpose(0, 2, 3, 1)
#     reconstructions = recon.cpu().numpy().transpose(0, 2, 3, 1)
#     
#     # Create comparison image
#     fig_height = n_samples * 80
#     fig_width = 160 * 2
#     comparison = np.zeros((fig_height, fig_width, 3), dtype=np.uint8)
#     
#     for i in range(n_samples):
#         orig = (originals[i] * 255).astype(np.uint8)
#         rec = (reconstructions[i] * 255).astype(np.uint8)
#         
#         y_start = i * 80
#         comparison[y_start:y_start+80, :160] = orig
#         comparison[y_start:y_start+80, 160:] = rec
#     
#     Image.fromarray(comparison).save(save_path)
# 
# 
# def main():
#     parser = argparse.ArgumentParser(description="Train VAE on DonkeySim images")
#     parser.add_argument("--data_dir", type=str, required=True, help="Path to collected data")
#     parser.add_argument("--output_dir", type=str, default="./vae_models", help="Output directory")
#     parser.add_argument("--latent_dim", type=int, default=32, help="Latent dimension size")
#     parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
#     parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
#     parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
#     parser.add_argument("--kl_weight", type=float, default=1.0, help="KL divergence weight")
#     parser.add_argument("--val_split", type=float, default=0.1, help="Validation split ratio")
#     parser.add_argument("--no_augment", action="store_true", help="Disable augmentation")
#     parser.add_argument("--save_freq", type=int, default=10, help="Save checkpoint every N epochs")
#     
#     args = parser.parse_args()
#     
#     # Setup directories
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     output_dir = os.path.join(args.output_dir, f"vae_{timestamp}")
#     log_dir = os.path.join(output_dir, "logs")
#     checkpoint_dir = os.path.join(output_dir, "checkpoints")
#     samples_dir = os.path.join(output_dir, "samples")
#     
#     os.makedirs(checkpoint_dir, exist_ok=True)
#     os.makedirs(samples_dir, exist_ok=True)
#     
#     logger = setup_logging(log_dir)
#     writer = SummaryWriter(log_dir=os.path.join(log_dir, "tensorboard"))
#     
#     # Device
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     
#     logger.info("=" * 60)
#     logger.info("VAE Training")
#     logger.info("=" * 60)
#     logger.info(f"Device: {device}")
#     logger.info(f"Data directory: {args.data_dir}")
#     logger.info(f"Output directory: {output_dir}")
#     logger.info(f"Latent dimension: {args.latent_dim}")
#     logger.info(f"Batch size: {args.batch_size}")
#     logger.info(f"Epochs: {args.epochs}")
#     logger.info(f"Learning rate: {args.lr}")
#     logger.info(f"KL weight: {args.kl_weight}")
#     logger.info(f"Augmentation: {not args.no_augment}")
#     
#     # Data transforms
#     transform = transforms.Compose([
#         transforms.Resize((80, 160)),
#         transforms.ToTensor(),
#     ])
#     
#     # Create dataset
#     full_dataset = DonkeyImageDataset(
#         args.data_dir,
#         transform=transform,
#         augment=not args.no_augment
#     )
#     
#     # Split into train/val
#     n_val = int(len(full_dataset) * args.val_split)
#     n_train = len(full_dataset) - n_val
#     train_dataset, val_dataset = torch.utils.data.random_split(
#         full_dataset, [n_train, n_val]
#     )
#     
#     # Disable augmentation for validation
#     val_dataset.dataset.augment = False
#     
#     logger.info(f"Training samples: {n_train}")
#     logger.info(f"Validation samples: {n_val}")
#     
#     # Data loaders
#     train_loader = DataLoader(
#         train_dataset, 
#         batch_size=args.batch_size, 
#         shuffle=True,
#         num_workers=4,
#         pin_memory=True
#     )
#     val_loader = DataLoader(
#         val_dataset,
#         batch_size=args.batch_size,
#         shuffle=False,
#         num_workers=4,
#         pin_memory=True
#     )
#     
#     # Create model
#     model = VAE(input_channels=3, latent_dim=args.latent_dim).to(device)
#     
#     # Count parameters
#     n_params = sum(p.numel() for p in model.parameters())
#     logger.info(f"Model parameters: {n_params:,}")
#     
#     # Optimizer and scheduler
#     optimizer = Adam(model.parameters(), lr=args.lr)
#     scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
#     
#     # Training loop
#     best_val_loss = float('inf')
#     start_time = time.time()
#     
#     logger.info("-" * 60)
#     logger.info("Starting training...")
#     
#     for epoch in range(1, args.epochs + 1):
#         epoch_start = time.time()
#         
#         # Train
#         train_loss, train_recon, train_kl = train_epoch(
#             model, train_loader, optimizer, device, args.kl_weight
#         )
#         
#         # Validate
#         val_loss, val_recon, val_kl = validate(
#             model, val_loader, device, args.kl_weight
#         )
#         
#         # Update scheduler
#         scheduler.step(val_loss)
#         
#         epoch_time = time.time() - epoch_start
#         current_lr = optimizer.param_groups[0]['lr']
#         
#         # Logging
#         logger.info(f"Epoch {epoch:3d}/{args.epochs} | "
#                    f"Train Loss: {train_loss:.4f} (Recon: {train_recon:.4f}, KL: {train_kl:.4f}) | "
#                    f"Val Loss: {val_loss:.4f} | "
#                    f"LR: {current_lr:.6f} | "
#                    f"Time: {epoch_time:.1f}s")
#         
#         # TensorBoard logging
#         writer.add_scalar('Loss/train', train_loss, epoch)
#         writer.add_scalar('Loss/val', val_loss, epoch)
#         writer.add_scalar('Loss/train_recon', train_recon, epoch)
#         writer.add_scalar('Loss/train_kl', train_kl, epoch)
#         writer.add_scalar('Loss/val_recon', val_recon, epoch)
#         writer.add_scalar('Loss/val_kl', val_kl, epoch)
#         writer.add_scalar('LR', current_lr, epoch)
#         
#         # Save best model
#         if val_loss < best_val_loss:
#             best_val_loss = val_loss
#             best_model_path = os.path.join(output_dir, "best_vae.pth")
#             torch.save({
#                 'epoch': epoch,
#                 'model_state_dict': model.state_dict(),
#                 'optimizer_state_dict': optimizer.state_dict(),
#                 'val_loss': val_loss,
#                 'latent_dim': args.latent_dim,
#             }, best_model_path)
#             logger.info(f">>> New best model saved! Val loss: {val_loss:.4f}")
#         
#         # Periodic checkpoint
#         if epoch % args.save_freq == 0:
#             checkpoint_path = os.path.join(checkpoint_dir, f"vae_epoch_{epoch}.pth")
#             torch.save({
#                 'epoch': epoch,
#                 'model_state_dict': model.state_dict(),
#                 'optimizer_state_dict': optimizer.state_dict(),
#                 'val_loss': val_loss,
#                 'latent_dim': args.latent_dim,
#             }, checkpoint_path)
#             
#             # Save reconstruction samples
#             sample_path = os.path.join(samples_dir, f"recon_epoch_{epoch}.png")
#             save_reconstruction_samples(model, val_loader, device, sample_path)
#             logger.info(f"Checkpoint and samples saved at epoch {epoch}")
#     
#     # Training complete
#     total_time = time.time() - start_time
#     
#     # Save final model
#     final_model_path = os.path.join(output_dir, "final_vae.pth")
#     torch.save({
#         'epoch': args.epochs,
#         'model_state_dict': model.state_dict(),
#         'optimizer_state_dict': optimizer.state_dict(),
#         'val_loss': val_loss,
#         'latent_dim': args.latent_dim,
#     }, final_model_path)
#     
#     # Save encoder only (for PPO usage)
#     encoder_path = os.path.join(output_dir, "encoder.pth")
#     torch.save({
#         'encoder_state_dict': model.encoder.state_dict(),
#         'latent_dim': args.latent_dim,
#     }, encoder_path)
#     
#     writer.close()
#     
#     logger.info("=" * 60)
#     logger.info("Training complete!")
#     logger.info(f"Total time: {total_time/60:.1f} minutes")
#     logger.info(f"Best validation loss: {best_val_loss:.4f}")
#     logger.info(f"Models saved to: {output_dir}")
#     logger.info(f"  - best_vae.pth (full VAE)")
#     logger.info(f"  - final_vae.pth (full VAE)")
#     logger.info(f"  - encoder.pth (encoder only, for PPO)")
#     logger.info("=" * 60)
# 
# 
# if __name__ == "__main__":
#     main()
