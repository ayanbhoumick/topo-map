"""
Segmentation Training Script
Converted to use U-Net++ from segmentation_models_pytorch
Trains a segmentation model on Offroad Dataset
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import random
from PIL import Image
import cv2
import os
from tqdm import tqdm
import argparse
import segmentation_models_pytorch as smp

# Set matplotlib to non-interactive backend
plt.switch_backend('Agg')

# ============================================================================
# Utility Functions
# ============================================================================
def save_image(img, filename):
    img = np.array(img)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = np.moveaxis(img, 0, -1)
    img = (img * std + mean) * 255
    cv2.imwrite(filename, img[:, :, ::-1])

# Mapping from raw pixel values to new class IDs
value_map = {
    0: 0,        # background
    100: 1,      # Trees
    200: 2,      # Lush Bushes
    300: 3,      # Dry Grass
    500: 4,      # Dry Bushes
    550: 5,      # Ground Clutter
    700: 6,      # Logs
    800: 7,      # Rocks
    7100: 8,     # Landscape
    10000: 9     # Sky
}
n_classes = len(value_map)

def convert_mask(mask):
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw_value, new_value in value_map.items():
        new_arr[arr == raw_value] = new_value
    return Image.fromarray(new_arr)

class MaskDataset(Dataset):
    def __init__(self, data_dir, transform=None, mask_transform=None, augment=False):
        self.image_dir = os.path.join(data_dir, 'Color_Images')
        self.masks_dir = os.path.join(data_dir, 'Segmentation')
        self.transform = transform
        self.mask_transform = mask_transform
        self.augment = augment
        self.data_ids = os.listdir(self.image_dir)

    def __len__(self):
        return len(self.data_ids)

    def __getitem__(self, idx):
        data_id = self.data_ids[idx]
        img_path = os.path.join(self.image_dir, data_id)
        mask_path = os.path.join(self.masks_dir, data_id)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)
        mask = convert_mask(mask)

        if self.augment:
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() > 0.5:
                jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
                image = jitter(image)

        if self.transform:
            image = self.transform(image)
            mask = self.mask_transform(mask) * 255

        return image, mask

class CombinedLoss(nn.Module):
    def __init__(self, ce_weight=1.0, dice_weight=1.0, num_classes=10):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss()
        self.dice = smp.losses.DiceLoss(mode='multiclass')

    def forward(self, pred, target):
        ce_loss = self.ce(pred, target)
        dice_loss = self.dice(pred, target)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss

def compute_iou(pred, target, num_classes=10, ignore_index=255):
    pred = torch.argmax(pred, dim=1)
    pred, target = pred.view(-1), target.view(-1)
    iou_per_class = []
    for class_id in range(num_classes):
        if class_id == ignore_index: continue
        pred_inds = pred == class_id
        target_inds = target == class_id
        intersection = (pred_inds & target_inds).sum().float()
        union = (pred_inds | target_inds).sum().float()
        if union == 0:
            iou_per_class.append(float('nan'))
        else:
            iou_per_class.append((intersection / union).cpu().numpy())
    return np.nanmean(iou_per_class)

def compute_dice(pred, target, num_classes=10, smooth=1e-6):
    pred = torch.argmax(pred, dim=1)
    pred, target = pred.view(-1), target.view(-1)
    dice_per_class = []
    for class_id in range(num_classes):
        pred_inds = pred == class_id
        target_inds = target == class_id
        intersection = (pred_inds & target_inds).sum().float()
        dice_score = (2. * intersection + smooth) / (pred_inds.sum().float() + target_inds.sum().float() + smooth)
        dice_per_class.append(dice_score.cpu().numpy())
    return np.mean(dice_per_class)

def compute_pixel_accuracy(pred, target):
    pred_classes = torch.argmax(pred, dim=1)
    return (pred_classes == target).float().mean().cpu().numpy()

def evaluate_metrics(model, data_loader, device, num_classes=10, show_progress=True):
    iou_scores, dice_scores, accuracies = [], [], []
    model.eval()
    loader = tqdm(data_loader, desc="Evaluating", leave=False, unit="batch") if show_progress else data_loader
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            # Forward pass directly on U-Net++
            logits = model(imgs)
            outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)
            labels = labels.squeeze(dim=1).long()
            
            iou_scores.append(compute_iou(outputs, labels, num_classes=num_classes))
            dice_scores.append(compute_dice(outputs, labels, num_classes=num_classes))
            accuracies.append(compute_pixel_accuracy(outputs, labels))
    model.train()
    return np.mean(iou_scores), np.mean(dice_scores), np.mean(accuracies)

def save_training_plots(history, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(12, 10))
    plt.subplot(2, 2, 1)
    plt.plot(history['train_loss'], label='train')
    plt.plot(history['val_loss'], label='val')
    plt.title('Loss vs Epoch')
    plt.legend()
    plt.grid()
    
    plt.subplot(2, 2, 2)
    plt.plot(history['train_iou'], label='train')
    plt.plot(history['val_iou'], label='val')
    plt.title('IoU vs Epoch')
    plt.legend()
    plt.grid()

    plt.subplot(2, 2, 3)
    plt.plot(history['train_dice'], label='train')
    plt.plot(history['val_dice'], label='val')
    plt.title('Dice vs Epoch')
    plt.legend()
    plt.grid()

    plt.subplot(2, 2, 4)
    plt.plot(history['train_pixel_acc'], label='train')
    plt.plot(history['val_pixel_acc'], label='val')
    plt.title('Accuracy vs Epoch')
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'all_metrics_curves.png'))
    plt.close()

def save_history_to_file(history, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, 'evaluation_metrics.txt')
    with open(filepath, 'w') as f:
        f.write("TRAINING RESULTS\n" + "="*50 + "\n\n")
        f.write(f"Best Val IoU: {max(history['val_iou']):.4f} (Epoch {np.argmax(history['val_iou']) + 1})\n")
        f.write("="*50 + "\n\n")
        headers = ['Epoch', 'Train Loss', 'Val Loss', 'Train IoU', 'Val IoU', 'Train Dice', 'Val Dice', 'Train Acc', 'Val Acc']
        f.write("{:<8} {:<12} {:<12} {:<12} {:<12} {:<12} {:<12} {:<12} {:<12}\n".format(*headers))
        for i in range(len(history['train_loss'])):
            f.write("{:<8} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f}\n".format(
                i + 1, history['train_loss'][i], history['val_loss'][i], history['train_iou'][i], history['val_iou'][i],
                history['train_dice'][i], history['val_dice'][i], history['train_pixel_acc'][i], history['val_pixel_acc'][i]
            ))

def resolve_dataset_directory(dataset_root):
    train_path = os.path.join(dataset_root, 'train', 'Color_Images')
    val_path = os.path.join(dataset_root, 'val', 'Color_Images')
    if os.path.isdir(train_path) and os.path.isdir(val_path): return dataset_root
    nested_root = os.path.join(dataset_root, os.path.basename(dataset_root))
    train_path = os.path.join(nested_root, 'train', 'Color_Images')
    val_path = os.path.join(nested_root, 'val', 'Color_Images')
    if os.path.isdir(train_path) and os.path.isdir(val_path): return nested_root
    raise FileNotFoundError(f"Could not locate train/Color_Images under '{dataset_root}'")

def main():
    parser = argparse.ArgumentParser(description='Train U-Net++.')
    parser.add_argument('--dataset-root', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Offroad_Segmentation_Training_Dataset'))
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    print(f"Using device: {device}")

    # Hyperparameters
    batch_size = 4
    w, h = 960 // 2, 540 // 2
    # Ensure divisible by 32 as required by U-Net
    w = int((w // 32) * 32)
    h = int((h // 32) * 32)
    lr = 5e-5  # Lower learning rate for fine-tuning
    n_epochs = 15 # Shorter burst for safe continued training
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, 'train_stats')
    os.makedirs(output_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    mask_transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
    ])

    dataset_root = resolve_dataset_directory(args.dataset_root)
    trainset = MaskDataset(data_dir=os.path.join(dataset_root, 'train'), transform=transform, mask_transform=mask_transform, augment=True)
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    valset = MaskDataset(data_dir=os.path.join(dataset_root, 'val'), transform=transform, mask_transform=mask_transform, augment=False)
    val_loader = DataLoader(valset, batch_size=batch_size, shuffle=False)
    print(f"Training samples: {len(trainset)} | Validation samples: {len(valset)}")

    print("Building U-Net++ to resume training from previous peak...")
    # Instantiate U-Net++ with efficientnet-b4 and load our best weights
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b4",
        encoder_weights=None,
        in_channels=3,
        classes=n_classes,
    )
    if os.path.exists(os.path.join(script_dir, "best_unet_plusplus00.pth")):
        model.load_state_dict(torch.load(os.path.join(script_dir, "best_unet_plusplus00.pth"), map_location=device))
        print("Successfully loaded best_unet_plusplus00.pth weights for continued training!")
    model = model.to(device)

    loss_fct = CombinedLoss(ce_weight=1.0, dice_weight=1.0, num_classes=n_classes).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4) 
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)

    history = {k: [] for k in ['train_loss', 'val_loss', 'train_iou', 'val_iou', 'train_dice', 'val_dice', 'train_pixel_acc', 'val_pixel_acc']}

    print("\nStarting training...\n" + "=" * 80)
    best_iou, patience, patience_counter = 0.0, 15, 0

    epoch_pbar = tqdm(range(n_epochs), desc="Training", unit="epoch")
    for epoch in epoch_pbar:
        model.train()
        train_losses = []
        accumulation_steps = 4
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs} [Train]", leave=False, unit="batch")
        
        for i, (imgs, labels) in enumerate(train_pbar):
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)
            labels = labels.squeeze(dim=1).long()

            loss = loss_fct(outputs, labels)
            
            # Normalize the loss based on gradient accumulation steps
            loss = loss / accumulation_steps
            loss.backward()
            
            # Execute step only after accumulating n batches
            if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()

            # Record un-normalized loss for statistics
            unnormalized_loss = loss.item() * accumulation_steps
            train_losses.append(unnormalized_loss)
            train_pbar.set_postfix(loss=f"{unnormalized_loss:.4f}")

        model.eval()
        val_losses = []
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{n_epochs} [Val]", leave=False, unit="batch")
        with torch.no_grad():
            for imgs, labels in val_pbar:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)
                labels = labels.squeeze(dim=1).long()
                loss = loss_fct(outputs, labels)
                val_losses.append(loss.item())
                val_pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_iou, train_dice, train_acc = evaluate_metrics(model, train_loader, device, num_classes=n_classes)
        val_iou, val_dice, val_acc = evaluate_metrics(model, val_loader, device, num_classes=n_classes)

        epoch_train_loss, epoch_val_loss = np.mean(train_losses), np.mean(val_losses)
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_iou'].append(train_iou)
        history['val_iou'].append(val_iou)
        history['train_dice'].append(train_dice)
        history['val_dice'].append(val_dice)
        history['train_pixel_acc'].append(train_acc)
        history['val_pixel_acc'].append(val_acc)

        epoch_pbar.set_postfix(train_loss=f"{epoch_train_loss:.3f}", val_loss=f"{epoch_val_loss:.3f}", val_iou=f"{val_iou:.3f}", val_acc=f"{val_acc:.3f}")
        tqdm.write(f"Epoch {epoch+1}/{n_epochs} | Val IoU: {val_iou:.4f} | Val Dice: {val_dice:.4f} | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")

        scheduler.step()

        if val_iou > best_iou:
            best_iou = val_iou
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(script_dir, "best_unet_plusplus00.pth"))
            tqdm.write(f"  -> New best IoU: {best_iou:.4f}! Saved model.")
        else:
            patience_counter += 1
            tqdm.write(f"  -> No improvement. (Patience: {patience_counter}/{patience})")
            if patience_counter >= patience:
                tqdm.write(f"\n[!] Early stopping triggered!")
                break

    print("\nSaving training curves...")
    save_training_plots(history, output_dir)
    save_history_to_file(history, output_dir)
    print("\nTraining complete!")

if __name__ == "__main__":
    main()
