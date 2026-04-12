"""
Segmentation Validation Script
Converted to use U-Net++ from segmentation_models_pytorch
Evaluates a trained segmentation model on validation data and saves predictions
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from PIL import Image
import cv2
import os
import argparse
from tqdm import tqdm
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
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.imwrite(filename, img[:, :, ::-1])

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
class_names = ['Background', 'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes',
               'Ground Clutter', 'Logs', 'Rocks', 'Landscape', 'Sky']
n_classes = len(value_map)

color_palette = np.array([
    [0, 0, 0],        # Background - black
    [34, 139, 34],    # Trees - forest green
    [0, 255, 0],      # Lush Bushes - lime
    [210, 180, 140],  # Dry Grass - tan
    [139, 90, 43],    # Dry Bushes - brown
    [128, 128, 0],    # Ground Clutter - olive
    [139, 69, 19],    # Logs - saddle brown
    [128, 128, 128],  # Rocks - gray
    [160, 82, 45],    # Landscape - sienna
    [135, 206, 235],  # Sky - sky blue
], dtype=np.uint8)

def convert_mask(mask):
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw_value, new_value in value_map.items():
        new_arr[arr == raw_value] = new_value
    return Image.fromarray(new_arr)

def mask_to_color(mask):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id in range(n_classes):
        color_mask[mask == class_id] = color_palette[class_id]
    return color_mask

class MaskDataset(Dataset):
    def __init__(self, data_dir, transform=None, mask_transform=None):
        self.image_dir = os.path.join(data_dir, 'Color_Images')
        self.masks_dir = os.path.join(data_dir, 'Segmentation')
        self.transform = transform
        self.mask_transform = mask_transform
        
        if not os.path.isdir(self.image_dir):
            raise FileNotFoundError(f"Could not find directory: {self.image_dir}. Please make sure you are pointing to a dataset folder containing 'Color_Images' and 'Segmentation'.")
            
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
        if self.transform:
            image = self.transform(image)
            mask = self.mask_transform(mask) * 255
        return image, mask, data_id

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
        iou_per_class.append(float('nan') if union == 0 else (intersection / union).cpu().numpy())
    return np.nanmean(iou_per_class), iou_per_class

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
    return np.mean(dice_per_class), dice_per_class

def compute_pixel_accuracy(pred, target):
    pred_classes = torch.argmax(pred, dim=1)
    return (pred_classes == target).float().mean().cpu().numpy()

def save_prediction_comparison(img_tensor, gt_mask, pred_mask, output_path, data_id):
    img = img_tensor.cpu().numpy()
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = np.moveaxis(img, 0, -1)
    img = img * std + mean
    img = np.clip(img, 0, 1)

    gt_color = mask_to_color(gt_mask.cpu().numpy().astype(np.uint8))
    pred_color = mask_to_color(pred_mask.cpu().numpy().astype(np.uint8))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img); axes[0].set_title('Input Image'); axes[0].axis('off')
    axes[1].imshow(gt_color); axes[1].set_title('Ground Truth'); axes[1].axis('off')
    axes[2].imshow(pred_color); axes[2].set_title('Prediction'); axes[2].axis('off')
    plt.suptitle(f'Sample: {data_id}')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

def save_metrics_summary(results, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, 'evaluation_metrics.txt')
    with open(filepath, 'w') as f:
        f.write("EVALUATION RESULTS\n" + "=" * 50 + "\n")
        f.write(f"Mean IoU:          {results['mean_iou']:.4f}\n" + "=" * 50 + "\n\n")
        f.write("Per-Class IoU:\n" + "-" * 40 + "\n")
        for i, (name, iou) in enumerate(zip(class_names, results['class_iou'])):
            if not np.isnan(iou):
                f.write(f"  {name:<20}: {iou:.4f}\n")
            else:
                f.write(f"  {name:<20}: N/A\n")
    print(f"\nSaved evaluation metrics to {filepath}")

    fig, ax = plt.subplots(figsize=(10, 6))
    valid_iou = [iou if not np.isnan(iou) else 0 for iou in results['class_iou']]
    ax.bar(range(n_classes), valid_iou, color=[color_palette[i] / 255 for i in range(n_classes)], edgecolor='black')
    ax.set_xticks(range(n_classes))
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_ylabel('IoU')
    ax.set_title(f'Per-Class IoU (Mean: {results["mean_iou"]:.4f})')
    ax.set_ylim(0, 1)
    ax.axhline(y=results['mean_iou'], color='red', linestyle='--', label='Mean')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_class_metrics.png'), dpi=150, bbox_inches='tight')
    plt.close()

def resolve_dataset_directory(dataset_root):
    train_path = os.path.join(dataset_root, 'train', 'Color_Images')
    val_path = os.path.join(dataset_root, 'val', 'Color_Images')
    if os.path.isdir(train_path) and os.path.isdir(val_path): return dataset_root
    nested_root = os.path.join(dataset_root, os.path.basename(dataset_root))
    train_path = os.path.join(nested_root, 'train', 'Color_Images')
    val_path = os.path.join(nested_root, 'val', 'Color_Images')
    if os.path.isdir(train_path) and os.path.isdir(val_path): return nested_root
    return dataset_root # fallback

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description='Segmentation prediction script')
    parser.add_argument('--model_path', type=str, default=os.path.join(script_dir, 'best_unet_plusplus00.pth'), help='Path to trained model')
    
    # Defaults to the training dataset root to properly handle nesting
    default_dataset = os.path.abspath(os.path.join(script_dir, '..', 'Offroad_Segmentation_Training_Dataset'))
    parser.add_argument('--data_dir', type=str, default=default_dataset, help='Path to dataset')
    
    parser.add_argument('--output_dir', type=str, default='./predictions', help='Directory to save predictions')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_samples', type=int, default=5, help='Number of comparison visualizations to save')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    w, h = 960 // 2, 540 // 2
    w = int((w // 32) * 32)
    h = int((h // 32) * 32)

    transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    mask_transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
    ])

    print(f"Resolving dataset from {args.data_dir}...")
    dataset_root = resolve_dataset_directory(args.data_dir)
    val_dir = os.path.join(dataset_root, 'val')
    print(f"Loading validation exact path: {val_dir}...")
    valset = MaskDataset(data_dir=val_dir, transform=transform, mask_transform=mask_transform)
    val_loader = DataLoader(valset, batch_size=args.batch_size, shuffle=False)
    print(f"Loaded {len(valset)} samples")

    print(f"Loading U-Net++ model from {args.model_path}...")
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b4",
        encoder_weights=None,
        in_channels=3,
        classes=n_classes,
    )
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model = model.to(device)
    model.eval()
    print("Model loaded successfully!")

    masks_dir, masks_color_dir = os.path.join(args.output_dir, 'masks'), os.path.join(args.output_dir, 'masks_color')
    comparisons_dir = os.path.join(args.output_dir, 'comparisons')
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(masks_color_dir, exist_ok=True)
    os.makedirs(comparisons_dir, exist_ok=True)

    print(f"\nRunning evaluation on {len(valset)} images...")
    iou_scores, dice_scores, pixel_accuracies, all_class_iou, all_class_dice = [], [], [], [], []
    sample_count = 0

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Processing", unit="batch")
        for imgs, labels, data_ids in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)
            labels_squeezed = labels.squeeze(dim=1).long()
            predicted_masks = torch.argmax(outputs, dim=1)

            iou, class_iou = compute_iou(outputs, labels_squeezed, num_classes=n_classes)
            dice, class_dice = compute_dice(outputs, labels_squeezed, num_classes=n_classes)
            pixel_acc = compute_pixel_accuracy(outputs, labels_squeezed)

            iou_scores.append(iou); dice_scores.append(dice); pixel_accuracies.append(pixel_acc)
            all_class_iou.append(class_iou); all_class_dice.append(class_dice)

            for i in range(imgs.shape[0]):
                base_name = os.path.splitext(data_ids[i])[0]
                pred_mask = predicted_masks[i].cpu().numpy().astype(np.uint8)
                Image.fromarray(pred_mask).save(os.path.join(masks_dir, f'{base_name}_pred.png'))
                cv2.imwrite(os.path.join(masks_color_dir, f'{base_name}_pred_color.png'), cv2.cvtColor(mask_to_color(pred_mask), cv2.COLOR_RGB2BGR))
                
                if sample_count < args.num_samples:
                    save_prediction_comparison(imgs[i], labels_squeezed[i], predicted_masks[i], os.path.join(comparisons_dir, f'sample_{sample_count}_comparison.png'), data_ids[i])
                sample_count += 1
            pbar.set_postfix(iou=f"{iou:.3f}")

    results = {'mean_iou': np.nanmean(iou_scores), 'class_iou': np.nanmean(all_class_iou, axis=0)}
    print("\n" + "=" * 50 + "\nEVALUATION RESULTS\n" + "=" * 50 + f"\nMean IoU:          {results['mean_iou']:.4f}\n" + "=" * 50)
    save_metrics_summary(results, args.output_dir)

    print(f"\nPrediction complete! Check {args.output_dir}/")

if __name__ == "__main__":
    main()
