import matplotlib.pyplot as plt
import numpy as np
import os

script_dir = os.path.dirname(os.path.abspath(__file__))

def parse_txt(file_path, block_identifier=None):
    if not os.path.exists(file_path): return [], []
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    val_ious = []
    val_accs = []
    
    in_block = True if block_identifier is None else False
    
    for line in lines:
        if block_identifier and block_identifier in line:
            in_block = True
            continue
        if in_block and "MODEL " in line and block_identifier not in line:
            in_block = False 
            
        if not in_block:
            continue
        
        parts = line.split()
        if len(parts) >= 8 and parts[0].isdigit():
            try:
                val_ious.append(float(parts[4]))
                val_accs.append(float(parts[8]))
            except ValueError:
                continue
    return val_ious, val_accs

def main():
    combined_log = os.path.join(script_dir, 'COMBINED_ALL_EPOCH_TRAINING_LOGS.txt')
    resume_log = os.path.join(script_dir, 'train_stats', 'evaluation_metrics.txt')

    # Parse Segformer
    seg_iou, seg_acc = parse_txt(combined_log, "MODEL 1")
    
    # Parse Unet++ Base
    unet_iou_base, unet_acc_base = parse_txt(combined_log, "MODEL 2")
    
    # Parse Unet++ Resume
    unet_iou_resume, unet_acc_resume = parse_txt(resume_log)
    
    # Combine Unet++ 
    unet_iou = unet_iou_base + unet_iou_resume
    unet_acc = unet_acc_base + unet_acc_resume

    epochs_seg = range(1, len(seg_iou) + 1)
    epochs_unet = range(1, len(unet_iou) + 1)

    output_dir = os.path.join(script_dir, 'Hackathon_Final_Graphs')
    os.makedirs(output_dir, exist_ok=True)

    # 1. Plot IoU Comparison
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_seg, seg_iou, label='SegFormer (mit_b4)', color='blue', linewidth=2)
    plt.plot(epochs_unet, unet_iou, label='U-Net++ (efficientnet-b4)', color='green', linewidth=2)
    plt.axvline(x=len(unet_iou_base), color='red', linestyle='--', alpha=0.7, label='Gradient Accumulation Enabled')
    
    plt.title('Validation IoU Progression Comparison', fontsize=14, fontweight='bold')
    plt.xlabel('Training Epochs', fontsize=12)
    plt.ylabel('Intersection over Union (IoU)', fontsize=12)
    plt.legend(loc='lower right')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Model_Comparison_IoU.png'), dpi=300)
    plt.close()

    # 2. Plot Accuracy Comparison
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_seg, [a * 100 for a in seg_acc], label='SegFormer (mit_b4)', color='blue', linewidth=2)
    plt.plot(epochs_unet, [a * 100 for a in unet_acc], label='U-Net++ (efficientnet-b4)', color='green', linewidth=2)
    plt.axvline(x=len(unet_iou_base), color='red', linestyle='--', alpha=0.7, label='Gradient Accumulation Enabled')

    plt.title('Validation Pixel Accuracy Comparison', fontsize=14, fontweight='bold')
    plt.xlabel('Training Epochs', fontsize=12)
    plt.ylabel('Pixel Accuracy (%)', fontsize=12)
    plt.legend(loc='lower right')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Model_Comparison_Accuracy.png'), dpi=300)
    plt.close()

    print(f"Brilliant! The competition graphs have been perfectly created in {output_dir}")

if __name__ == '__main__':
    main()
