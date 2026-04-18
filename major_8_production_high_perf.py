#!/usr/bin/env python3
# Automatically generated from major (8).ipynb for stable execution
import os
import sys
import torch

# Handle Windows UTF-8 and console buffering
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', line_buffering=True)

def check_disk_space():
    import shutil
    total, used, free = shutil.disk_usage("E:")
    return free / (1024**3)

if __name__ == '__main__':
    print('🚀 Entering Main Execution Loop...')
    
    # ==========================================================================
    # 📚 IMPORT LIBRARIES
    # ==========================================================================
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import json
    import warnings
    import glob
    from pathlib import Path
    from datetime import datetime
    from sklearn.model_selection import train_test_split
    import psutil
    import nibabel as nib
    from tqdm.auto import tqdm
    import monai
    from monai.data import Dataset, DataLoader, pad_list_data_collate
    from monai.transforms import (
        Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
        Spacingd, ScaleIntensityRanged, CropForegroundd,
        RandCropByPosNegLabeld, RandRotate90d, RandFlipd,
        RandScaleIntensityd, RandShiftIntensityd, EnsureTyped,
        Resized, SpatialPadd, RandGaussianNoised, RandAdjustContrastd,
        MapTransform, Lambdad
    )
    from monai.networks.nets import UNet
    from monai.losses import DiceLoss, DiceCELoss, FocalLoss
    from monai.metrics import DiceMetric
    from monai.inferers import sliding_window_inference
    
    warnings.filterwarnings('ignore')
    
    # ======================================================
    # 🚀 SYSTEM OPTIMIZATIONS
    # ======================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision('high')
    
    # ======================================================
    # 📂 PATH CONFIGURATION
    # ======================================================
    NSCLC_ROOT = r"E:\aryan_v2"
    IMAGES_DIR = r"E:\aryan_v2\preprocessed\lung1\images"
    LABELS_DIR = r"E:\aryan_v2\preprocessed\lung1\labels"
    VIZ_DIR = "v8_outputs/visualizations"
    MODEL_DIR = "v8_outputs/models"
    
    os.makedirs(VIZ_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    print(f"✅ Scanning directories...")
    image_files = sorted([f for f in os.listdir(IMAGES_DIR) if f.endswith('.nii.gz')])
    label_files = sorted([f for f in os.listdir(LABELS_DIR) if f.endswith('.nii.gz')])
    print(f"Found {len(image_files)} images and {len(label_files)} labels.")

    # Match IDs (Robust matching)
    image_map = {f.replace('.nii.gz', ''): f for f in image_files}
    label_map = {f.replace('_mask.nii.gz', '').replace('.nii.gz', ''): f for f in label_files}
    common_ids = sorted(set(image_map.keys()) & set(label_map.keys()))
    
    data_dicts = [
        {'image': os.path.join(IMAGES_DIR, image_map[cid]), 'label': os.path.join(LABELS_DIR, label_map[cid])}
        for cid in common_ids
    ]
    print(f"✅ Matched {len(data_dicts)} scans for training.")

    # ======================================================
    # 🧪 TRANSFORMS (PERFORMANCE PATCH)
    # ======================================================
    TRAIN_CROP_SIZE = (96, 96, 96)
    VAL_SIZE = (128, 128, 128)

    class SnapLabelBinaryd(MapTransform):
        def __call__(self, data):
            d = dict(data)
            for key in self.key_iterator(d):
                d[key] = (d[key] > 0.5).float().round().long()
            return d

    train_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        # ⭐ Performance Patch: 1.0mm isotropic resolution
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),
        Lambdad(keys=["label"], func=lambda x: (x > 0).astype(np.int64)),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        SpatialPadd(keys=["image", "label"], spatial_size=TRAIN_CROP_SIZE, mode="constant"),
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=TRAIN_CROP_SIZE,
            pos=19, # 95% tumor focus
            neg=1,
            num_samples=4,
            allow_smaller=True
        ),
        RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(0, 2)),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandScaleIntensityd(keys=["image"], factors=0.2, prob=0.5),
        RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
        EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.long)),
    ])

    val_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),
        SnapLabelBinaryd(keys=["label"]),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        Resized(keys=["image", "label"], spatial_size=VAL_SIZE, mode=("trilinear", "nearest")),
        EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.long)),
    ])

    # ======================================================
    # 📦 DATA LOADERS (STABILITY HARDENING)
    # ======================================================
    train_files, val_files = train_test_split(data_dicts, test_size=0.2, random_state=42)
    
    # ⭐ Hardening: 0 workers and 0 cache to prevent Windows crashes and CPU OOM
    train_ds = Dataset(data=train_files, transform=train_transforms)
    val_ds = Dataset(data=val_files, transform=val_transforms)

    train_loader = DataLoader(
        train_ds, batch_size=2, shuffle=True, 
        num_workers=0, pin_memory=True, drop_last=True,
        collate_fn=pad_list_data_collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, num_workers=0, pin_memory=True,
        collate_fn=pad_list_data_collate
    )
    print(f"✅ DataLoaders ready. (Workers=0, Cache=Disabled for Windows stability)")

    # ======================================================
    # 🧠 MODEL & LOSS (PERFORMANCE PATCH)
    # ======================================================
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2
    ).to(device)

    # ⭐ Performance Patch: Weighted Loss for small tumors
    loss_function = DiceCELoss(
        softmax=True, 
        to_onehot_y=True, 
        weight=torch.tensor([0.2, 0.8]).to(device) # High weight for tumor class
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
    dice_metric = DiceMetric(include_background=False, reduction="mean")

    # ======================================================
    # 🔄 TRAINING LOOP
    # ======================================================
    NUM_EPOCHS = 60
    best_metric = 0
    history = {'train_loss': [], 'val_loss': [], 'val_dice': []}

    print("🚀 Starting Training Loop...")
    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        
        for batch_data in progress_bar:
            inputs, labels = batch_data["image"].to(device), batch_data["label"].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            progress_bar.set_postfix({"loss": loss.item()})
        
        avg_train_loss = epoch_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for val_data in val_loader:
                v_inputs, v_labels = val_data["image"].to(device), val_data["label"].to(device)
                v_outputs = model(v_inputs)
                v_loss = loss_function(v_outputs, v_labels)
                val_loss += v_loss.item()
                
                v_outputs_argmax = torch.argmax(v_outputs, dim=1, keepdim=True)
                dice_metric(y_pred=v_outputs_argmax, y=v_labels)
        
        avg_val_loss = val_loss / len(val_loader)
        metric = dice_metric.aggregate().item()
        dice_metric.reset()
        scheduler.step()
        
        history['val_loss'].append(avg_val_loss)
        history['val_dice'].append(metric)

        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, Dice={metric:.4f}")

        # Save Best
        if metric > best_metric:
            best_metric = metric
            if check_disk_space() > 1.0:
                torch.save(model.state_dict(), os.path.join(MODEL_DIR, "best_model_v8.pth"))
                print(f"🏆 New best model saved! (Dice: {best_metric:.4f})")

    # Final Visualization
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.legend(); plt.title("Loss Curves")
    plt.subplot(1, 2, 2)
    plt.plot(history['val_dice'], label='Val Dice', color='green')
    plt.legend(); plt.title("Dice Score")
    plt.savefig(os.path.join(VIZ_DIR, 'training_summary.png'))
    print("✅ Training Complete. Summary saved to v8_outputs/")
