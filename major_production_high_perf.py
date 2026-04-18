#!/usr/bin/env python3
# Automatically generated from major.ipynb for stable execution
import os
import sys
import torch

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', line_buffering=True)


if __name__ == '__main__':
    print('🚀 Entering Main Execution Loop...')
    print("✅ All libraries installed!")
    
    print("🚀 Starting Major Production Script...")
    # ==========================================================================
    # 📚 IMPORT ALL LIBRARIES
    # ==========================================================================
     
    import os
    import sys
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import json
    import warnings
    import glob
    from pathlib import Path
    from datetime import datetime
    warnings.filterwarnings('ignore')
     
    # Medical imaging
    import nibabel as nib
    import SimpleITK as sitk
    import pydicom
    from pydicom import dcmread
     
    # Deep learning
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from torch.optim import Adam, AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
     
    # MONAI - Medical Open Network for AI
    from monai.data import Dataset, CacheDataset, DataLoader as MONAIDataLoader
    from monai.data import list_data_collate
    from monai.transforms import (
        MapLabelValued,
        Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
        Spacingd, ScaleIntensityRanged, CropForegroundd,
        RandCropByPosNegLabeld, RandRotate90d, RandFlipd,
        RandScaleIntensityd, RandShiftIntensityd, EnsureTyped,
        Resized, RandGaussianNoised, RandAdjustContrastd
    )
    from monai.networks.nets import UNet, AttentionUnet
    from monai.losses import DiceLoss, DiceCELoss, FocalLoss, TverskyLoss
    from monai.metrics import DiceMetric
    from monai.metrics.meandice import compute_dice
    from monai.inferers import sliding_window_inference
    import monai
     
    # Visualization
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.subplots import make_subplots
    from skimage import measure
    
    # Configure Plotly for VS Code
    pio.renderers.default = 'vscode'
    from scipy import ndimage
    from scipy.ndimage import zoom
    from scipy.spatial.distance import directed_hausdorff
     
    # Progress bars
    from tqdm.auto import tqdm
     
    # Set random seeds for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
     
    print("="*70)
    print("✅ ALL LIBRARIES IMPORTED SUCCESSFULLY!")
    print("="*70)
    print(f"PyTorch version: {torch.__version__}")
    print(f"MONAI version: {monai.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print("="*70)
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Selected device: {device}")
    
    # ======================================================
    # CUDA and CPU optimizations for RTX 5090 + Ryzen 9 9950X on Windows
    # ======================================================
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision('high')
    
    os.environ['OMP_NUM_THREADS'] = str(min(16, os.cpu_count() or 8))
    os.environ['MKL_NUM_THREADS'] = os.environ['OMP_NUM_THREADS']
    
    if torch.multiprocessing.get_start_method(allow_none=True) != 'spawn':
        torch.multiprocessing.set_start_method('spawn', force=True)
    
    base = "nsclc_radiomics"
    print(os.listdir(base))
    
    # === SET PATHS HERE ===
    
    NSCLC_ROOT = r"E:\aryan_v2"
    
    IMAGES_DIR = r"E:\aryan_v2\preprocessed\lung1\images"
    LABELS_DIR = r"E:\aryan_v2\preprocessed\lung1\labels"
    
    os.makedirs(IMAGES_DIR, exist_ok=True)
    os.makedirs(LABELS_DIR, exist_ok=True)
    
    image_files = [f for f in os.listdir(IMAGES_DIR) if f.endswith('.nii.gz')]
    label_files = [f for f in os.listdir(LABELS_DIR) if f.endswith('.nii.gz')]
    
    image_map = {f.replace('.nii.gz', ''): f for f in image_files}
    label_map = {f.replace('_mask.nii.gz', '').replace('.nii.gz', ''): f for f in label_files}
    common_ids = sorted(set(image_map.keys()) & set(label_map.keys()))
    
    if len(common_ids) == 0:
        raise RuntimeError('No matched image-label pairs found in IMAGES_DIR and LABELS_DIR')
    
    print(f"Found {len(common_ids)} matched scans (out of {len(image_files)} images, {len(label_files)} labels)")
    
    data_dicts = [
        {'image': os.path.join(IMAGES_DIR, image_map[cid]), 'label': os.path.join(LABELS_DIR, label_map[cid])}
        for cid in common_ids
    ]
    
    
    VIZ_DIR = "notebook_outputs/visualizations"
    os.makedirs(VIZ_DIR, exist_ok=True)
    
    def analyze_tumor_characteristics(image_path, label_path):
        """Analyze tumor size, location, and intensity characteristics"""
        img_data = nib.load(image_path).get_fdata()
        label_data = nib.load(label_path).get_fdata()
        
        # Tumor statistics
        tumor_voxels = np.sum(label_data > 0)
        total_voxels = np.prod(label_data.shape)
        tumor_percentage = (tumor_voxels / total_voxels) * 100
        
        # Intensity statistics in tumor region
        tumor_intensities = img_data[label_data > 0]
        
        return {
            'tumor_volume_voxels': tumor_voxels,
            'tumor_percentage': tumor_percentage,
            'mean_intensity': np.mean(tumor_intensities) if len(tumor_intensities) > 0 else 0,
            'std_intensity': np.std(tumor_intensities) if len(tumor_intensities) > 0 else 0,
            'min_intensity': np.min(tumor_intensities) if len(tumor_intensities) > 0 else 0,
            'max_intensity': np.max(tumor_intensities) if len(tumor_intensities) > 0 else 0
        }
    
    # Analyze first 10 samples (you can increase this)
    stats_list = []
    for i in range(min(10, len(image_files))):
        img_path = os.path.join(IMAGES_DIR, image_files[i])
        label_path = os.path.join(LABELS_DIR, label_files[i])
        stats = analyze_tumor_characteristics(img_path, label_path)
        stats['filename'] = image_files[i]
        stats_list.append(stats)
        print(f"Processed {i+1}/{min(10, len(image_files))}")
    
    # Create dataframe
    stats_df = pd.DataFrame(stats_list)
    print("\n" + "="*50)
    print("TUMOR STATISTICS SUMMARY")
    print("="*50)
    print(stats_df.describe())
    
    # Visualize statistics
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    axes[0, 0].hist(stats_df['tumor_percentage'], bins=20, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Tumor Volume Distribution (%)')
    axes[0, 0].set_xlabel('Tumor Percentage')
    axes[0, 0].set_ylabel('Frequency')
    
    axes[0, 1].hist(stats_df['mean_intensity'], bins=20, color='lightcoral', edgecolor='black')
    axes[0, 1].set_title('Mean Tumor Intensity Distribution')
    axes[0, 1].set_xlabel('Mean Intensity')
    axes[0, 1].set_ylabel('Frequency')
    
    axes[1, 0].scatter(stats_df['tumor_percentage'], stats_df['mean_intensity'], alpha=0.6)
    axes[1, 0].set_title('Tumor Volume vs Intensity')
    axes[1, 0].set_xlabel('Tumor Percentage')
    axes[1, 0].set_ylabel('Mean Intensity')
    
    axes[1, 1].boxplot([stats_df['min_intensity'], stats_df['mean_intensity'], stats_df['max_intensity']])
    axes[1, 1].set_title('Intensity Range in Tumors')
    axes[1, 1].set_xticklabels(['Min', 'Mean', 'Max'])
    axes[1, 1].set_ylabel('Intensity Value')
    
    plt.tight_layout()
    plt.savefig(os.path.join(VIZ_DIR, 'tumor_statistics.png'), dpi=300, bbox_inches='tight')
    plt# .show()
    
    def visualize_2d_slices(image_path, label_path, slice_idx=None):
        """Visualize CT scan and tumor in 2D slices"""
        img_data = nib.load(image_path).get_fdata()
        label_data = nib.load(label_path).get_fdata()
        
        # If slice index not provided, use middle slice
        if slice_idx is None:
            slice_idx = img_data.shape[2] // 2
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Axial view
        axes[0, 0].imshow(img_data[:, :, slice_idx], cmap='gray')
        axes[0, 0].set_title(f'Axial - CT Scan (Slice {slice_idx})')
        axes[0, 0].axis('off')
        axes[1, 0].imshow(img_data[:, :, slice_idx], cmap='gray')
        axes[1, 0].imshow(label_data[:, :, slice_idx], cmap='hot', alpha=0.5)
        axes[1, 0].set_title('Axial - Tumor Overlay')
        axes[1, 0].axis('off')
        
        # Sagittal view
        sag_slice = img_data.shape[0] // 2
        axes[0, 1].imshow(img_data[sag_slice, :, :], cmap='gray')
        axes[0, 1].set_title(f'Sagittal - CT Scan (Slice {sag_slice})')
        axes[0, 1].axis('off')
        
        axes[1, 1].imshow(img_data[sag_slice, :, :], cmap='gray')
        axes[1, 1].imshow(label_data[sag_slice, :, :], cmap='hot', alpha=0.5)
        axes[1, 1].set_title('Sagittal - Tumor Overlay')
        axes[1, 1].axis('off')
        
        # Coronal view
        cor_slice = img_data.shape[1] // 2
        axes[0, 2].imshow(img_data[:, cor_slice, :], cmap='gray')
        axes[0, 2].set_title(f'Coronal - CT Scan (Slice {cor_slice})')
        axes[0, 2].axis('off')
        
        axes[1, 2].imshow(img_data[:, cor_slice, :], cmap='gray')
        axes[1, 2].imshow(label_data[:, cor_slice, :], cmap='hot', alpha=0.5)
        axes[1, 2].set_title('Coronal - Tumor Overlay')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        return fig
    
    # Visualize first sample
    sample_idx = 0
    fig = visualize_2d_slices(
        os.path.join(IMAGES_DIR, image_files[sample_idx]),
        os.path.join(LABELS_DIR, label_files[sample_idx])
    )
    plt.savefig(os.path.join(VIZ_DIR, 'sample_2d_visualization.png'), dpi=300, bbox_inches='tight')
    plt# .show()
    
    print(f"Visualized: {image_files[sample_idx]}")
    
    def create_3d_tumor_visualization(image_path, label_path, threshold=0.5):
        """Create interactive 3D visualization of tumor"""
        print("Loading data...")
        img_data = nib.load(image_path).get_fdata()
        label_data = nib.load(label_path).get_fdata()
        
        # Downsample for faster visualization (optional)
        from scipy.ndimage import zoom
        zoom_factor = 0.5  # Adjust based on your needs
        img_data_ds = zoom(img_data, zoom_factor)
        label_data_ds = zoom(label_data, zoom_factor)
        
        print("Generating 3D mesh...")
        # Create isosurface for tumor
        verts, faces, normals, values = measure.marching_cubes(
            label_data_ds, 
            level=threshold,
            step_size=2  # Increase for faster rendering
        )
        
        # Create 3D mesh
        fig = go.Figure(data=[
            go.Mesh3d(
                x=verts[:, 0],
                y=verts[:, 1],
                z=verts[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                color='red',
                opacity=0.7,
                name='Tumor'
            )
        ])
        
        fig.update_layout(
            title='3D Lung Tumor Visualization',
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Z',
                aspectmode='data'
            ),
            width=900,
            height=700
        )
        
        return fig
    
    # Create 3D visualization
    print("Creating 3D visualization (this may take a minute)...")
    fig_3d = create_3d_tumor_visualization(
        os.path.join(IMAGES_DIR, image_files[sample_idx]),
        os.path.join(LABELS_DIR, label_files[sample_idx])
    )
    fig_3d.write_html(os.path.join(VIZ_DIR, 'tumor_3d_interactive.html'))
    fig_3d# .show()
    
    print("3D visualization saved! You can interact with it by rotating, zooming, and panning.")
    
    def train_epoch(model, loader, optimizer, loss_function, device, scaler):
        model.train()
        epoch_loss = 0
    
        for batch_data in tqdm(loader, desc="Training"):
            images = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)
    
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = loss_function(outputs, labels)
    
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
    
            epoch_loss += loss.item()
    
        return epoch_loss / len(loader)
     
     
    def val_epoch(model, loader, loss_function, dice_metric, device):
        """Fixed validation epoch"""
        model.eval()
        epoch_loss = 0
        step = 0
        
        with torch.no_grad():
            for batch_data in tqdm(loader, desc="Validation"):
                # Get images and labels
                images = batch_data["image"].to(device)
                labels = batch_data["label"].to(device)
                
                # Forward pass
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                
                # Calculate loss
                loss = loss_function(outputs, labels)
                epoch_loss += loss.item()
                
                # Calculate Dice metric
                outputs_onehot = torch.argmax(outputs, dim=1, keepdim=True)
                dice_metric(y_pred=outputs_onehot, y=labels)
                
                step += 1
        
        # Get final dice score
        dice_score = dice_metric.aggregate().item()
        dice_metric.reset()
        
        return epoch_loss / step, dice_score
    
    # === PERFORMANCE CONSTANTS ===
    NUM_WORKERS = 0
    BATCH_SIZE = 10
    VAL_BATCH_SIZE = 5
    CACHE_RATE = 0.0
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    from monai.networks.nets import UNet
    
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2
    ).to(device)
    
    loss_function = DiceCELoss(to_onehot_y=True, softmax=True).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=50)
    scaler = torch.amp.GradScaler('cuda')
    
    # === CHECKPOINT AND OUTPUT DIRS (EARLY DEFINITION FOR ALL CELLS) ===
    MODEL_DIR = "./nifti_data/models"
    OUTPUT_DIR = "./notebook_outputs/outputs"
    PRED_DIR = "./notebook_outputs/predictions"
    REPORT_DIR = "./notebook_outputs/reports"
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PRED_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    
    
    train_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),
    # #     MapLabelValued(keys=["label"], orig_labels=[0, 255], target_labels=[0, 1]),  # ← Fix 1
        CropForegroundd(keys=["image", "label"], source_key="image"),
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=(96, 96, 96),
            pos=3,
            neg=1,
            num_samples=1,
            allow_smaller=True
        ),
        RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(0, 2)),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.5),
        RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
        EnsureTyped(keys=["image", "label"]),
    ])
    
    val_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),
    # #     MapLabelValued(keys=["label"], orig_labels=[0, 255], target_labels=[0, 1]),  # ← Fix 1
        CropForegroundd(keys=["image", "label"], source_key="image"),
        EnsureTyped(keys=["image", "label"]),
    ])
    
    data_dicts = [{"image": os.path.join(IMAGES_DIR, img), 
                   "label": os.path.join(LABELS_DIR, lbl)} 
                  for img, lbl in zip(image_files, label_files)]
    
    from sklearn.model_selection import train_test_split
    train_files, val_files = train_test_split(data_dicts, test_size=0.2, random_state=42)
    
    # Use CacheDataset for better speed with 24GB VRAM available
    train_ds = CacheDataset(
        data=train_files, 
        transform=train_transforms, 
        cache_rate=CACHE_RATE,  # Cache 40% of training data
        num_workers=0
    )
    val_ds = Dataset(data=val_files, transform=val_transforms)
    
    # Optimized loaders for RTX 5090 with 24GB VRAM
    train_loader = DataLoader(
        train_ds, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=None,
        drop_last=True
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=VAL_BATCH_SIZE, 
        num_workers=NUM_WORKERS // 2,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=None
    )
    
    print(f"Training dataset: {len(train_ds)} samples")
    print(f"Validation dataset: {len(val_ds)} samples")
    
    
    def val_epoch(model, loader, loss_function, dice_metric, device):
        """Fixed validation epoch"""
        model.eval()
        epoch_loss = 0
        step = 0
        
        with torch.no_grad():
            for batch_data in tqdm(loader, desc="Validation"):
                # Get images and labels
                images = batch_data["image"].to(device)
                labels = batch_data["label"].to(device)
                
                # Forward pass
                outputs = model(images)
                
                # Calculate loss
                loss = loss_function(outputs, labels)
                epoch_loss += loss.item()
                
                # Calculate Dice metric
                outputs_onehot = torch.argmax(outputs, dim=1, keepdim=True)
                dice_metric(y_pred=outputs_onehot, y=labels)
                
                step += 1
        
        # Get final dice score
        dice_score = dice_metric.aggregate().item()
        dice_metric.reset()
        
        return epoch_loss / step, dice_score
    
    
    print("Checking label values...")
    for i, batch in enumerate(train_loader):
        labels = batch["label"]
        unique_vals = torch.unique(labels)
        print(f"Sample {i}: label shape={labels.shape}, unique values={unique_vals}")
        if i >= 5:  # Check first 5 batches only
            break
    
    print("="*70)
    print("🚀 STARTING TRAINING")
    print("="*70)
     
    # Initialize metric
    dice_metric = DiceMetric(include_background=False, reduction="mean")
     
    # Training parameters
    best_metric = 0
    history = {'train_loss': [], 'val_loss': [], 'val_dice': []}
    num_epochs = 10
     
    # Training loop
    for epoch in range(num_epochs):
        print(f"\n{'='*70}")
        print(f"EPOCH {epoch+1}/{num_epochs}")
        print(f"{'='*70}")
    
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, loss_function, device, scaler)
        
        # Validate
        val_loss, val_dice = val_epoch(model, val_loader, loss_function, dice_metric, device)
        
        # Update scheduler
        scheduler.step()
        
        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_dice'].append(val_dice)
        
        # Print metrics
        print(f"\n📊 Results:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  Val Dice:   {val_dice:.4f}")
        
        # Save best model
        if val_dice > best_metric:
            best_metric = val_dice
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"  ✅ New best model saved! Dice: {best_metric:.4f}")
        
        # Early stopping check
        if val_dice > 0.75:
            print(f"\n🎉 Excellent performance achieved! Dice > 0.75")
     
    print(f"\n{'='*70}")
    print(f"✅ TRAINING COMPLETE!")
    print(f"{'='*70}")
    print(f"Best Dice Score: {best_metric:.4f}")
    print(f"Model saved as: best_model.pth")
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_title('Loss Curves')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(history['val_dice'], label='Val Dice', color='green')
    axes[1].set_title('Dice Score')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Dice')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(VIZ_DIR, 'training_curves.png'), dpi=150)
    plt# .show()
    
    pd.DataFrame(history).to_csv(os.path.join(OUTPUT_DIR, 'training_history.csv'), index=False)
    print(f"Training history saved: {os.path.join(OUTPUT_DIR, 'training_history.csv')}")
    
    test_idx = 0
    test_image_path = val_files[test_idx]["image"]
    test_label_path = val_files[test_idx]["label"]
    
    # Load original
    original_image_nii = nib.load(test_image_path)
    original_image = original_image_nii.get_fdata()
    gt_label = nib.load(test_label_path).get_fdata()
    
    # Preprocess
    test_transforms = Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
        ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),
        EnsureTyped(keys=["image"]),
    ])
    
    test_data = test_transforms({"image": test_image_path})
    test_input = test_data["image"].unsqueeze(0).to(device)
    
    # Inference
    model.eval()
    with torch.no_grad():
        prediction = sliding_window_inference(
            inputs=test_input,
            roi_size=(96, 96, 96),
            sw_batch_size=4,
            predictor=model,
            overlap=0.5
        )
        prediction = torch.argmax(prediction, dim=1).cpu().numpy()[0]
    
    # Resize to original space
    zoom_factors = [
        original_image.shape[0] / prediction.shape[0],
        original_image.shape[1] / prediction.shape[1],
        original_image.shape[2] / prediction.shape[2],
    ]
    predicted_mask = zoom(prediction, zoom_factors, order=0)
    
    print("Inference complete!")
    
    class TumorSeverityAnalyzer:
        """Complete tumor severity analysis system"""
    
        def __init__(self, voxel_spacing=(1.0, 1.0, 1.0)):
            self.voxel_spacing = voxel_spacing
            self.voxel_volume_mm3 = np.prod(voxel_spacing)
    
        def extract_features(self, tumor_mask, ct_image):
            """Extract all tumor features"""
            features = {}
    
            tumor_voxels = (tumor_mask > 0).sum()
            tumor_volume_mm3 = tumor_voxels * self.voxel_volume_mm3
            tumor_volume_cm3 = tumor_volume_mm3 / 1000
    
            features['tumor_voxels'] = int(tumor_voxels)
            features['tumor_volume_mm3'] = float(tumor_volume_mm3)
            features['tumor_volume_cm3'] = float(tumor_volume_cm3)
    
            if tumor_voxels > 0:
                coords = np.argwhere(tumor_mask > 0)
                min_coords = coords.min(axis=0)
                max_coords = coords.max(axis=0)
                bbox_size = (max_coords - min_coords + 1) * self.voxel_spacing
    
                features['max_diameter_mm'] = float(bbox_size.max())
                features['min_diameter_mm'] = float(bbox_size.min())
    
                sphere_volume = (4 / 3) * np.pi * ((features['max_diameter_mm'] / 2) ** 3)
                features['sphericity'] = float(tumor_volume_mm3 / max(sphere_volume, 1.0))
    
                eroded = ndimage.binary_erosion(tumor_mask)
                surface = tumor_mask.astype(int) - eroded.astype(int)
                surface_voxels = surface.sum()
                features['surface_area_mm2'] = float(surface_voxels * self.voxel_volume_mm3 ** (2 / 3))
    
                features['compactness'] = float(
                    (features['surface_area_mm2'] ** 3) / max(tumor_volume_mm3 ** 2, 1.0)
                )
    
                centroid = ndimage.center_of_mass(tumor_mask)
                features['centroid_x'] = float(centroid[0])
                features['centroid_y'] = float(centroid[1])
                features['centroid_z'] = float(centroid[2])
    
                tumor_intensities = ct_image[tumor_mask > 0]
                features['mean_intensity'] = float(tumor_intensities.mean())
                features['std_intensity'] = float(tumor_intensities.std())
                features['median_intensity'] = float(np.median(tumor_intensities))
    
                labeled, num_components = ndimage.label(tumor_mask)
                features['num_components'] = int(num_components)
    
            return features
    
        def calculate_severity(self, features):
            """Calculate 0-100% severity score"""
            score = 0.0
    
            max_diameter = features.get('max_diameter_mm', 0)
            if max_diameter < 10:
                size_score = 5
            elif max_diameter < 20:
                size_score = 15
            elif max_diameter < 30:
                size_score = 25
            elif max_diameter < 50:
                size_score = 32
            elif max_diameter < 70:
                size_score = 38
            else:
                size_score = 40
            score += size_score
    
            compactness = features.get('compactness', 0)
            irregularity = min(compactness / 100, 1.0)
            score += irregularity * 20
    
            centroid_z = features.get('centroid_z', 0)
            score += 15 * (1 - abs(centroid_z - 128) / 128)
    
            num_components = features.get('num_components', 1)
            if num_components > 3:
                score += 15
            elif num_components > 1:
                score += 10
            else:
                score += 5
    
            std_intensity = features.get('std_intensity', 0)
            if std_intensity > 100:
                score += 10
            elif std_intensity > 50:
                score += 7
            else:
                score += 3
    
            return min(score, 100.0)
    
        def get_stage(self, severity_pct, max_diameter_mm):
            """Determine clinical stage"""
            if max_diameter_mm < 10:
                t_stage = "T1a"
            elif max_diameter_mm < 20:
                t_stage = "T1b"
            elif max_diameter_mm < 30:
                t_stage = "T1c"
            elif max_diameter_mm < 40:
                t_stage = "T2a"
            elif max_diameter_mm < 50:
                t_stage = "T2b"
            elif max_diameter_mm < 70:
                t_stage = "T3"
            else:
                t_stage = "T4"
    
            if severity_pct < 25:
                stage = "Stage I (Early)"
                risk = "Low Risk"
                color = "green"
            elif severity_pct < 45:
                stage = "Stage II (Localized)"
                risk = "Moderate Risk"
                color = "yellow"
            elif severity_pct < 65:
                stage = "Stage III (Advanced)"
                risk = "High Risk"
                color = "orange"
            else:
                stage = "Stage IV (Severe)"
                risk = "Critical Risk"
                color = "red"
    
            return t_stage, stage, risk, color
    
        def analyze(self, predicted_mask, ct_image):
            """Complete analysis"""
            features = self.extract_features(predicted_mask, ct_image)
            severity_pct = self.calculate_severity(features)
    
            max_diameter = features.get('max_diameter_mm', 0)
            t_stage, clinical_stage, risk_level, color = self.get_stage(severity_pct, max_diameter)
    
            report = {
                'tumor_volume_cm3': round(features.get('tumor_volume_cm3', 0), 2),
                'max_diameter_mm': round(max_diameter, 1),
                'min_diameter_mm': round(features.get('min_diameter_mm', 0), 1),
                'severity_percentage': round(severity_pct, 1),
                't_stage': t_stage,
                'clinical_stage': clinical_stage,
                'risk_level': risk_level,
                'severity_color': color,
                'sphericity': round(features.get('sphericity', 0), 3),
                'compactness': round(features.get('compactness', 0), 3),
                'num_nodules': features.get('num_components', 0),
                'mean_intensity': round(features.get('mean_intensity', 0), 1),
                'urgent_attention': severity_pct > 65,
                'biopsy_recommended': severity_pct > 45,
                'follow_up_months': 12 if severity_pct < 25 else (6 if severity_pct < 45 else 3),
                'raw_features': features
            }
    
            return report
    
    
    print("=" * 70)
    print("TUMOR SEVERITY ANALYSIS")
    print("=" * 70)
    
    analyzer = TumorSeverityAnalyzer(voxel_spacing=(1.0, 1.0, 1.0))
    severity_report = analyzer.analyze(predicted_mask, original_image)
    
    print("\nTUMOR MEASUREMENTS:")
    print(f"  Volume: {severity_report['tumor_volume_cm3']} cm3")
    print(f"  Max Diameter: {severity_report['max_diameter_mm']} mm")
    print(f"  Min Diameter: {severity_report['min_diameter_mm']} mm")
    print(f"  Nodules: {severity_report['num_nodules']}")
    
    print("\nSTAGING & CLASSIFICATION:")
    print(f"  T-Stage: {severity_report['t_stage']}")
    print(f"  Clinical Stage: {severity_report['clinical_stage']}")
    print(f"  Risk Level: {severity_report['risk_level']}")
    
    print(f"\nSEVERITY SCORE: {severity_report['severity_percentage']}%")
    severity_bar = "#" * int(severity_report['severity_percentage'] / 5)
    print(f"  [{severity_bar:<20}] ({severity_report['severity_color'].upper()})")
    
    print("\nRECOMMENDATIONS:")
    if severity_report['urgent_attention']:
        print("  URGENT: Immediate medical attention required!")
    if severity_report['biopsy_recommended']:
        print("  Biopsy recommended for definitive diagnosis")
    print(f"  Follow-up: Every {severity_report['follow_up_months']} months")
    
    with open(os.path.join(OUTPUT_DIR, 'severity_report.json'), 'w') as f:
        save_report = {k: v for k, v in severity_report.items() if k != 'raw_features'}
        json.dump(save_report, f, indent=2)
    
    print(f"\nSeverity report saved: {OUTPUT_DIR}/severity_report.json")
    print("=" * 70)
    
    
    def create_2d_visualization(ct_image, tumor_mask, severity_report):
        """2D multi-slice visualization"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('NSCLC Tumor Analysis - Multi-Slice View', fontsize=16, fontweight='bold')
    
        axes = axes.flatten()
        depth = ct_image.shape[2]
        slices = [depth // 6, depth // 3, depth // 2, 2 * depth // 3, 5 * depth // 6, max(depth - 10, 0)]
    
        for idx, slice_num in enumerate(slices):
            slice_num = min(slice_num, ct_image.shape[2] - 1)
            ct_slice = ct_image[:, :, slice_num]
            tumor_slice = tumor_mask[:, :, slice_num]
    
            axes[idx].imshow(ct_slice, cmap='gray', aspect='auto')
    
            if (tumor_slice > 0).any():
                tumor_overlay = np.ma.masked_where(tumor_slice == 0, tumor_slice)
                axes[idx].imshow(tumor_overlay, cmap='Reds', alpha=0.6, aspect='auto')
    
            tumor_count = int((tumor_slice > 0).sum())
            axes[idx].set_title(f'Slice {slice_num}\n{tumor_count} tumor voxels', fontsize=10)
            axes[idx].axis('off')
    
        fig.text(
            0.02,
            0.98,
            f"Severity: {severity_report['severity_percentage']}%\n"
            f"Stage: {severity_report['clinical_stage']}\n"
            f"Volume: {severity_report['tumor_volume_cm3']} cm3\n"
            f"Risk: {severity_report['risk_level']}",
            transform=fig.transFigure,
            fontsize=12,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
        )
    
        plt.tight_layout()
        return fig
    
    
    def create_3d_visualization(ct_image, tumor_mask, severity_report):
        """3D interactive visualization"""
        step = 2
        mask_ds = tumor_mask[::step, ::step, ::step]
    
        fig = go.Figure()
        tumor_voxels = int((mask_ds > 0).sum())
    
        if tumor_voxels > 100:
            try:
                verts, faces, normals, values = measure.marching_cubes(mask_ds, level=0.5)
                fig.add_trace(go.Mesh3d(
                    x=verts[:, 0],
                    y=verts[:, 1],
                    z=verts[:, 2],
                    i=faces[:, 0],
                    j=faces[:, 1],
                    k=faces[:, 2],
                    color='red',
                    opacity=0.7,
                    name='Tumor',
                    hoverinfo='name'
                ))
            except Exception:
                tumor_coords = np.argwhere(mask_ds > 0)
                if len(tumor_coords) > 10000:
                    choice = np.random.choice(len(tumor_coords), 10000, replace=False)
                    tumor_coords = tumor_coords[choice]
    
                fig.add_trace(go.Scatter3d(
                    x=tumor_coords[:, 0],
                    y=tumor_coords[:, 1],
                    z=tumor_coords[:, 2],
                    mode='markers',
                    marker=dict(size=2, color='red', opacity=0.6),
                    name='Tumor'
                ))
    
        fig.update_layout(
            title='3D Tumor Visualization',
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Z',
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.5)),
                aspectmode='data'
            ),
            width=800,
            height=800,
            showlegend=True
        )
    
        fig.add_annotation(
            text=f"<b>Severity: {severity_report['severity_percentage']}%</b><br>"
                 f"Stage: {severity_report['clinical_stage']}<br>"
                 f"Volume: {severity_report['tumor_volume_cm3']} cm3<br>"
                 f"Risk: {severity_report['risk_level']}",
            xref="paper",
            yref="paper",
            x=0.02,
            y=0.98,
            showarrow=False,
            font=dict(size=14),
            align="left",
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="black",
            borderwidth=2
        )
    
        return fig
    
    
    print("=" * 70)
    print("CREATING 2D + 3D VISUALIZATIONS")
    print("=" * 70)
    
    print("\n1. Creating 2D multi-slice view...")
    fig_2d = create_2d_visualization(original_image, predicted_mask, severity_report)
    plt# .show()
    
    viz_2d_path = os.path.join(VIZ_DIR, 'tumor_2d_multiview.png')
    fig_2d.savefig(viz_2d_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {viz_2d_path}")
    
    print("\n2. Creating 3D interactive visualization...")
    fig_3d = create_3d_visualization(original_image, predicted_mask, severity_report)
    fig_3d# .show()
    
    viz_3d_path = os.path.join(VIZ_DIR, 'tumor_3d_interactive.html')
    fig_3d.write_html(viz_3d_path)
    print(f"Saved: {viz_3d_path}")
    
    print("\nVisualizations complete!")
    print(f"   2D: {viz_2d_path}")
    print(f"   3D: {viz_3d_path}")
    print("=" * 70)
    
    
    # Paths already defined at top of inference section
    # (avoiding duplicate definitions)
    
    # ============================================================================
    # CELL 19: DRUG RECOMMENDATION SYSTEM
    # ============================================================================
    
    """
    Prototype recommendation layer for educational workflow support only.
    Not for clinical decision-making without specialist review.
    """
    
    LUNG_CANCER_DRUGS = {
        'chemotherapy': {
            'Cisplatin': {'efficacy': 0.75, 'stage': ['II', 'III', 'IV'], 'severity_range': (30, 100)},
            'Carboplatin': {'efficacy': 0.70, 'stage': ['II', 'III', 'IV'], 'severity_range': (30, 100)},
            'Pemetrexed': {'efficacy': 0.68, 'stage': ['III', 'IV'], 'severity_range': (40, 100), 'cell_type': 'non-squamous'},
            'Paclitaxel': {'efficacy': 0.72, 'stage': ['II', 'III', 'IV'], 'severity_range': (35, 100)},
            'Docetaxel': {'efficacy': 0.70, 'stage': ['III', 'IV'], 'severity_range': (40, 100)},
            'Gemcitabine': {'efficacy': 0.69, 'stage': ['III', 'IV'], 'severity_range': (40, 100)},
        },
        'targeted': {
            'Osimertinib': {'efficacy': 0.85, 'stage': ['III', 'IV'], 'biomarker': 'EGFR mutation', 'severity_range': (40, 100)},
            'Crizotinib': {'efficacy': 0.82, 'stage': ['IV'], 'biomarker': 'ALK rearrangement', 'severity_range': (50, 100)},
            'Erlotinib': {'efficacy': 0.78, 'stage': ['III', 'IV'], 'biomarker': 'EGFR mutation', 'severity_range': (40, 100)},
            'Alectinib': {'efficacy': 0.83, 'stage': ['IV'], 'biomarker': 'ALK rearrangement', 'severity_range': (50, 100)},
            'Bevacizumab': {'efficacy': 0.77, 'stage': ['III', 'IV'], 'severity_range': (45, 100), 'cell_type': 'non-squamous'},
        },
        'immunotherapy': {
            'Pembrolizumab': {'efficacy': 0.80, 'stage': ['III', 'IV'], 'biomarker': 'PD-L1 >50%', 'severity_range': (40, 100)},
            'Nivolumab': {'efficacy': 0.78, 'stage': ['III', 'IV'], 'severity_range': (40, 100)},
            'Atezolizumab': {'efficacy': 0.76, 'stage': ['II', 'III', 'IV'], 'severity_range': (35, 100)},
            'Durvalumab': {'efficacy': 0.74, 'stage': ['III', 'IV'], 'severity_range': (40, 100)},
        },
        'adjuvant': {
            'Vinorelbine': {'efficacy': 0.65, 'stage': ['I', 'II'], 'severity_range': (20, 50)},
            'Etoposide': {'efficacy': 0.70, 'stage': ['I', 'II', 'III'], 'severity_range': (25, 70)},
        }
    }
    
    
    class DrugRecommendationEngine:
        def __init__(self):
            self.drug_database = LUNG_CANCER_DRUGS
    
        def recommend_drugs(self, severity_report, patient_factors=None):
            """Recommend drugs based on severity and patient factors."""
            if patient_factors is None:
                patient_factors = {
                    'age': 65,
                    'performance_status': 1,
                    'biomarkers': {},
                    'cell_type': 'non-squamous'
                }
    
            severity_pct = severity_report['severity_percentage']
            stage = severity_report['clinical_stage'].split()[1].strip('()')
    
            recommendations = []
    
            for category, drugs in self.drug_database.items():
                for drug_name, drug_info in drugs.items():
                    min_sev, max_sev = drug_info['severity_range']
                    if not (min_sev <= severity_pct <= max_sev):
                        continue
    
                    if 'stage' in drug_info:
                        stage_match = any(item in stage for item in drug_info['stage'])
                        if not stage_match:
                            continue
    
                    if 'biomarker' in drug_info:
                        required_biomarker = drug_info['biomarker']
                        patient_biomarkers = patient_factors.get('biomarkers', {})
                        if required_biomarker not in str(patient_biomarkers):
                            continue
    
                    if 'cell_type' in drug_info:
                        if patient_factors.get('cell_type') != drug_info['cell_type']:
                            continue
    
                    base_score = drug_info['efficacy']
    
                    age = patient_factors.get('age', 65)
                    if age > 75:
                        base_score *= 0.9
    
                    performance = patient_factors.get('performance_status', 1)
                    if performance >= 3:
                        base_score *= 0.7
    
                    recommendations.append({
                        'drug_name': drug_name,
                        'category': category,
                        'efficacy_score': round(base_score, 2),
                        'rationale': self._generate_rationale(drug_info, stage, severity_pct)
                    })
    
            recommendations.sort(key=lambda item: item['efficacy_score'], reverse=True)
            return recommendations
    
        def _generate_rationale(self, drug_info, stage, severity):
            parts = []
            if 'stage' in drug_info:
                parts.append(f"Indicated for Stage {', '.join(drug_info['stage'])}")
            if severity > 60:
                parts.append("High efficacy needed")
            elif severity > 40:
                parts.append("Standard therapy")
            return "; ".join(parts)
    
    
    print("=" * 70)
    print("DRUG RECOMMENDATION SYSTEM")
    print("=" * 70)
    
    patient_factors = {
        'age': 65,
        'performance_status': 1,
        'biomarkers': {
            'EGFR': 'wild-type',
            'ALK': 'negative',
            'PD-L1': '50%'
        },
        'cell_type': 'non-squamous'
    }
    
    print("\nPatient Profile:")
    print(f"  Age: {patient_factors['age']}")
    print(f"  Performance Status: ECOG {patient_factors['performance_status']}")
    print(f"  Cell Type: {patient_factors['cell_type']}")
    print("  Note: demo knowledge base only, not medical advice.")
    
    engine = DrugRecommendationEngine()
    recommendations = engine.recommend_drugs(severity_report, patient_factors)
    
    print("\nTOP DRUG RECOMMENDATIONS:")
    print("=" * 70)
    for index, rec in enumerate(recommendations[:5], 1):
        print(f"\n{index}. {rec['drug_name']} ({rec['category'].title()})")
        print(f"   Efficacy Score: {rec['efficacy_score'] * 100:.0f}%")
        print(f"   Rationale: {rec['rationale']}")
    
    pd.DataFrame(recommendations[:10]).to_csv(
        os.path.join(OUTPUT_DIR, 'drug_recommendations.csv'), index=False
    )
    print(f"\nSaved: {OUTPUT_DIR}/drug_recommendations.csv")
    print("=" * 70)
    
    # ============================================================================
    # CELL 20: TREATMENT PROTOCOL GENERATION
    # ============================================================================
    
    """
    Prototype treatment protocol generator for workflow demonstration.
    """
    
    
    def create_treatment_protocol(recommendations, severity_report):
        """Generate treatment protocol."""
        severity_pct = severity_report['severity_percentage']
        stage = severity_report['clinical_stage']
    
        protocol = {
            'patient_status': {
                'severity': f"{severity_pct}%",
                'stage': stage,
                'risk': severity_report['risk_level']
            },
            'treatment_plan': []
        }
    
        if severity_pct >= 65:
            protocol['treatment_plan'].append({
                'line': 'First-line',
                'approach': 'Combination chemotherapy + immunotherapy',
                'drugs': [rec['drug_name'] for rec in recommendations[:2]],
                'duration': '4-6 cycles (12-18 weeks)',
                'monitoring': 'CT scan every 2 cycles',
                'notes': 'Aggressive approach for advanced disease'
            })
        elif severity_pct >= 45:
            protocol['treatment_plan'].append({
                'line': 'First-line',
                'approach': 'Chemotherapy with concurrent radiation',
                'drugs': [rec['drug_name'] for rec in recommendations[:2]],
                'duration': '6-8 weeks',
                'monitoring': 'Weekly blood tests, CT after 6 weeks',
                'notes': 'Curative intent with combined modality'
            })
        else:
            protocol['treatment_plan'].append({
                'line': 'Adjuvant',
                'approach': 'Surgery followed by chemotherapy',
                'drugs': [rec['drug_name'] for rec in recommendations[:1]],
                'duration': '4 cycles post-surgery',
                'monitoring': 'CT every 3 months for 2 years',
                'notes': 'Prevent recurrence after surgical resection'
            })
    
        if severity_pct >= 50:
            protocol['treatment_plan'].append({
                'line': 'Second-line (if progression)',
                'approach': 'Alternative targeted or immune therapy',
                'drugs': [rec['drug_name'] for rec in recommendations[2:4]],
                'duration': 'Until progression or toxicity',
                'monitoring': 'CT every 2 months',
                'notes': 'For disease progression on first-line'
            })
    
        if severity_pct < 25:
            protocol['follow_up'] = 'Every 12 months for 5 years'
        elif severity_pct < 45:
            protocol['follow_up'] = 'Every 6 months for 3 years, then annually'
        else:
            protocol['follow_up'] = 'Every 3 months for 2 years, then every 6 months'
    
        protocol['lifestyle'] = [
            'Smoking cessation (critical)',
            'Pulmonary rehabilitation program',
            'Nutritional support',
            'Palliative care consultation for symptom management'
        ]
    
        return protocol
    
    
    print("=" * 70)
    print("TREATMENT PROTOCOL")
    print("=" * 70)
    
    protocol = create_treatment_protocol(recommendations, severity_report)
    
    print("\nPatient Status:")
    print(f"  Severity: {protocol['patient_status']['severity']}")
    print(f"  Stage: {protocol['patient_status']['stage']}")
    print(f"  Risk: {protocol['patient_status']['risk']}")
    
    for plan in protocol['treatment_plan']:
        print(f"\n{'=' * 70}")
        print(f"{plan['line']} Treatment:")
        print(f"{'=' * 70}")
        print(f"Approach: {plan['approach']}")
        print(f"Drugs: {', '.join(plan['drugs'])}")
        print(f"Duration: {plan['duration']}")
        print(f"Monitoring: {plan['monitoring']}")
        print(f"Notes: {plan['notes']}")
    
    print(f"\nFollow-up Schedule: {protocol['follow_up']}")
    print("\nLifestyle Recommendations:")
    for rec in protocol['lifestyle']:
        print(f"  - {rec}")
    
    with open(os.path.join(OUTPUT_DIR, 'treatment_protocol.json'), 'w') as f:
        json.dump(protocol, f, indent=2)
    
    print(f"\nSaved: {OUTPUT_DIR}/treatment_protocol.json")
    print("=" * 70)
    
    # ============================================================================
    # CELL 21: MULTI-METRIC EVALUATION
    # ============================================================================
    
    """
    Evaluates segmentation output with multiple overlap and error metrics.
    """
    
    
    def calculate_all_metrics(prediction, ground_truth):
        """Calculate comprehensive evaluation metrics."""
        pred_binary = (prediction > 0).astype(np.uint8)
        gt_binary = (ground_truth > 0).astype(np.uint8)
    
        pred_flat = pred_binary.flatten()
        gt_flat = gt_binary.flatten()
    
        tp = ((pred_flat == 1) & (gt_flat == 1)).sum()
        tn = ((pred_flat == 0) & (gt_flat == 0)).sum()
        fp = ((pred_flat == 1) & (gt_flat == 0)).sum()
        fn = ((pred_flat == 0) & (gt_flat == 1)).sum()
    
        metrics = {}
        metrics['Dice'] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
        metrics['IoU'] = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
        metrics['Sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics['Specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['Precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0
        if metrics['Precision'] + metrics['Sensitivity'] > 0:
            metrics['F1'] = (
                2 * metrics['Precision'] * metrics['Sensitivity'] /
                (metrics['Precision'] + metrics['Sensitivity'])
            )
        else:
            metrics['F1'] = 0
    
        vol_pred = pred_binary.sum()
        vol_gt = gt_binary.sum()
        metrics['Volume_Similarity'] = (
            1 - abs(vol_pred - vol_gt) / (vol_pred + vol_gt)
            if (vol_pred + vol_gt) > 0 else 0
        )
    
        if tp > 0:
            pred_points = np.argwhere(pred_binary)
            gt_points = np.argwhere(gt_binary)
            metrics['Hausdorff'] = max(
                directed_hausdorff(pred_points, gt_points)[0],
                directed_hausdorff(gt_points, pred_points)[0]
            )
        else:
            metrics['Hausdorff'] = float('inf')
    
        metrics['TP'] = int(tp)
        metrics['TN'] = int(tn)
        metrics['FP'] = int(fp)
        metrics['FN'] = int(fn)
        return metrics
    
    
    print("=" * 70)
    print("MULTI-METRIC EVALUATION")
    print("=" * 70)
    
    metrics = calculate_all_metrics(predicted_mask, gt_label)
    
    print("\nSEGMENTATION PERFORMANCE:")
    print("=" * 70)
    print(f"{'Metric':<25s} {'Score':<16s}")
    print("-" * 70)
    
    for name, value in metrics.items():
        if name in ['TP', 'TN', 'FP', 'FN']:
            continue
        if name == 'Hausdorff':
            if value == float('inf'):
                print(f"{name:<25s} {'N/A (no overlap)':<16s}")
            else:
                print(f"{name:<25s} {value:>8.2f} voxels")
        else:
            print(f"{name:<25s} {value:>8.4f}")
    
    print("-" * 70)
    print("\nConfusion Matrix:")
    print(f"  True Positives:  {metrics['TP']:,}")
    print(f"  True Negatives:  {metrics['TN']:,}")
    print(f"  False Positives: {metrics['FP']:,}")
    print(f"  False Negatives: {metrics['FN']:,}")
    
    pd.DataFrame([metrics]).to_csv(
        os.path.join(OUTPUT_DIR, 'evaluation_metrics.csv'), index=False
    )
    print(f"\nSaved: {OUTPUT_DIR}/evaluation_metrics.csv")
    print("=" * 70)
    
    print("\nALL CRITICAL CELLS (17-21) COMPLETE!")
    print("Saving all results...")
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'best_dice': best_metric,
        'epoch': num_epochs
    }, os.path.join(MODEL_DIR, 'final_model.pth'))
    
    pred_nii = nib.Nifti1Image(predicted_mask.astype(np.uint8), original_image_nii.affine)
    nib.save(pred_nii, os.path.join(PRED_DIR, 'prediction.nii.gz'))
    
    print("All results saved!")
    
    top_drug = recommendations[0] if recommendations else {'drug_name': 'N/A', 'efficacy_score': 0.0}
    summary = f"""
    NSCLC-RADIOMICS LUNG TUMOR ANALYSIS - COMPLETE
    {'=' * 70}
    
    MODEL PERFORMANCE:
      Best Dice Score: {best_metric:.4f}
      IoU: {metrics['IoU']:.4f}
      Sensitivity: {metrics['Sensitivity']:.4f}
      Specificity: {metrics['Specificity']:.4f}
    
    TUMOR ANALYSIS:
      Severity: {severity_report['severity_percentage']}%
      Stage: {severity_report['clinical_stage']}
      Risk: {severity_report['risk_level']}
      Volume: {severity_report['tumor_volume_cm3']} cm3
    
    TREATMENT:
      Top Drug: {top_drug['drug_name']}
      Efficacy: {top_drug['efficacy_score'] * 100:.0f}%
      Protocol: {protocol['treatment_plan'][0]['approach']}
    
    FILES GENERATED:
      - {OUTPUT_DIR}/severity_report.json
      - {OUTPUT_DIR}/drug_recommendations.csv
      - {OUTPUT_DIR}/treatment_protocol.json
      - {OUTPUT_DIR}/evaluation_metrics.csv
      - {VIZ_DIR}/tumor_2d_multiview.png
      - {VIZ_DIR}/tumor_3d_interactive.html
      - {MODEL_DIR}/best_model.pth
    
    IMPORTANT:
      This recommendation layer is a prototype and must not be used as clinical advice.
    
    {'=' * 70}
    PROJECT COMPLETE!
    """
    
    print(summary)
    
    with open(os.path.join(REPORT_DIR, 'final_summary.txt'), 'w') as f:
        f.write(summary)
    
    
