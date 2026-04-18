# ============================================================================
# 📚 IMPORT ALL LIBRARIES
# ============================================================================
 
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
# MONAI
from monai.data import Dataset, CacheDataset, DataLoader as MonaiDataLoader
from monai.data import list_data_collate
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, CropForegroundd,
    RandCropByPosNegLabeld, RandRotate90d, RandFlipd,
    RandScaleIntensityd, RandShiftIntensityd, EnsureTyped,
    Resized, SpatialPadd, RandGaussianNoised, RandAdjustContrastd,
    MapTransform,              # ← needed for SnapLabelBinaryd
)
from monai.config import KeysCollection  # ← needed for SnapLabelBinaryd
from monai.networks.nets import UNet, AttentionUnet
from monai.losses import DiceLoss, DiceCELoss, FocalLoss, TverskyLoss
from monai.metrics import DiceMetric
from monai.metrics.meandice import compute_dice
from monai.inferers import sliding_window_inference
import monai
 
# Visualization
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from skimage import measure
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
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print("="*70)

base = "/kaggle/input/datasets/pruthz/vsdbsdr"

print(os.listdir(base))
import os
import glob
import numpy as np
from tqdm import tqdm

# === SET PATHS HERE ===

NSCLC_ROOT = "/kaggle/input/datasets/pruthz/vsdbsdr"

IMAGES_DIR = "/kaggle/input/datasets/pruthz/vsdbsdr/images"
LABELS_DIR = "/kaggle/input/datasets/pruthz/vsdbsdr/labels"

os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(LABELS_DIR, exist_ok=True)
image_files = sorted([f for f in os.listdir(IMAGES_DIR) if f.endswith('.nii')])
label_files = sorted([f for f in os.listdir(LABELS_DIR) if f.endswith('.nii')])
print(f"Found {len(image_files)} scans")
VIZ_DIR = "/kaggle/working/visualizations"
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
plt.show()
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
plt.show()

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
fig_3d.show()

print("3D visualization saved! You can interact with it by rotating, zooming, and panning.") 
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
# ── Block A: constants + SnapLabelBinaryd class ──────────────────
TRAIN_CROP_SIZE = (96,  96,  96)   # 96 / 16 = 6  ✓  UNet skip-conn safe
VAL_SIZE        = (128, 128, 128)  # 128 / 16 = 8 ✓  UNet skip-conn safe

class SnapLabelBinaryd(MapTransform):
    """
    Metadata-safe label binarisation.
    Handles: raw 0/1, raw 0/255, and float residuals from Spacingd resampling.
    Inherits MapTransform so MONAI's metadata chain is fully preserved.
    """
    def __init__(self, keys: KeysCollection):
        super().__init__(keys)

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            d[key] = d[key].float().round().clamp(0, 1).long()
        return d

print("✅ SnapLabelBinaryd class defined.")
train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 1.5), mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),
    Lambdad(keys=["label"], func=lambda x: (x > 0).astype(np.int64)),
    CropForegroundd(keys=["image", "label"], source_key="image"),
    SpatialPadd(keys=["image", "label"], spatial_size=(96, 96, 96), mode="constant"),
    
    # ⭐ CRITICAL: Use pos=19, neg=1 (95% tumor patches!)
    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=(96, 96, 96),
        pos=19,  # ⭐ 95% tumor samples
        neg=1,   # ⭐ 5% background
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
    Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 1.5),
             mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400,
                         b_min=0.0, b_max=1.0, clip=True),

    SnapLabelBinaryd(keys=["label"]),

    CropForegroundd(keys=["image", "label"], source_key="image"),

    # THE FIX: resize to exact fixed size divisible by 16
    Resized(
        keys=["image", "label"],
        spatial_size=VAL_SIZE,          # 128³, 128/16=8 ✓
        mode=("trilinear", "nearest"),   # nearest keeps labels binary
    ),

    EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.long)),
])

print(f"✅ Transforms ready")
print(f"   Train crop : {TRAIN_CROP_SIZE}  (96/16=6 ✓ — UNet skip-conn safe)")
print(f"   Val volume : {VAL_SIZE}  (128/16=8 ✓ — UNet skip-conn safe)")
print(f"   Tumour sampling: pos=19, neg=1 (95% tumour patches) — unchanged")
'''
from monai.data import list_data_collate, pad_list_data_collate
 
def custom_collate(batch):
    """
    Handles:
    1. num_samples > 1 (list of dicts)
    2. Variable patch sizes (from allow_smaller=True)
    """
    # Flatten nested lists
    flattened = []
    for item in batch:
        if isinstance(item, list):
            flattened.extend(item)
        else:
            flattened.append(item)
    
    # Use padding collate to handle different sizes
    return pad_list_data_collate(flattened)
 
print("✅ Custom collate function created")
'''
from monai.data import Dataset
from sklearn.model_selection import train_test_split
import psutil, os

# ─────────────────────────────────────────────────────────────────────────────
# FINAL OOM FIX: NO CACHING.
# Datasets this large (even 60 cached samples) coupled with multi-processing 
# in Kaggle repeatedly leads to fragmentation and memory spikes.
#
# By swapping the order of Crop/Spacing in cell 11, the pipeline is now fast 
# enough to run on-the-fly without needing any caching!
# ─────────────────────────────────────────────────────────────────────────────

# Build file list
data_dicts = [
    {"image": os.path.join(IMAGES_DIR, img),
     "label": os.path.join(LABELS_DIR, lbl)}
    for img, lbl in zip(image_files, label_files)
]

train_files, val_files = train_test_split(data_dicts, test_size=0.2, random_state=42)

print(f"📦 Dataset split  |  train={len(train_files)}  val={len(val_files)}")
print()

# Show available RAM
ram = psutil.virtual_memory()
print(f"💾 Available RAM : {ram.available/1e9:.1f} GB  (total {ram.total/1e9:.1f} GB)")

print("⏳ Initializing standard Dataset (100% immune to Out-of-Memory crashes)...")

train_ds = Dataset(data=train_files, transform=train_transforms)
val_ds   = Dataset(data=val_files, transform=val_transforms)

print(f"\n✅ Dataset ready  |  train={len(train_ds)}  val={len(val_ds)}")
print(f"   RAM used now: {psutil.virtual_memory().used/1e9:.1f} GB")

from monai.data import DataLoader, pad_list_data_collate
import psutil, os

# ─────────────────────────────────────────────────────────────────────────────
# DataLoader notes for PersistentDataset:
#
# • num_workers: each worker reads a pre-processed .pt file from disk and
#   runs ONLY the random augmentation transforms.  2–4 workers is enough
#   because the bottleneck is now GPU compute, not IO decoding.
#   (With CacheDataset, workers operated on in-memory tensors — faster but
#    was causing the OOM crash when the parent process had 6+ GB already loaded)
#
# • persistent_workers=True: keeps workers alive between epochs.
#   Safe with PersistentDataset; each worker holds its disk file handle open
#   but NOT the full tensor → no RAM accumulation across epochs.
#
# • prefetch_factor=2: each worker pre-loads 2 batches ahead.
#   Keeps GPU fed without buffering large volumes.
# ─────────────────────────────────────────────────────────────────────────────

# Determine safe num_workers based on available CPU cores
CPU_COUNT     = os.cpu_count() or 4
TRAIN_WORKERS = min(4, CPU_COUNT - 1)   # leave 1 core free for the main process
VAL_WORKERS   = min(2, CPU_COUNT - 1)

train_loader = DataLoader(
    train_ds,
    batch_size=2,               # Reduced from 4 → 2 to further cut RAM per batch
                                # (each 96³ float32 volume ≈ 3.5 MB;
                                #  batch=2 + 2 prefetch = 4 volumes ≈ 14 MB in RAM)
    shuffle=True,
    num_workers=TRAIN_WORKERS,
    pin_memory=True,
    drop_last=True,
    collate_fn=pad_list_data_collate,
    persistent_workers=True,
    prefetch_factor=2,
)

val_loader = DataLoader(
    val_ds,
    batch_size=1,               # 1 full 96³ volume at a time for sliding window
    num_workers=VAL_WORKERS,
    pin_memory=True,
    collate_fn=pad_list_data_collate,
    persistent_workers=True,
    prefetch_factor=2,
)

ram = psutil.virtual_memory()
print(f"✅ DataLoaders ready")
print(f"   train : {len(train_loader)} steps/epoch  "
      f"(batch={train_loader.batch_size},  workers={TRAIN_WORKERS})")
print(f"   val   : {len(val_loader)} steps/epoch  "
      f"(batch=1,  workers={VAL_WORKERS})")
print(f"   RAM   : {ram.available/1e9:.1f} GB free of {ram.total/1e9:.1f} GB total")
print(f"\n💡 Per-epoch RAM budget:")
print(f"   • Each 96³ float32 volume ≈ 3.5 MB")
print(f"   • batch=2 × 2 prefetch = ~14 MB in RAM at any moment")
print(f"   • No full-dataset tensor in memory (PersistentDataset reads from disk)")

from monai.losses import DiceLoss, FocalLoss
import torch.nn as nn
 
class CombinedLoss(nn.Module):
    """Dice + Focal with heavy tumor weighting"""
    def __init__(self, device):
        super().__init__()
        self.dice = DiceLoss(
            include_background=False,
            to_onehot_y=True,
            softmax=True,
            squared_pred=True
        )
        self.focal = FocalLoss(
            include_background=False,
            to_onehot_y=True,
            weight=torch.tensor([1.0, 20.0]).to(device),  # ⭐ 20x tumor weight!
            gamma=2.0
        )
    
    def forward(self, pred, target):
        dice_loss = self.dice(pred, target)
        focal_loss = self.focal(pred, target)
        return dice_loss + focal_loss
 
loss_function = CombinedLoss(device)
print("✅ Loss function: Dice + Focal with 20x tumor weight")
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
 
# Start with LOWER learning rate
optimizer = AdamW(
    model.parameters(), 
    lr=1e-4,  # ⭐ Start lower (not 1e-3!)
    weight_decay=1e-5
)
 
scheduler = CosineAnnealingLR(optimizer, T_max=60)
print("✅ Optimizer: AdamW with lr=1e-4")
def train_epoch(model, loader, optimizer, loss_function, device):
    model.train()
    epoch_loss = 0
    tumor_seen = 0  # Track how many batches have tumor
    
    for batch_data in tqdm(loader, desc="Training"):
        images = batch_data["image"].to(device)
        labels = batch_data["label"].to(device)
        
        # Check if tumor present
        has_tumor = (labels == 1).any().item()
        if has_tumor:
            tumor_seen += 1
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_function(outputs, labels)
        
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        epoch_loss += loss.item()
    
    avg_loss = epoch_loss / len(loader)
    tumor_pct = (tumor_seen / len(loader)) * 100
    
    print(f"  Batches with tumor: {tumor_seen}/{len(loader)} ({tumor_pct:.1f}%)")
    
    return avg_loss
 
 
def val_epoch(model, loader, loss_function, dice_metric, device):
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        for batch_data in tqdm(loader, desc="Validation"):
            images = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)
            
            outputs = model(images)
            loss = loss_function(outputs, labels)
            epoch_loss += loss.item()
            
            # Dice
            outputs_argmax = torch.argmax(outputs, dim=1, keepdim=True)
            dice_metric(y_pred=outputs_argmax, y=labels)
    
    avg_loss = epoch_loss / len(loader)
    dice_score = dice_metric.aggregate().item()
    dice_metric.reset()
    
    return avg_loss, dice_score
MODEL_DIR = "/kaggle/working/models"
os.makedirs(MODEL_DIR, exist_ok=True)
print("="*70)
print("🔍 VERIFYING LABELS AND SHAPES")
print("="*70)
 
# Test train loader
print("\n📦 TRAIN LOADER:")
try:
    for i, batch in enumerate(train_loader):
        if i >= 2:
            break
        
        images = batch["image"]
        labels = batch["label"]
        
        print(f"\nBatch {i+1}:")
        print(f"  Image shape: {images.shape}")
        print(f"  Label shape: {labels.shape}")
        print(f"  Image dtype: {images.dtype}")
        print(f"  Label dtype: {labels.dtype}")
        
        unique_vals = torch.unique(labels)
        print(f"  Unique labels: {unique_vals.tolist()}")
        
        if labels.max() >= 2:
            print(f"  ❌ ERROR! Label value {labels.max().item()} >= 2")
        else:
            print(f"  ✅ Labels OK (only 0 and 1)")
        
        tumor_pct = (labels == 1).sum().item() / labels.numel() * 100
        print(f"  Tumor: {tumor_pct:.2f}%")
    
    print("\n✅ Train loader working!")
    
except Exception as e:
    print(f"\n❌ Train loader error: {e}")
    print("\n💡 If still getting size errors, use the ALTERNATIVE transforms with 64x64x64")
 
# Test val loader
print("\n📦 VAL LOADER:")
try:
    for i, batch in enumerate(val_loader):
        if i >= 2:
            break
        
        images = batch["image"]
        labels = batch["label"]
        
        print(f"\nBatch {i+1}:")
        print(f"  Image shape: {images.shape}")
        print(f"  Label shape: {labels.shape}")
        print(f"  Unique labels: {torch.unique(labels).tolist()}")
        
        if labels.max() >= 2:
            print(f"  ❌ ERROR!")
        else:
            print(f"  ✅ Labels OK")
    
    print("\n✅ Val loader working!")
    
except Exception as e:
    print(f"\n❌ Val loader error: {e}")
 
print("\n" + "="*70)
print("✅ VERIFICATION COMPLETE")
print("="*70)
print("="*70)
print("🚀 STARTING CORRECTED TRAINING")
print("="*70)
 
dice_metric = DiceMetric(include_background=False, reduction="mean")
best_metric = 0
history = {'train_loss': [], 'val_loss': [], 'val_dice': []}
NUM_EPOCHS = 40
 
for epoch in range(NUM_EPOCHS):
    print(f"\n{'='*70}")
    print(f"EPOCH {epoch+1}/{NUM_EPOCHS} | LR = {optimizer.param_groups[0]['lr']:.2e}")
    print(f"{'='*70}")
    
    # Train
    train_loss = train_epoch(model, train_loader, optimizer, loss_function, device)
    
    # Validate
    val_loss, val_dice = val_epoch(model, val_loader, loss_function, dice_metric, device)
    
    # Update scheduler
    scheduler.step()
    
    # Save history
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['val_dice'].append(val_dice)
    
    # Print results
    print(f"\n📊 Results:")
    print(f"  Train Loss: {train_loss:.4f}")
    print(f"  Val Loss:   {val_loss:.4f}")
    print(f"  Val Dice:   {val_dice:.4f}")
    
    # Save best model (with disk space check)
    if val_dice > best_metric:
        best_metric = val_dice
        
        # Check space before saving
        if check_disk_space() > 1.0:  # At least 1 GB free
            save_path = os.path.join(SAVE_DIR, "best_model.pth")
            
            # Delete old checkpoint if exists
            if os.path.exists(save_path):
                os.remove(save_path)
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'dice': best_metric,
            }, save_path)
            
            print(f"  ✅ New best model saved! Dice: {best_metric:.4f}")
        else:
            print(f"  ⚠️  Not enough disk space to save model!")
    
    # Early stopping
    if val_dice > 0.70:
        print(f"\n🎉 Excellent performance! Dice > 0.70")
        break
    
    # Stop if loss exploding
    if train_loss > 10.0 or val_loss > 10.0:
        print(f"\n⚠️ Loss exploding! Stopping training.")
        break
 
print(f"\n{'='*70}")
print(f"✅ TRAINING COMPLETE!")
print(f"{'='*70}")
print(f"Best Dice Score: {best_metric:.4f}")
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
plt.show()
