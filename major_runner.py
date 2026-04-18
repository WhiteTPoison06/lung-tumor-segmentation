import os
import json
import math
import re
import time
import warnings
import ctypes
import sys
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from monai.data import DataLoader as MonaiDataLoader
from monai.data import CacheDataset, Dataset, pad_list_data_collate
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import UNet
from monai.transforms import (
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapLabelValued,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd,
    ScaleIntensityRanged,
    SpatialPadd,
    Spacingd,
)

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "nifti_data"
IMAGES_DIR = DATA_ROOT / "images"
LABELS_DIR = DATA_ROOT / "labels"
BEST_MODEL_PATH = DATA_ROOT / "best_model.pth"
TRAINING_HISTORY_PATH = DATA_ROOT / "training_history.json"
TRAINING_PROGRESS_PATH = DATA_ROOT / "training_progress.json"
TRAINING_CHECKPOINT_PATH = DATA_ROOT / "training_checkpoint.pth"
TRAINING_STATUS_PATH = DATA_ROOT / "training_status.json"
TRAINING_ETA_PATH = DATA_ROOT / "training_eta.txt"
STATUS_LOG_PATH = PROJECT_ROOT / "train.log"
ERROR_LOG_PATH = PROJECT_ROOT / "train.err"

ROI_SIZE = (96, 96, 96)
DEFAULT_TOTAL_EPOCHS = 10
DEFAULT_SPACING = (1.5, 1.5, 1.5)
TRAIN_BATCH_SIZE = 8
VAL_BATCH_SIZE = 3
VAL_SW_BATCH_SIZE = 6
VAL_SPLIT = 0.2
SEED = 42
VRAM_USAGE_RATIO = 0.72
VRAM_CAP_GB = 30.0
CPU_THREAD_CAP = 28
TRAIN_WORKER_CAP = 4
VAL_WORKER_CAP = 2
TARGET_RAM_USAGE_FRACTION = 0.90
CACHE_ESTIMATE_SAMPLES = 12
CACHE_SAFETY_MULTIPLIER = 1.35
MAX_TRAIN_CACHE_CASES = 128


def dataloader_worker_init(_worker_id):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(1)


def case_id_from_filename(filename):
    if filename.endswith(".nii.gz"):
        return filename[:-7]
    if filename.endswith(".nii"):
        return filename[:-4]
    return None


def get_spacing():
    raw_spacing = os.environ.get("VOXEL_SPACING", "")
    if not raw_spacing.strip():
        return DEFAULT_SPACING

    parts = [part.strip() for part in raw_spacing.split(",") if part.strip()]
    if len(parts) != 3:
        raise ValueError("VOXEL_SPACING must have exactly three comma-separated numbers, e.g. 1.5,1.5,1.5")
    return tuple(float(part) for part in parts)


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_memory_snapshot():
    if os.name == "nt":
        memory_status = MEMORYSTATUSEX()
        memory_status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory_status))
        return memory_status.ullTotalPhys, memory_status.ullAvailPhys
    return 0, 0


def estimate_case_cache_size_bytes(data_files, deterministic_transform, sample_count):
    if not data_files:
        return 0

    sample_sizes = []
    sampled_files = data_files[: min(sample_count, len(data_files))]
    for sample in sampled_files:
        item = deterministic_transform(sample)
        bytes_used = 0
        for key in ("image", "label"):
            tensor = item[key]
            bytes_used += tensor.element_size() * tensor.numel()
        sample_sizes.append(bytes_used)

    if not sample_sizes:
        return 0
    return int(sum(sample_sizes) / len(sample_sizes))


def compute_cache_num(train_files, deterministic_transform):
    total_ram_bytes, available_ram_bytes = get_memory_snapshot()
    if not total_ram_bytes:
        return 0, 0

    current_used_bytes = total_ram_bytes - available_ram_bytes
    target_used_bytes = int(total_ram_bytes * TARGET_RAM_USAGE_FRACTION)
    additional_budget_bytes = max(0, target_used_bytes - current_used_bytes)
    estimated_case_bytes = estimate_case_cache_size_bytes(
        train_files,
        deterministic_transform,
        CACHE_ESTIMATE_SAMPLES,
    )

    estimated_case_bytes = int(estimated_case_bytes * CACHE_SAFETY_MULTIPLIER)

    if estimated_case_bytes <= 0 or additional_budget_bytes <= 0:
        return 0, estimated_case_bytes

    cache_num = max(1, min(len(train_files), additional_budget_bytes // estimated_case_bytes, MAX_TRAIN_CACHE_CASES))
    return int(cache_num), int(estimated_case_bytes)


def log_message(message):
    if sys.stdout is not None:
        print(message, flush=True)
    with STATUS_LOG_PATH.open("a", encoding="utf-8") as log_file:
        log_file.write(message + "\n")


def log_error(message):
    with ERROR_LOG_PATH.open("a", encoding="utf-8") as error_file:
        error_file.write(message + "\n")


def save_json(path, payload):
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)


def load_progress():
    if not TRAINING_PROGRESS_PATH.exists():
        return []
    with TRAINING_PROGRESS_PATH.open("r", encoding="utf-8") as progress_file:
        return json.load(progress_file)


def humanize_phase(phase):
    phase_labels = {
        "startup": "Starting up",
        "caching": "Preparing RAM cache",
        "train": "Training",
        "validate": "Validating",
        "epoch_complete": "Epoch complete",
        "complete": "Training complete",
    }
    return phase_labels.get(phase, str(phase).replace("_", " ").title())


def parse_epoch_value(epoch_value, epoch_total=None):
    epoch_current = None
    parsed_total = epoch_total

    if isinstance(epoch_value, int):
        epoch_current = epoch_value
    elif isinstance(epoch_value, str):
        match = re.match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", epoch_value)
        if match:
            epoch_current = int(match.group(1))
            parsed_total = int(match.group(2))
        else:
            digits = re.findall(r"\d+", epoch_value)
            if digits:
                epoch_current = int(digits[0])

    if isinstance(parsed_total, str) and parsed_total.isdigit():
        parsed_total = int(parsed_total)

    return epoch_current, parsed_total


def format_status_payload(payload):
    phase = payload.get("phase", "unknown")
    phase_human = humanize_phase(phase)
    epoch_current, epoch_total = parse_epoch_value(payload.get("epoch"), payload.get("epoch_total"))
    batch_current = int(payload.get("batch") or 0)
    total_batches = int(payload.get("total_batches") or 0)
    progress_percent = round(float(payload.get("progress_percent", 0.0)), 2)
    overall_progress_percent = round(float(payload.get("overall_progress_percent", 0.0)), 2)
    eta_human = payload.get("eta_human")

    if epoch_current is not None and epoch_total:
        epoch_human = f"Epoch {epoch_current}/{epoch_total}"
    elif epoch_current is not None:
        epoch_human = f"Epoch {epoch_current}"
    elif epoch_total:
        epoch_human = f"Epoch 0/{epoch_total}"
    else:
        epoch_human = None

    batch_human = None
    if total_batches > 0:
        if phase == "caching":
            batch_human = f"RAM cache target {batch_current}/{total_batches} cases"
        else:
            batch_human = f"Batch {batch_current}/{total_batches}"

    status_parts = [part for part in (phase_human, epoch_human, batch_human) if part]
    status_human = " | ".join(status_parts)

    formatted_payload = {
        "status_human": status_human,
        "phase": phase,
        "phase_human": phase_human,
        "epoch_human": epoch_human,
        "batch_human": batch_human,
        "progress_human": f"{progress_percent:.2f}% current phase",
        "overall_progress_human": f"{overall_progress_percent:.2f}% overall",
        "eta_human": eta_human,
        "epoch": payload.get("epoch"),
        "epoch_total": epoch_total,
        "batch": batch_current,
        "total_batches": total_batches,
        "progress_percent": progress_percent,
        "overall_progress_percent": overall_progress_percent,
    }

    for key in ("loss", "train_loss", "val_dice", "best_dice"):
        if key in payload:
            formatted_payload[key] = payload[key]

    return formatted_payload


def write_status(payload):
    formatted_payload = format_status_payload(payload)
    save_json(TRAINING_STATUS_PATH, formatted_payload)
    eta_text = formatted_payload.get("eta_human") or "calculating..."
    TRAINING_ETA_PATH.write_text(str(eta_text), encoding="utf-8")


def build_eta_fields(run_start_time, overall_progress_fraction):
    now = time.time()
    elapsed_seconds = max(0.0, now - run_start_time)
    progress_fraction = max(0.0, min(1.0, overall_progress_fraction))

    eta_human = None

    if progress_fraction > 0.0:
        total_estimated_seconds = elapsed_seconds / progress_fraction
        remaining_seconds = max(0.0, total_estimated_seconds - elapsed_seconds)
        total_minutes = int(math.ceil(remaining_seconds / 60.0))
        hours = total_minutes // 60
        minutes = total_minutes % 60
        eta_human = f"{hours}h {minutes}m"

    return {
        "eta_human": eta_human,
    }


def build_case_pairs(images_dir, labels_dir):
    image_map = {}
    label_map = {}

    for path in sorted(images_dir.iterdir()):
        if path.is_file():
            case_id = case_id_from_filename(path.name)
            if case_id:
                image_map[case_id] = path

    for path in sorted(labels_dir.iterdir()):
        if path.is_file():
            case_id = case_id_from_filename(path.name)
            if case_id:
                label_map[case_id] = path

    common_case_ids = sorted(image_map.keys() & label_map.keys())
    missing_labels = sorted(image_map.keys() - label_map.keys())
    orphan_labels = sorted(label_map.keys() - image_map.keys())

    data_dicts = [
        {"image": str(image_map[case_id]), "label": str(label_map[case_id])}
        for case_id in common_case_ids
    ]
    return data_dicts, missing_labels, orphan_labels


def compute_runtime_profile():
    logical_cores = os.cpu_count() or 8
    torch_threads = min(CPU_THREAD_CAP, max(4, logical_cores - max(4, logical_cores // 4)))
    train_workers = min(TRAIN_WORKER_CAP, max(2, logical_cores // 8))
    val_workers = min(VAL_WORKER_CAP, max(1, train_workers // 2))

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        gpu_props = torch.cuda.get_device_properties(0)
        total_vram_gb = gpu_props.total_memory / (1024 ** 3)
        vram_limit_gb = min(VRAM_CAP_GB, total_vram_gb * VRAM_USAGE_RATIO)
        torch.cuda.set_per_process_memory_fraction(vram_limit_gb / total_vram_gb, 0)
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        train_batch_size = TRAIN_BATCH_SIZE
        val_batch_size = VAL_BATCH_SIZE
        pin_memory = True
        amp_enabled = True
        gpu_name = gpu_props.name
    else:
        device = torch.device("cpu")
        total_vram_gb = 0.0
        vram_limit_gb = 0.0
        train_workers = 0
        val_workers = 0
        train_batch_size = 1
        val_batch_size = 1
        pin_memory = False
        amp_enabled = False
        gpu_name = "CPU fallback"

    torch.set_num_threads(torch_threads)
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(min(4, max(1, torch_threads // 4)))

    if os.name == "nt":
        train_workers = min(4, train_workers)
        val_workers = min(2, val_workers)

    return {
        "device": device,
        "gpu_name": gpu_name,
        "logical_cores": logical_cores,
        "torch_threads": torch_threads,
        "train_workers": train_workers,
        "val_workers": val_workers,
        "train_batch_size": train_batch_size,
        "val_batch_size": val_batch_size,
        "pin_memory": pin_memory,
        "amp_enabled": amp_enabled,
        "total_vram_gb": total_vram_gb,
        "vram_limit_gb": vram_limit_gb,
    }


def build_loader(dataset, batch_size, num_workers, pin_memory, shuffle, collate_fn=None):
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if collate_fn is not None:
        loader_kwargs["collate_fn"] = collate_fn
    if num_workers > 0:
        loader_kwargs["worker_init_fn"] = dataloader_worker_init
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    return MonaiDataLoader(**loader_kwargs)


class TrainingMonitor:
    def __init__(self, total_epochs, runtime_profile):
        self.best_dice_val = 0.0
        self.enabled = True

        if os.environ.get("DISABLE_TRAINING_GUI", "").strip().lower() in {"1", "true", "yes"}:
            self.enabled = False
            self.root = None
            return

        hardware_text = (
            f"Device: {runtime_profile['gpu_name']} | "
            f"VRAM limit: {runtime_profile['vram_limit_gb']:.1f} GB | "
            f"CPU threads: {runtime_profile['torch_threads']} | "
            f"Workers: {runtime_profile['train_workers']}/{runtime_profile['val_workers']}"
        )

        try:
            self.root = tk.Tk()
            self.root.title("RTX 5090 Pipeline Monitor")
            self.root.geometry("560x360")
            self.root.configure(bg="#1e1e1e")

            style = ttk.Style()
            style.theme_use("clam")
            style.configure(
                "Horizontal.TProgressbar",
                foreground="#00ff00",
                background="#00ff00",
            )

            self.title_label = tk.Label(
                self.root,
                text="Deep Learning Training Monitor",
                font=("Arial", 16, "bold"),
                fg="white",
                bg="#1e1e1e",
            )
            self.title_label.pack(pady=15)

            self.epoch_label = tk.Label(
                self.root,
                text=f"Epoch: 0 / {total_epochs}",
                font=("Arial", 12),
                fg="#00ff00",
                bg="#1e1e1e",
            )
            self.epoch_label.pack(pady=5)

            self.loss_label = tk.Label(
                self.root,
                text="Current Loss: N/A",
                font=("Arial", 11),
                fg="#cccccc",
                bg="#1e1e1e",
            )
            self.loss_label.pack(pady=5)

            self.dice_label = tk.Label(
                self.root,
                text="Best Dice Score: 0.0000",
                font=("Arial", 11),
                fg="#cccccc",
                bg="#1e1e1e",
            )
            self.dice_label.pack(pady=5)

            self.progress = ttk.Progressbar(
                self.root,
                length=440,
                mode="determinate",
                style="Horizontal.TProgressbar",
            )
            self.progress.pack(pady=20)

            self.status_label = tk.Label(
                self.root,
                text="Status: Preparing runtime profile...",
                font=("Arial", 10, "italic"),
                fg="#888888",
                bg="#1e1e1e",
            )
            self.status_label.pack(pady=10)

            self.hardware_label = tk.Label(
                self.root,
                text=hardware_text,
                font=("Arial", 9),
                fg="#ff8080",
                bg="#1e1e1e",
                wraplength=520,
                justify="center",
            )
            self.hardware_label.pack(side="bottom", pady=10)
        except tk.TclError:
            self.enabled = False
            self.root = None

    def update_ui(self, epoch, loss, best_dice, progress_val, status):
        if not self.enabled:
            return

        self.epoch_label.config(text=f"Epoch: {epoch}")
        if loss is not None:
            self.loss_label.config(text=f"Current Loss: {loss:.4f}")
        self.dice_label.config(text=f"Best Dice Score: {best_dice:.4f}")
        self.status_label.config(text=f"Status: {status}")
        self.progress["value"] = progress_val
        self.root.update()

    def close(self):
        if self.enabled and self.root is not None:
            self.root.update_idletasks()
            self.root.destroy()


def train_epoch(
    model,
    loader,
    optimizer,
    loss_function,
    device,
    monitor,
    epoch_idx,
    scaler,
    amp_enabled,
    run_start_time,
    epoch_number,
    total_epochs,
):
    model.train()
    epoch_loss = 0.0
    total_batches = len(loader)
    if total_batches == 0:
        raise RuntimeError("Training loader is empty. Check dataset preparation.")

    for batch_index, batch_data in enumerate(loader, start=1):
        images = batch_data["image"].to(device, non_blocking=True)
        labels = torch.clamp(batch_data["label"], min=0, max=1).long().to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            outputs = model(images)
            loss = loss_function(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        epoch_loss += loss.item()
        overall_progress_fraction = ((epoch_number - 1) + (batch_index / total_batches) * 0.8) / total_epochs
        write_status(
            {
                "phase": "train",
                "epoch": epoch_idx,
                "epoch_total": total_epochs,
                "batch": batch_index,
                "total_batches": total_batches,
                "loss": float(loss.item()),
                "best_dice": float(monitor.best_dice_val),
                "progress_percent": round((batch_index / total_batches) * 100.0, 2),
                "overall_progress_percent": round(overall_progress_fraction * 100.0, 2),
                **build_eta_fields(run_start_time, overall_progress_fraction),
            }
        )

        monitor.update_ui(
            epoch_idx,
            loss.item(),
            monitor.best_dice_val,
            (batch_index / total_batches) * 100.0,
            "Training...",
        )

    return epoch_loss / total_batches


def val_epoch(
    model,
    loader,
    loss_function,
    dice_metric,
    device,
    monitor,
    epoch_idx,
    amp_enabled,
    run_start_time,
    epoch_number,
    total_epochs,
):
    model.eval()
    epoch_loss = 0.0
    total_batches = len(loader)
    if total_batches == 0:
        raise RuntimeError("Validation loader is empty. Check dataset preparation.")

    with torch.no_grad():
        for batch_index, batch_data in enumerate(loader, start=1):
            images = batch_data["image"].to(device, non_blocking=True)
            labels = torch.clamp(batch_data["label"], min=0, max=1).long().to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=amp_enabled):
                outputs = sliding_window_inference(
                    inputs=images,
                    roi_size=ROI_SIZE,
                    sw_batch_size=VAL_SW_BATCH_SIZE,
                    predictor=model,
                )
                loss = loss_function(outputs, labels)

            epoch_loss += loss.item()
            predictions = torch.argmax(outputs, dim=1, keepdim=True)
            dice_metric(y_pred=predictions, y=labels)
            overall_progress_fraction = ((epoch_number - 1) + 0.8 + (batch_index / total_batches) * 0.2) / total_epochs
            write_status(
                {
                    "phase": "validate",
                    "epoch": epoch_idx,
                    "epoch_total": total_epochs,
                    "batch": batch_index,
                    "total_batches": total_batches,
                    "loss": float(loss.item()),
                    "best_dice": float(monitor.best_dice_val),
                    "progress_percent": round((batch_index / total_batches) * 100.0, 2),
                    "overall_progress_percent": round(overall_progress_fraction * 100.0, 2),
                    **build_eta_fields(run_start_time, overall_progress_fraction),
                }
            )

            monitor.update_ui(
                epoch_idx,
                None,
                monitor.best_dice_val,
                (batch_index / total_batches) * 100.0,
                "Validating...",
            )

    dice_score = dice_metric.aggregate().item()
    dice_metric.reset()
    return epoch_loss / total_batches, dice_score


def run_training():
    total_epochs = int(os.environ.get("TRAIN_EPOCHS", str(DEFAULT_TOTAL_EPOCHS)))
    spacing = get_spacing()
    resume_training = os.environ.get("RESUME_TRAINING", "1").strip().lower() not in {"0", "false", "no"}
    run_start_time = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    if not IMAGES_DIR.exists() or not LABELS_DIR.exists():
        raise FileNotFoundError("Expected nifti_data/images and nifti_data/labels to exist.")

    runtime_profile = compute_runtime_profile()
    monitor = TrainingMonitor(total_epochs, runtime_profile)
    STATUS_LOG_PATH.write_text("", encoding="utf-8")
    ERROR_LOG_PATH.write_text("", encoding="utf-8")
    write_status(
        {
            "phase": "startup",
            "epoch": 0,
            "epoch_total": total_epochs,
            "batch": 0,
            "total_batches": 0,
            "loss": None,
            "best_dice": 0.0,
            "progress_percent": 0.0,
            "overall_progress_percent": 0.0,
            **build_eta_fields(run_start_time, 0.0),
        }
    )

    data_dicts, missing_labels, orphan_labels = build_case_pairs(IMAGES_DIR, LABELS_DIR)
    if not data_dicts:
        raise RuntimeError("No paired NIfTI image/label files were found.")

    log_message(f"Paired training cases: {len(data_dicts)}")
    if missing_labels:
        log_message(f"Skipped {len(missing_labels)} images without labels: {missing_labels[:10]}")
    if orphan_labels:
        log_message(f"Skipped {len(orphan_labels)} labels without images: {orphan_labels[:10]}")

    if len(data_dicts) < 5:
        raise RuntimeError("Not enough paired cases for a stable train/validation split.")

    log_message(
        f"Using {runtime_profile['gpu_name']} with batch size "
        f"{runtime_profile['train_batch_size']} / {runtime_profile['val_batch_size']}, "
        f"torch threads {runtime_profile['torch_threads']}, "
        f"workers {runtime_profile['train_workers']}/{runtime_profile['val_workers']}."
    )
    log_message(f"Training epochs: {total_epochs}")
    log_message(f"Voxel spacing: {spacing}")
    log_message(f"GUI enabled: {monitor.enabled}")
    log_message(f"Resume enabled: {resume_training}")

    train_files, val_files = train_test_split(
        data_dicts,
        test_size=VAL_SPLIT,
        random_state=SEED,
        shuffle=True,
    )

    train_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(
                keys=["image", "label"],
                pixdim=spacing,
                mode=("bilinear", "nearest"),
            ),
            ScaleIntensityRanged(
                keys=["image"],
                a_min=-1000,
                a_max=400,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ),
            MapLabelValued(keys=["label"], orig_labels=[0, 255], target_labels=[0, 1]),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=ROI_SIZE,
                pos=3,
                neg=1,
                num_samples=1,
                allow_smaller=True,
            ),
            SpatialPadd(keys=["image", "label"], spatial_size=ROI_SIZE),
            RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(0, 2)),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.5),
            RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            EnsureTyped(keys=["image", "label"]),
        ]
    )

    val_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(
                keys=["image", "label"],
                pixdim=spacing,
                mode=("bilinear", "nearest"),
            ),
            ScaleIntensityRanged(
                keys=["image"],
                a_min=-1000,
                a_max=400,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ),
            MapLabelValued(keys=["label"], orig_labels=[0, 255], target_labels=[0, 1]),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            EnsureTyped(keys=["image", "label"]),
        ]
    )

    deterministic_train_transform = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(
                keys=["image", "label"],
                pixdim=spacing,
                mode=("bilinear", "nearest"),
            ),
            ScaleIntensityRanged(
                keys=["image"],
                a_min=-1000,
                a_max=400,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ),
            MapLabelValued(keys=["label"], orig_labels=[0, 255], target_labels=[0, 1]),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            EnsureTyped(keys=["image", "label"]),
        ]
    )

    train_cache_num, estimated_case_bytes = compute_cache_num(train_files, deterministic_train_transform)
    estimated_case_mb = estimated_case_bytes / (1024 ** 2) if estimated_case_bytes else 0.0
    log_message(
        f"Train cache target: {train_cache_num} cases in RAM "
        f"(estimated {estimated_case_mb:.1f} MB per case, target RAM {TARGET_RAM_USAGE_FRACTION * 100:.0f}%)"
    )
    write_status(
        {
            "phase": "caching",
            "epoch": 0,
            "epoch_total": total_epochs,
            "batch": train_cache_num,
            "total_batches": len(train_files),
            "loss": None,
            "best_dice": 0.0,
            "progress_percent": round((train_cache_num / max(1, len(train_files))) * 100.0, 2),
            "overall_progress_percent": 0.0,
            **build_eta_fields(run_start_time, 0.0),
        }
    )

    train_dataset = CacheDataset(
        data=train_files,
        transform=train_transforms,
        cache_num=train_cache_num,
        num_workers=min(8, max(2, runtime_profile["logical_cores"] // 4)),
        copy_cache=False,
        progress=False,
    )
    val_dataset = Dataset(data=val_files, transform=val_transforms)

    train_loader = build_loader(
        dataset=train_dataset,
        batch_size=runtime_profile["train_batch_size"],
        num_workers=runtime_profile["train_workers"],
        pin_memory=runtime_profile["pin_memory"],
        shuffle=True,
        collate_fn=pad_list_data_collate,
    )
    val_loader = build_loader(
        dataset=val_dataset,
        batch_size=runtime_profile["val_batch_size"],
        num_workers=runtime_profile["val_workers"],
        pin_memory=runtime_profile["pin_memory"],
        shuffle=False,
        collate_fn=pad_list_data_collate,
    )

    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(runtime_profile["device"])
    loss_function = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_epochs)
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    scaler = torch.cuda.amp.GradScaler(enabled=runtime_profile["amp_enabled"])
    history = []
    start_epoch = 0

    if resume_training and TRAINING_CHECKPOINT_PATH.exists():
        checkpoint = torch.load(TRAINING_CHECKPOINT_PATH, map_location=runtime_profile["device"])
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        monitor.best_dice_val = float(checkpoint.get("best_dice_val", 0.0))
        history = checkpoint.get("history", [])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        log_message(f"Resuming from checkpoint at epoch {start_epoch} with best dice {monitor.best_dice_val:.4f}")
    elif resume_training and BEST_MODEL_PATH.exists():
        model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=runtime_profile["device"]))
        if TRAINING_PROGRESS_PATH.exists():
            history = load_progress()
            start_epoch = len(history)
        monitor.best_dice_val = max((entry.get("best_val_dice", 0.0) for entry in history), default=0.0)
        if start_epoch > 0:
            log_message(f"Warm-starting from best_model.pth at logical epoch {start_epoch}")

    for epoch in range(start_epoch, total_epochs):
        epoch_label = f"{epoch + 1} / {total_epochs}"
        train_loss = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_function=loss_function,
            device=runtime_profile["device"],
            monitor=monitor,
            epoch_idx=epoch_label,
            scaler=scaler,
            amp_enabled=runtime_profile["amp_enabled"],
            run_start_time=run_start_time,
            epoch_number=epoch + 1,
            total_epochs=total_epochs,
        )
        val_loss, val_dice = val_epoch(
            model=model,
            loader=val_loader,
            loss_function=loss_function,
            dice_metric=dice_metric,
            device=runtime_profile["device"],
            monitor=monitor,
            epoch_idx=epoch_label,
            amp_enabled=runtime_profile["amp_enabled"],
            run_start_time=run_start_time,
            epoch_number=epoch + 1,
            total_epochs=total_epochs,
        )
        scheduler.step()

        if val_dice > monitor.best_dice_val:
            monitor.best_dice_val = val_dice
            torch.save(model.state_dict(), BEST_MODEL_PATH)

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_dice": float(val_dice),
                "best_val_dice": float(monitor.best_dice_val),
            }
        )
        save_json(TRAINING_PROGRESS_PATH, history)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_dice_val": monitor.best_dice_val,
                "history": history,
                "spacing": spacing,
                "total_epochs": total_epochs,
            },
            TRAINING_CHECKPOINT_PATH,
        )

        log_message(
            f"Epoch {epoch + 1:02d}/{total_epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_dice={val_dice:.4f}"
        )
        write_status(
            {
                "phase": "epoch_complete",
                "epoch": epoch + 1,
                "epoch_total": total_epochs,
                "batch": 0,
                "total_batches": 0,
                "loss": float(val_loss),
                "train_loss": float(train_loss),
                "val_dice": float(val_dice),
                "best_dice": float(monitor.best_dice_val),
                "progress_percent": round(((epoch + 1) / total_epochs) * 100.0, 2),
                "overall_progress_percent": round(((epoch + 1) / total_epochs) * 100.0, 2),
                **build_eta_fields(run_start_time, (epoch + 1) / total_epochs),
            }
        )
        monitor.update_ui(epoch_label, train_loss, monitor.best_dice_val, 100, "Epoch complete")

    save_json(TRAINING_HISTORY_PATH, history)
    write_status(
        {
            "phase": "complete",
            "epoch": total_epochs,
            "epoch_total": total_epochs,
            "batch": 0,
            "total_batches": 0,
            "loss": None,
            "best_dice": float(monitor.best_dice_val),
            "progress_percent": 100.0,
            "overall_progress_percent": 100.0,
            **build_eta_fields(run_start_time, 1.0),
        }
    )
    log_message("Training complete")

    monitor.update_ui("FINISH", 0.0, monitor.best_dice_val, 100, "Training complete")
    if monitor.enabled:
        monitor.close()


if __name__ == "__main__":
    try:
        run_training()
    except Exception as exc:
        log_error(f"{type(exc).__name__}: {exc}")
        raise
