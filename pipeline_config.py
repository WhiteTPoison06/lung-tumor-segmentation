import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import monai
import torch


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "nifti_data"


@dataclass
class ResourceConfig:
    vram_usage_ratio: float
    vram_cap_gb: float
    cpu_thread_cap: int
    train_worker_cap: int
    val_worker_cap: int
    target_ram_usage_fraction: float
    cache_estimate_samples: int
    cache_safety_multiplier: float
    max_train_cache_cases: int
    pin_memory: bool = True
    prefetch_factor: int = 2


@dataclass
class SamplingConfig:
    roi_size: tuple[int, int, int]
    positive_ratio: float
    num_samples: int
    image_threshold: float = 0.0
    allow_smaller: bool = True


@dataclass
class SchedulerConfig:
    warmup_epochs: int
    min_lr: float


@dataclass
class CheckpointConfig:
    save_every_epochs: int
    early_stopping_patience: int
    monitor_ema_alpha: float


@dataclass
class PostProcessConfig:
    keep_largest_component: bool
    min_component_voxels: int
    fill_holes: bool
    binary_closing_iterations: int


@dataclass
class EvaluationConfig:
    val_split: float
    test_split: float
    export_prediction_cases: int
    save_all_val_predictions: bool
    compute_hausdorff: bool


@dataclass
class ExperimentConfig:
    experiment_name: str
    profile_name: str
    description: str
    model_name: str
    loss_name: str
    spacing: tuple[float, float, float]
    total_epochs: int
    train_batch_size: int
    val_batch_size: int
    val_sw_batch_size: int
    learning_rate: float
    weight_decay: float
    gradient_accumulation_steps: int
    random_seed: int
    resource: ResourceConfig
    sampling: SamplingConfig
    scheduler: SchedulerConfig
    checkpoint: CheckpointConfig
    postprocess: PostProcessConfig
    evaluation: EvaluationConfig
    channels: tuple[int, ...] = (16, 32, 64, 128, 256)
    strides: tuple[int, ...] = (2, 2, 2, 2)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["project_root"] = str(PROJECT_ROOT)
        payload["data_root"] = str(DATA_ROOT)
        return payload


def _profile_from_name(profile_name: str) -> ExperimentConfig:
    baseline = ExperimentConfig(
        experiment_name="baseline_smoke",
        profile_name="baseline",
        description="Stable baseline for reproducibility and quick smoke runs.",
        model_name="unet",
        loss_name="dicece",
        spacing=(1.5, 1.5, 1.5),
        total_epochs=20,
        train_batch_size=4,
        val_batch_size=2,
        val_sw_batch_size=4,
        learning_rate=1e-4,
        weight_decay=1e-5,
        gradient_accumulation_steps=1,
        random_seed=42,
        resource=ResourceConfig(
            vram_usage_ratio=0.72,
            vram_cap_gb=24.0,
            cpu_thread_cap=24,
            train_worker_cap=2,
            val_worker_cap=1,
            target_ram_usage_fraction=0.70,
            cache_estimate_samples=8,
            cache_safety_multiplier=1.20,
            max_train_cache_cases=48,
        ),
        sampling=SamplingConfig(
            roi_size=(96, 96, 96),
            positive_ratio=0.75,
            num_samples=2,
        ),
        scheduler=SchedulerConfig(
            warmup_epochs=2,
            min_lr=1e-6,
        ),
        checkpoint=CheckpointConfig(
            save_every_epochs=2,
            early_stopping_patience=8,
            monitor_ema_alpha=0.4,
        ),
        postprocess=PostProcessConfig(
            keep_largest_component=True,
            min_component_voxels=128,
            fill_holes=False,
            binary_closing_iterations=0,
        ),
        evaluation=EvaluationConfig(
            val_split=0.16,
            test_split=0.12,
            export_prediction_cases=6,
            save_all_val_predictions=False,
            compute_hausdorff=True,
        ),
    )

    enterprise = ExperimentConfig(
        experiment_name="enterprise_accuracy",
        profile_name="enterprise",
        description="High-trust segmentation profile with stronger evaluation and richer artifacts.",
        model_name="segresnet",
        loss_name="tverskyce",
        spacing=(1.25, 1.25, 1.5),
        total_epochs=80,
        train_batch_size=4,
        val_batch_size=2,
        val_sw_batch_size=6,
        learning_rate=2e-4,
        weight_decay=5e-6,
        gradient_accumulation_steps=2,
        random_seed=42,
        resource=ResourceConfig(
            vram_usage_ratio=0.82,
            vram_cap_gb=28.0,
            cpu_thread_cap=28,
            train_worker_cap=4,
            val_worker_cap=2,
            target_ram_usage_fraction=0.82,
            cache_estimate_samples=12,
            cache_safety_multiplier=1.25,
            max_train_cache_cases=96,
        ),
        sampling=SamplingConfig(
            roi_size=(128, 128, 96),
            positive_ratio=0.875,
            num_samples=4,
        ),
        scheduler=SchedulerConfig(
            warmup_epochs=5,
            min_lr=5e-7,
        ),
        checkpoint=CheckpointConfig(
            save_every_epochs=5,
            early_stopping_patience=14,
            monitor_ema_alpha=0.35,
        ),
        postprocess=PostProcessConfig(
            keep_largest_component=True,
            min_component_voxels=256,
            fill_holes=True,
            binary_closing_iterations=1,
        ),
        evaluation=EvaluationConfig(
            val_split=0.16,
            test_split=0.12,
            export_prediction_cases=12,
            save_all_val_predictions=True,
            compute_hausdorff=True,
        ),
        metadata={
            "target": "accuracy_first",
            "notes": "Enterprise profile favors quality and reproducibility over raw speed.",
        },
    )

    profiles = {
        "baseline": baseline,
        "enterprise": enterprise,
    }
    return profiles.get(profile_name.lower(), enterprise)


def load_experiment_config() -> ExperimentConfig:
    profile_name = os.environ.get("EXPERIMENT_PROFILE", "enterprise").strip().lower() or "enterprise"
    config = _profile_from_name(profile_name)

    if os.environ.get("TRAIN_EPOCHS"):
        config.total_epochs = int(os.environ["TRAIN_EPOCHS"])
    if os.environ.get("VOXEL_SPACING"):
        values = tuple(float(part.strip()) for part in os.environ["VOXEL_SPACING"].split(",") if part.strip())
        if len(values) == 3:
            config.spacing = values  # type: ignore[assignment]

    return config


def build_runtime_metadata(config: ExperimentConfig) -> dict[str, Any]:
    payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "monai_version": monai.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU fallback",
        "config": config.to_dict(),
    }
    serialized = json.dumps(payload["config"], sort_keys=True)
    payload["config_fingerprint"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:12]
    return payload
