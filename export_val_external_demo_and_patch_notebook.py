import json
from pathlib import Path


NOTEBOOK = Path("inference.ipynb")


CELL_2 = r"""import os
import json
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm

plt.rcParams["figure.figsize"] = (15, 5)
plt.rcParams["axes.titlesize"] = 12

BASE_DIR = Path(r"E:\aryan")
PREPROCESSED_ROOT = BASE_DIR / "Aryan" / "working" / "Preprocessed1"
MODEL_PATH = BASE_DIR / "best_model.pth"
OUTPUT_ROOT = BASE_DIR / "output"
MASKS_DIR = OUTPUT_ROOT / "masks"
OVERLAYS_DIR = OUTPUT_ROOT / "overlays"
COMPARISONS_DIR = OUTPUT_ROOT / "comparisons"
LOGS_DIR = OUTPUT_ROOT / "logs"
EXTERNAL_CT_DEMO_DIR = BASE_DIR / "external_ct_demo"
EXTERNAL_CT_MANIFEST_PATH = EXTERNAL_CT_DEMO_DIR / "manifest.json"

for directory in [OUTPUT_ROOT, MASKS_DIR, OVERLAYS_DIR, COMPARISONS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.5
EXPECTED_IMAGE_SIZE = (256, 256)  # Taken from the reference notebook inference flow
NORMALIZATION_MODE = "none"  # Reference notebook uses already preprocessed slices
APPLY_OPTIONAL_MINMAX = False  # Turn on only if your checkpoint expects extra normalization

RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

print(f"Base directory: {BASE_DIR}")
print(f"Input directory: {PREPROCESSED_ROOT}")
print(f"Model path: {MODEL_PATH}")
print(f"Output directory: {OUTPUT_ROOT}")
print(f"Device selected: {DEVICE}")
print(f"External demo image directory: {EXTERNAL_CT_DEMO_DIR}")
"""


CELL_8 = """
def collect_slice_files(root: Path):
    if not root.exists():
        print(f"[Error] Input directory does not exist: {root}")
        return []

    slice_files = sorted(root.glob("*/*/reconstructed_data/*.npy"))
    print(f"Discovered {len(slice_files)} slice files under: {root}")
    return slice_files


def get_mask_path_from_slice(slice_path: Path):
    try:
        parts = list(slice_path.parts)
        parts[parts.index("reconstructed_data")] = "masks"
        mask_path = Path(*parts)
        return mask_path if mask_path.exists() else None
    except ValueError:
        return None


def safe_load_npy(file_path: Path):
    try:
        array = np.load(file_path)
        return array, None
    except Exception as exc:
        return None, f"Could not load {file_path.name}: {exc}"


def has_tumor_in_ground_truth(slice_path: Path):
    mask_path = get_mask_path_from_slice(slice_path)
    if mask_path is None:
        return None

    mask_array, load_error = safe_load_npy(mask_path)
    if load_error:
        return None

    return bool(mask_array.sum() > 0)


def get_ground_truth_sum(slice_path: Path):
    mask_path = get_mask_path_from_slice(slice_path)
    if mask_path is None:
        return None
    mask_array, load_error = safe_load_npy(mask_path)
    if load_error:
        return None
    return float(mask_array.sum())


def find_representative_demo_slice(slice_files):
    for slice_path in slice_files:
        tumor_present = has_tumor_in_ground_truth(slice_path)
        if tumor_present is True:
            return slice_path

    return slice_files[0] if slice_files else None


def find_top_tumor_demo_slices(slice_files, top_k=3):
    scored = []
    for slice_path in slice_files:
        gt_sum = get_ground_truth_sum(slice_path)
        if gt_sum is not None and gt_sum > 0:
            scored.append((gt_sum, slice_path))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [path for _, path in scored[:top_k]]


def load_external_manifest(manifest_path: Path):
    if not manifest_path.exists():
        return {}
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[Warning] Could not read external manifest: {exc}")
        return {}


EXTERNAL_CT_MANIFEST = load_external_manifest(EXTERNAL_CT_MANIFEST_PATH)


def preprocess_slice(slice_array: np.ndarray):
    steps = []

    if not isinstance(slice_array, np.ndarray):
        raise ValueError("Input is not a numpy array.")

    if slice_array.ndim != 2:
        raise ValueError(f"Expected a 2D slice, but received shape {slice_array.shape}.")

    slice_array = slice_array.astype(np.float32)
    steps.append("Cast to float32")

    if slice_array.shape != EXPECTED_IMAGE_SIZE:
        slice_array = cv2.resize(slice_array, EXPECTED_IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
        steps.append(f"Resized to {EXPECTED_IMAGE_SIZE}")
    else:
        steps.append(f"Kept original size {slice_array.shape}")

    if APPLY_OPTIONAL_MINMAX:
        arr_min, arr_max = float(slice_array.min()), float(slice_array.max())
        if arr_max > arr_min:
            slice_array = (slice_array - arr_min) / (arr_max - arr_min)
            steps.append("Applied optional min-max normalization")
        else:
            steps.append("Skipped min-max normalization because the image is constant")
    else:
        steps.append("No extra normalization applied because slices are already preprocessed")

    tensor = torch.from_numpy(slice_array).unsqueeze(0).unsqueeze(0)
    steps.append("Added batch and channel dimensions -> [1, 1, H, W]")

    return slice_array, tensor, steps


def preprocess_external_image(image_path: Path):
    if not image_path.exists():
        raise FileNotFoundError(f"External image file not found: {image_path}")

    image = Image.open(image_path).convert("L")
    image_uint8 = np.array(image).astype(np.float32)
    steps = ["Loaded external image as grayscale"]

    if image_uint8.shape != EXPECTED_IMAGE_SIZE:
        image_uint8 = cv2.resize(image_uint8, EXPECTED_IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
        steps.append(f"Resized to {EXPECTED_IMAGE_SIZE}")
    else:
        steps.append(f"Kept original size {image_uint8.shape}")

    manifest_key = image_path.name
    if manifest_key in EXTERNAL_CT_MANIFEST:
        meta = EXTERNAL_CT_MANIFEST[manifest_key]
        original_min = float(meta["original_min"])
        original_max = float(meta["original_max"])
        slice_array = (image_uint8 / 255.0) * (original_max - original_min) + original_min
        steps.append("Restored original intensity range using external manifest")
    else:
        slice_array = image_uint8 / 255.0
        steps.append("Manifest entry not found; used fallback 0-255 to 0-1 scaling")

    tensor = torch.from_numpy(slice_array.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    steps.append("Added batch and channel dimensions -> [1, 1, H, W]")
    steps.append("Best results are expected for images exported from the same preprocessing pipeline")

    return slice_array.astype(np.float32), tensor, steps


ALL_SLICE_FILES = collect_slice_files(PREPROCESSED_ROOT)
"""


EXTERNAL_MD = """## External CT Image Demo

You can test external `.jpg`, `.jpeg`, or `.png` CT-like images here.

Important:

- this only makes sense for CT-like medical images that resemble the training data
- it will not be reliable for ordinary photos, screenshots, or non-CT images
- because there is no ground-truth mask for external images, this section is for qualitative demo only
- converted example external CT images are stored in `E:\\aryan\\external_ct_demo`
- the notebook now restores original intensity ranges for exported demo images using `manifest.json`
"""


def patch_notebook() -> None:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    nb["cells"][2]["source"] = [line + "\n" for line in CELL_2.strip("\n").splitlines()]
    nb["cells"][8]["source"] = [line + "\n" for line in CELL_8.strip("\n").splitlines()]

    for cell in nb["cells"]:
        if cell.get("cell_type") == "markdown" and "## External CT Image Demo" in "".join(cell.get("source", [])):
            cell["source"] = [line + "\n" for line in EXTERNAL_MD.strip("\n").splitlines()]

    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")


def export_val_images() -> None:
    import numpy as np
    from PIL import Image

    base = Path(r"E:\aryan\Aryan\working\Preprocessed1\val")
    out_dir = Path(r"E:\aryan\external_ct_demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {}
    readme_lines = [
        "External CT demo images generated from tumor-containing validation .npy slices.",
        "Use these files with the external-image demo section of inference.ipynb.",
        "The manifest stores original intensity ranges so the notebook can restore model-friendly values.",
        "",
    ]

    exported_count = 0
    for subject_dir in sorted([p for p in base.iterdir() if p.is_dir()], key=lambda p: int(p.name)):
        recon_dir = subject_dir / "reconstructed_data"
        mask_dir = subject_dir / "masks"
        if not recon_dir.exists() or not mask_dir.exists():
            continue

        for mask_path in sorted(mask_dir.glob("*.npy"), key=lambda p: int(p.stem)):
            mask = np.load(mask_path)
            if float(mask.sum()) <= 0:
                continue

            slice_path = recon_dir / mask_path.name
            if not slice_path.exists():
                continue

            arr = np.load(slice_path).astype(np.float32)
            arr_min = float(arr.min())
            arr_max = float(arr.max())
            if arr_max > arr_min:
                arr_norm = (arr - arr_min) / (arr_max - arr_min)
            else:
                arr_norm = np.zeros_like(arr, dtype=np.float32)

            img_uint8 = (arr_norm * 255.0).clip(0, 255).astype(np.uint8)
            image = Image.fromarray(img_uint8, mode="L")

            stem = f"val_subject_{subject_dir.name}_slice_{mask_path.stem}"
            png_path = out_dir / f"{stem}.png"
            jpg_path = out_dir / f"{stem}.jpg"

            image.save(png_path)
            image.save(jpg_path, quality=95)

            manifest[png_path.name] = {
                "source_npy": str(slice_path),
                "source_mask": str(mask_path),
                "original_min": arr_min,
                "original_max": arr_max,
                "ground_truth_positive_pixels": float(mask.sum()),
            }
            manifest[jpg_path.name] = manifest[png_path.name]
            exported_count += 2

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    readme_lines.append(f"Total exported files: {exported_count}")
    readme_lines.append(f"Unique source slices: {exported_count // 2}")
    readme_lines.append("Recommended format for demo: PNG")
    (out_dir / "README.txt").write_text("\n".join(readme_lines), encoding="utf-8")


if __name__ == "__main__":
    patch_notebook()
    export_val_images()
