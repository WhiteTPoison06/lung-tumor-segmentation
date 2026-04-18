# Code Citations

## License: Apache-2.0
https://github.com/Project-MONAI/tutorials/blob/134195ea8c50ea4cc0511668ab96f5a23229d234/model_zoo/transfer_learning_with_bundle/evaluate.py

```
<!-- filepath: e:\aryan\segresnet.ipynb -->
<VSCode.Cell id="#VSC-27550b14" language="python">
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, CropForegroundd,
    RandCropByPosNegLabeld, RandRotate90d, RandFlipd,
    RandScaleIntensityd, RandShiftIntensityd, EnsureTyped,
    Lambdad, SpatialPadd, RandGaussianNoised, RandAdjustContrastd,
    RandAffined
)

SPATIAL_SIZE = (128, 128, 128)
SPACING = (1.5, 1.5, 1.5)

train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400
```


## License: Apache-2.0
https://github.com/Project-MONAI/tutorials/blob/134195ea8c50ea4cc0511668ab96f5a23229d234/model_zoo/transfer_learning_with_bundle/evaluate.py

```
<!-- filepath: e:\aryan\segresnet.ipynb -->
<VSCode.Cell id="#VSC-27550b14" language="python">
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, CropForegroundd,
    RandCropByPosNegLabeld, RandRotate90d, RandFlipd,
    RandScaleIntensityd, RandShiftIntensityd, EnsureTyped,
    Lambdad, SpatialPadd, RandGaussianNoised, RandAdjustContrastd,
    RandAffined
)

SPATIAL_SIZE = (128, 128, 128)
SPACING = (1.5, 1.5, 1.5)

train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400
```


## License: Apache-2.0
https://github.com/Project-MONAI/tutorials/blob/134195ea8c50ea4cc0511668ab96f5a23229d234/model_zoo/transfer_learning_with_bundle/evaluate.py

```
<!-- filepath: e:\aryan\segresnet.ipynb -->
<VSCode.Cell id="#VSC-27550b14" language="python">
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, CropForegroundd,
    RandCropByPosNegLabeld, RandRotate90d, RandFlipd,
    RandScaleIntensityd, RandShiftIntensityd, EnsureTyped,
    Lambdad, SpatialPadd, RandGaussianNoised, RandAdjustContrastd,
    RandAffined
)

SPATIAL_SIZE = (128, 128, 128)
SPACING = (1.5, 1.5, 1.5)

train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400
```


## License: Apache-2.0
https://github.com/Project-MONAI/tutorials/blob/134195ea8c50ea4cc0511668ab96f5a23229d234/automl/DiNTS/search_dints.py

```
<!-- filepath: e:\aryan\segresnet.ipynb -->
<VSCode.Cell id="#VSC-27550b14" language="python">
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, CropForegroundd,
    RandCropByPosNegLabeld, RandRotate90d, RandFlipd,
    RandScaleIntensityd, RandShiftIntensityd, EnsureTyped,
    Lambdad, SpatialPadd, RandGaussianNoised, RandAdjustContrastd,
    RandAffined
)

SPATIAL_SIZE = (128, 128, 128)
SPACING = (1.5, 1.5, 1.5)

train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),

    Lambdad(keys=["label"], func=lambda x: (x > 0).astype(np.int64)),

    CropForegroundd(keys=["image", "label"], source_key="image"),
    SpatialPadd(keys=["image", "label"], spatial_size=SPATIAL_SIZE, mode="constant"),

    # 95% tumor sampling (same as segresnet1.ipynb: pos=19, neg=1)
    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=SPATIAL_SIZE,
        pos=19,
        neg=1,
        num_samples=2,
        allow_smaller=True
    ),

    RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(0, 2)),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),

    RandAffined(
        keys=["image", "label"],
        prob=0.3,
        rotate_range=(0.1, 0.1, 0.1),
        scale_range=(0.1, 0.1, 0.1),
        mode=("bilinear", "nearest"),
    ),

    RandScaleIntensityd(keys=["image"], factors=0.2, prob=0.5),
    RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
    RandAdjustContrastd(keys=["image"], gamma=(0.8, 1.2), prob=0.3),
    RandGaussianNoised(keys=["image"], prob=0.2, std=0.05),

    EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.long)),
])

val_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),
```


## License: Apache-2.0
https://github.com/Project-MONAI/tutorials/blob/134195ea8c50ea4cc0511668ab96f5a23229d234/performance_profiling/radiology/train_fast_nvtx.py

```
<!-- filepath: e:\aryan\segresnet.ipynb -->
<VSCode.Cell id="#VSC-27550b14" language="python">
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, CropForegroundd,
    RandCropByPosNegLabeld, RandRotate90d, RandFlipd,
    RandScaleIntensityd, RandShiftIntensityd, EnsureTyped,
    Lambdad, SpatialPadd, RandGaussianNoised, RandAdjustContrastd,
    RandAffined
)

SPATIAL_SIZE = (128, 128, 128)
SPACING = (1.5, 1.5, 1.5)

train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),

    Lambdad(keys=["label"], func=lambda x: (x > 0).astype(np.int64)),

    CropForegroundd(keys=["image", "label"], source_key="image"),
    SpatialPadd(keys=["image", "label"], spatial_size=SPATIAL_SIZE, mode="constant"),

    # 95% tumor sampling (same as segresnet1.ipynb: pos=19, neg=1)
    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=SPATIAL_SIZE,
        pos=19,
        neg=1,
        num_samples=2,
        allow_smaller=True
    ),

    RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(0, 2)),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),

    RandAffined(
        keys=["image", "label"],
        prob=0.3,
        rotate_range=(0.1, 0.1, 0.1),
        scale_range=(0.1, 0.1, 0.1),
        mode=("bilinear", "nearest"),
    ),

    RandScaleIntensityd(keys=["image"], factors=0.2, prob=0.5),
    RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
    RandAdjustContrastd(keys=["image"], gamma=(0.8, 1.2), prob=0.3),
    RandGaussianNoised(keys=["image"], prob=0.2, std=0.05),

    EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.long)),
])

val_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),
```


## License: Apache-2.0
https://github.com/Project-MONAI/tutorials/blob/134195ea8c50ea4cc0511668ab96f5a23229d234/model_zoo/transfer_learning_with_bundle/evaluate.py

```
<!-- filepath: e:\aryan\segresnet.ipynb -->
<VSCode.Cell id="#VSC-27550b14" language="python">
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, CropForegroundd,
    RandCropByPosNegLabeld, RandRotate90d, RandFlipd,
    RandScaleIntensityd, RandShiftIntensityd, EnsureTyped,
    Lambdad, SpatialPadd, RandGaussianNoised, RandAdjustContrastd,
    RandAffined
)

SPATIAL_SIZE = (128, 128, 128)
SPACING = (1.5, 1.5, 1.5)

train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),

    Lambdad(keys=["label"], func=lambda x: (x > 0).astype(np.int64)),

    CropForegroundd(keys=["image", "label"], source_key="image"),
    SpatialPadd(keys=["image", "label"], spatial_size=SPATIAL_SIZE, mode="constant"),

    # 95% tumor sampling (same as segresnet1.ipynb: pos=19, neg=1)
    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=SPATIAL_SIZE,
        pos=19,
        neg=1,
        num_samples=2,
        allow_smaller=True
    ),

    RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(0, 2)),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),

    RandAffined(
        keys=["image", "label"],
        prob=0.3,
        rotate_range=(0.1, 0.1, 0.1),
        scale_range=(0.1, 0.1, 0.1),
        mode=("bilinear", "nearest"),
    ),

    RandScaleIntensityd(keys=["image"], factors=0.2, prob=0.5),
    RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
    RandAdjustContrastd(keys=["image"], gamma=(0.8, 1.2), prob=0.3),
    RandGaussianNoised(keys=["image"], prob=0.2, std=0.05),

    EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.long)),
])

val_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),
```


## License: Apache-2.0
https://github.com/Project-MONAI/tutorials/blob/134195ea8c50ea4cc0511668ab96f5a23229d234/automl/DiNTS/search_dints.py

```
<!-- filepath: e:\aryan\segresnet.ipynb -->
<VSCode.Cell id="#VSC-27550b14" language="python">
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, CropForegroundd,
    RandCropByPosNegLabeld, RandRotate90d, RandFlipd,
    RandScaleIntensityd, RandShiftIntensityd, EnsureTyped,
    Lambdad, SpatialPadd, RandGaussianNoised, RandAdjustContrastd,
    RandAffined
)

SPATIAL_SIZE = (128, 128, 128)
SPACING = (1.5, 1.5, 1.5)

train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),

    Lambdad(keys=["label"], func=lambda x: (x > 0).astype(np.int64)),

    CropForegroundd(keys=["image", "label"], source_key="image"),
    SpatialPadd(keys=["image", "label"], spatial_size=SPATIAL_SIZE, mode="constant"),

    # 95% tumor sampling (same as segresnet1.ipynb: pos=19, neg=1)
    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=SPATIAL_SIZE,
        pos=19,
        neg=1,
        num_samples=2,
        allow_smaller=True
    ),

    RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(0, 2)),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),

    RandAffined(
        keys=["image", "label"],
        prob=0.3,
        rotate_range=(0.1, 0.1, 0.1),
        scale_range=(0.1, 0.1, 0.1),
        mode=("bilinear", "nearest"),
    ),

    RandScaleIntensityd(keys=["image"], factors=0.2, prob=0.5),
    RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
    RandAdjustContrastd(keys=["image"], gamma=(0.8, 1.2), prob=0.3),
    RandGaussianNoised(keys=["image"], prob=0.2, std=0.05),

    EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.long)),
])

val_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),
```


## License: Apache-2.0
https://github.com/Project-MONAI/tutorials/blob/134195ea8c50ea4cc0511668ab96f5a23229d234/performance_profiling/radiology/train_fast_nvtx.py

```
<!-- filepath: e:\aryan\segresnet.ipynb -->
<VSCode.Cell id="#VSC-27550b14" language="python">
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, CropForegroundd,
    RandCropByPosNegLabeld, RandRotate90d, RandFlipd,
    RandScaleIntensityd, RandShiftIntensityd, EnsureTyped,
    Lambdad, SpatialPadd, RandGaussianNoised, RandAdjustContrastd,
    RandAffined
)

SPATIAL_SIZE = (128, 128, 128)
SPACING = (1.5, 1.5, 1.5)

train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),

    Lambdad(keys=["label"], func=lambda x: (x > 0).astype(np.int64)),

    CropForegroundd(keys=["image", "label"], source_key="image"),
    SpatialPadd(keys=["image", "label"], spatial_size=SPATIAL_SIZE, mode="constant"),

    # 95% tumor sampling (same as segresnet1.ipynb: pos=19, neg=1)
    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=SPATIAL_SIZE,
        pos=19,
        neg=1,
        num_samples=2,
        allow_smaller=True
    ),

    RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(0, 2)),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),

    RandAffined(
        keys=["image", "label"],
        prob=0.3,
        rotate_range=(0.1, 0.1, 0.1),
        scale_range=(0.1, 0.1, 0.1),
        mode=("bilinear", "nearest"),
    ),

    RandScaleIntensityd(keys=["image"], factors=0.2, prob=0.5),
    RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
    RandAdjustContrastd(keys=["image"], gamma=(0.8, 1.2), prob=0.3),
    RandGaussianNoised(keys=["image"], prob=0.2, std=0.05),

    EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.long)),
])

val_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),
```


## License: Apache-2.0
https://github.com/Project-MONAI/tutorials/blob/134195ea8c50ea4cc0511668ab96f5a23229d234/model_zoo/transfer_learning_with_bundle/evaluate.py

```
<!-- filepath: e:\aryan\segresnet.ipynb -->
<VSCode.Cell id="#VSC-27550b14" language="python">
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, CropForegroundd,
    RandCropByPosNegLabeld, RandRotate90d, RandFlipd,
    RandScaleIntensityd, RandShiftIntensityd, EnsureTyped,
    Lambdad, SpatialPadd, RandGaussianNoised, RandAdjustContrastd,
    RandAffined
)

SPATIAL_SIZE = (128, 128, 128)
SPACING = (1.5, 1.5, 1.5)

train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),

    Lambdad(keys=["label"], func=lambda x: (x > 0).astype(np.int64)),

    CropForegroundd(keys=["image", "label"], source_key="image"),
    SpatialPadd(keys=["image", "label"], spatial_size=SPATIAL_SIZE, mode="constant"),

    # 95% tumor sampling (same as segresnet1.ipynb: pos=19, neg=1)
    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=SPATIAL_SIZE,
        pos=19,
        neg=1,
        num_samples=2,
        allow_smaller=True
    ),

    RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(0, 2)),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),

    RandAffined(
        keys=["image", "label"],
        prob=0.3,
        rotate_range=(0.1, 0.1, 0.1),
        scale_range=(0.1, 0.1, 0.1),
        mode=("bilinear", "nearest"),
    ),

    RandScaleIntensityd(keys=["image"], factors=0.2, prob=0.5),
    RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
    RandAdjustContrastd(keys=["image"], gamma=(0.8, 1.2), prob=0.3),
    RandGaussianNoised(keys=["image"], prob=0.2, std=0.05),

    EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.long)),
])

val_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),
```

