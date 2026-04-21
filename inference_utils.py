import json
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

# ==============================================================================
# Architecture Definitions
# ==============================================================================

class DoubleConv(torch.nn.Module):
    """
    Helper class copied from the reference notebook.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.step = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, out_channels, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(out_channels, out_channels, 3, padding=1),
            torch.nn.ReLU(),
        )

    def forward(self, x):
        return self.step(x)

class UNet(torch.nn.Module):
    """
    U-Net architecture copied from the reference notebook.
    """
    def __init__(self):
        super().__init__()
        self.layer1 = DoubleConv(1, 64)
        self.layer2 = DoubleConv(64, 128)
        self.layer3 = DoubleConv(128, 256)
        self.layer4 = DoubleConv(256, 512)
        self.layer5 = DoubleConv(512 + 256, 256)
        self.layer6 = DoubleConv(256 + 128, 128)
        self.layer7 = DoubleConv(128 + 64, 64)
        self.layer8 = torch.nn.Conv2d(64, 1, 1)
        self.maxpool = torch.nn.MaxPool2d(2)
        
    def forward(self, x):
        x1 = self.layer1(x)
        x1m = self.maxpool(x1)
        x2 = self.layer2(x1m)
        x2m = self.maxpool(x2)
        x3 = self.layer3(x2m)
        x3m = self.maxpool(x3)
        x4 = self.layer4(x3m)
        x5 = torch.nn.Upsample(scale_factor=2, mode="bilinear")(x4)
        x5 = torch.cat([x5, x3], dim=1)
        x5 = self.layer5(x5)
        x6 = torch.nn.Upsample(scale_factor=2, mode="bilinear")(x5)
        x6 = torch.cat([x6, x2], dim=1)
        x6 = self.layer6(x6)
        x7 = torch.nn.Upsample(scale_factor=2, mode="bilinear")(x6)
        x7 = torch.cat([x7, x1], dim=1)
        x7 = self.layer7(x7)
        return self.layer8(x7)

class TumorSegmentation(torch.nn.Module):
    """
    Lightweight inference wrapper.
    """
    def __init__(self):
        super().__init__()
        self.model = UNet()
    def forward(self, data):
        data = data.float()
        return self.model(data)

# ==============================================================================
# Model Loader and Inference logic 
# ==============================================================================

def load_trained_model(model_path: Path, device: torch.device) -> torch.nn.Module:
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
        
    checkpoint = torch.load(model_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    
    model = TumorSegmentation()
    model.model.load_state_dict(state_dict)
    
    model.to(device)
    model.eval()
    return model

def predict_mask(model: torch.nn.Module, image_tensor: torch.Tensor, device, threshold: float = 0.5):
    with torch.no_grad():
        logits = model(image_tensor.to(device))
        probs = torch.sigmoid(logits)
        pred_mask = (probs > threshold).float()
    return probs.cpu(), pred_mask.cpu()


def load_external_manifest(manifest_path: Path):
    if not manifest_path.exists():
        return {}
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {}


def preprocess_image(image_path: Path, expected_size=(256, 256), manifest_dict=None):
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("L")
    image_uint8 = np.array(image).astype(np.float32)

    if image_uint8.shape != expected_size:
        image_uint8 = cv2.resize(image_uint8, expected_size, interpolation=cv2.INTER_LINEAR)

    manifest_key = image_path.name
    if manifest_dict and manifest_key in manifest_dict:
        meta = manifest_dict[manifest_key]
        original_min = float(meta["original_min"])
        original_max = float(meta["original_max"])
        slice_array = (image_uint8 / 255.0) * (original_max - original_min) + original_min
    else:
        slice_array = image_uint8 / 255.0

    tensor = torch.from_numpy(slice_array.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return slice_array.astype(np.float32), tensor


# ==============================================================================
# Tumor Severity Analyzer
# ==============================================================================

class TumorSeverityAnalyzer:
    """Complete tumor severity analysis system"""

    def __init__(self, voxel_spacing=(1.0, 1.0, 1.0)):
        self.voxel_spacing = voxel_spacing
        self.voxel_volume_mm3 = np.prod(voxel_spacing)

    def extract_features(self, tumor_mask, ct_image):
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
            
            # Safe padding for 2D inputs
            spacing = self.voxel_spacing[:len(min_coords)]
            bbox_size = (max_coords - min_coords + 1) * spacing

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
            features['centroid_x'] = float(centroid[0]) if len(centroid) > 0 else 0.0
            features['centroid_y'] = float(centroid[1]) if len(centroid) > 1 else 0.0
            features['centroid_z'] = float(centroid[2]) if len(centroid) > 2 else 0.0

            tumor_intensities = ct_image[tumor_mask > 0]
            features['mean_intensity'] = float(tumor_intensities.mean())
            features['std_intensity'] = float(tumor_intensities.std())
            features['median_intensity'] = float(np.median(tumor_intensities))

            labeled, num_components = ndimage.label(tumor_mask)
            features['num_components'] = int(num_components)

        return features

    def calculate_severity(self, features):
        score = 0.0
        max_diameter = features.get('max_diameter_mm', 0)
        if max_diameter < 10: size_score = 5
        elif max_diameter < 20: size_score = 15
        elif max_diameter < 30: size_score = 25
        elif max_diameter < 50: size_score = 32
        elif max_diameter < 70: size_score = 38
        else: size_score = 40
        score += size_score

        compactness = features.get('compactness', 0)
        irregularity = min(compactness / 100, 1.0)
        score += irregularity * 20

        centroid_z = features.get('centroid_z', 0)
        score += 15 * (1 - abs(centroid_z - 128) / 128)

        num_components = features.get('num_components', 1)
        if num_components > 3: score += 15
        elif num_components > 1: score += 10
        else: score += 5

        std_intensity = features.get('std_intensity', 0)
        if std_intensity > 100: score += 10
        elif std_intensity > 50: score += 7
        else: score += 3

        return min(score, 100.0)

    def get_stage(self, severity_pct, max_diameter_mm):
        if max_diameter_mm < 10: t_stage = "T1a"
        elif max_diameter_mm < 20: t_stage = "T1b"
        elif max_diameter_mm < 30: t_stage = "T1c"
        elif max_diameter_mm < 40: t_stage = "T2a"
        elif max_diameter_mm < 50: t_stage = "T2b"
        elif max_diameter_mm < 70: t_stage = "T3"
        else: t_stage = "T4"

        if severity_pct < 25: return t_stage, "Stage I (Early)", "Low Risk", "green"
        elif severity_pct < 45: return t_stage, "Stage II (Localized)", "Moderate Risk", "yellow"
        elif severity_pct < 65: return t_stage, "Stage III (Advanced)", "High Risk", "orange"
        else: return t_stage, "Stage IV (Severe)", "Critical Risk", "red"

    def analyze(self, predicted_mask, ct_image):
        features = self.extract_features(predicted_mask, ct_image)
        severity_pct = self.calculate_severity(features)
        max_diameter = features.get('max_diameter_mm', 0)
        t_stage, clinical_stage, risk_level, color = self.get_stage(severity_pct, max_diameter)

        return {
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
            'follow_up_months': 12 if severity_pct < 25 else (6 if severity_pct < 45 else 3)
        }

# ==============================================================================
# Drug Recommendation System
# ==============================================================================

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
                if not (min_sev <= severity_pct <= max_sev): continue

                if 'stage' in drug_info:
                    stage_match = any(item in stage for item in drug_info['stage'])
                    if not stage_match: continue

                if 'biomarker' in drug_info:
                    required_biomarker = drug_info['biomarker']
                    patient_biomarkers = patient_factors.get('biomarkers', {})
                    if required_biomarker not in str(patient_biomarkers): continue

                if 'cell_type' in drug_info:
                    if patient_factors.get('cell_type') != drug_info['cell_type']: continue

                base_score = drug_info['efficacy']

                age = patient_factors.get('age', 65)
                if age > 75: base_score *= 0.9

                performance = patient_factors.get('performance_status', 1)
                if performance >= 3: base_score *= 0.7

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

def create_treatment_protocol(recommendations, severity_report):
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
        })
    elif severity_pct >= 45:
        protocol['treatment_plan'].append({
            'line': 'First-line',
            'approach': 'Chemotherapy with concurrent radiation',
            'drugs': [rec['drug_name'] for rec in recommendations[:2]],
            'duration': '6-8 weeks',
        })
    else:
        protocol['treatment_plan'].append({
            'line': 'Adjuvant',
            'approach': 'Surgery followed by chemotherapy',
            'drugs': [rec['drug_name'] for rec in recommendations[:1]],
            'duration': '4 cycles post-surgery',
        })

    return protocol
