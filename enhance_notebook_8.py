import json
import os
import re

notebook_path = r'E:\aryan\major (8).ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# --- 1. Metric: Hausdorff Distance 95% ---
hausdorff_code = """
from monai.metrics import HausdorfDistanceMetric
hausdorff_metric = HausdorfDistanceMetric(include_background=False, percentile=95, reduction="mean")
"""

# Find the cell where metrics are initialized to inject Hausdorff
for cell in nb['cells']:
    if cell['cell_type'] == 'code' and 'dice_metric =' in str(cell['source']):
        if 'hausdorff_metric' not in str(cell['source']):
            if isinstance(cell['source'], list):
                cell['source'].append(hausdorff_code)
            else:
                cell['source'] += hausdorff_code

# Find validation loop to collect Hausdorff
val_loop_update = """
            # Hausdorff
            hausdorff_metric(y_pred=outputs_argmax, y=labels)
"""
val_aggregate_code = """
    hausdorff_score = hausdorff_metric.aggregate().item()
    hausdorff_metric.reset()
    return avg_loss, dice_score, hausdorff_score
"""

for cell in nb['cells']:
    if cell['cell_type'] == 'code' and 'def val_epoch' in str(cell['source']):
        source = str(cell['source'])
        if 'hausdorff_metric' not in source:
            source = source.replace('dice_metric(y_pred=outputs_argmax, y=labels)', 'dice_metric(y_pred=outputs_argmax, y=labels)\n            hausdorff_metric(y_pred=outputs_argmax, y=labels)')
            source = source.replace('return avg_loss, dice_score', 'hausdorff_score = hausdorff_metric.aggregate().item()\n    hausdorff_metric.reset()\n    return avg_loss, dice_score, hausdorff_score')
            cell['source'] = source

# --- 2. Visualization Suite ---
viz_module_cell = {
    "cell_type": "code",
    "id": "viz_module_2026",
    "metadata": {"trusted": True},
    "source": [
        "# ============================================================================\n",
        "# 🎨 INFERENCE & OVERLAY VISUALIZATION SUITE\n",
        "# ============================================================================\n",
        "import torch\n",
        "from monai.inferers import sliding_window_inference\n",
        "\n",
        "def run_inference_and_plot(model_path, data_dicts, device, num_samples=3):\n",
        "    model.load_state_dict(torch.load(model_path, map_location=device))\n",
        "    model.eval()\n",
        "    \n",
        "    with torch.no_grad():\n",
        "        for i in range(min(num_samples, len(data_dicts))):\n",
        "            sample = val_ds[i]\n",
        "            image = sample['image'].unsqueeze(0).to(device)\n",
        "            label = sample['label'].unsqueeze(0).to(device)\n",
        "            \n",
        "            # Sliding window inference for high resolution\n",
        "            output = sliding_window_inference(image, (96, 96, 96), 4, model)\n",
        "            output = torch.argmax(output, dim=1, keepdim=True)\n",
        "            \n",
        "            # Select middle slice\n",
        "            slice_idx = image.shape[4] // 2\n",
        "            img_slice = image[0, 0, :, :, slice_idx].cpu().numpy()\n",
        "            gt_slice = label[0, 0, :, :, slice_idx].cpu().numpy()\n",
        "            pred_slice = output[0, 0, :, :, slice_idx].cpu().numpy()\n",
        "\n",
        "            plt.figure(figsize=(15, 5))\n",
        "            plt.subplot(1, 3, 1)\n",
        "            plt.imshow(img_slice, cmap='gray')\n",
        "            plt.title('Original CT')\n",
        "            plt.axis('off')\n",
        "            \n",
        "            plt.subplot(1, 3, 2)\n",
        "            plt.imshow(img_slice, cmap='gray')\n",
        "            plt.imshow(gt_slice, cmap='hot', alpha=0.5)\n",
        "            plt.title('Ground Truth')\n",
        "            plt.axis('off')\n",
        "\n",
        "            plt.subplot(1, 3, 3)\n",
        "            plt.imshow(img_slice, cmap='gray')\n",
        "            plt.imshow(pred_slice, cmap='jet', alpha=0.5)\n",
        "            plt.title('Model Prediction')\n",
        "            plt.axis('off')\n",
        "            \n",
        "            plt.tight_layout()\n",
        "            plt.show()\n",
        "\n",
        "print('✅ Visualization suite loaded.')\n"
    ]
}

# --- 3. Treatment Recommendations ---
treatment_logic_cell = {
    "cell_type": "code",
    "id": "treatment_logic_2026",
    "metadata": {"trusted": True},
    "source": [
        "# ============================================================================\n",
        "# 🏥 CLINICAL TREATMENT RECOMMENDATION ENGINE\n",
        "# ============================================================================\n",
        "\n",
        "class ClinicalDecisionSupport:\n",
        "    def __init__(self):\n",
        "        self.stages = {\n",
        "            'Stage I': 'Localized tumor. Recommendation: Stereotactic Body Radiation Therapy (SBRT) or Surgery.',\n",
        "            'Stage II': 'Local spread. Recommendation: Surgery followed by adjuvant chemotherapy.',\n",
        "            'Stage III': 'Regional spread. Recommendation: Combined Chemoradiotherapy.',\n",
        "            'Stage IV': 'Metastatic. Recommendation: Targeted therapy or Immunotherapy based on biomarkers.'\n",
        "        }\n",
        "\n",
        "    def analyze(self, volume_mm3):\n",
        "        if volume_mm3 < 3000:\n",
        "            stage = 'Stage I'\n",
        "        elif volume_mm3 < 10000:\n",
        "            stage = 'Stage II'\n",
        "        elif volume_mm3 < 30000:\n",
        "            stage = 'Stage III'\n",
        "        else:\n",
        "            stage = 'Stage IV'\n",
        "        \n",
        "        return stage, self.stages[stage]\n",
        "\n",
        "cds = ClinicalDecisionSupport()\n",
        "print('✅ Clinical support engine initialized.')\n"
    ]
}

# --- 4. Final Cleanup: Commenting all !pip installs ---
def cleanup_shell_commands(source):
    lines = source.split('\n')
    new_lines = []
    for line in lines:
        if line.strip().startswith('!pip') or line.strip().startswith('!mkdir'):
            new_lines.append('# ' + line)
        else:
            new_lines.append(line)
    return '\n'.join(new_lines)

for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = str(cell['source'])
        if '!' in source:
            cell['source'] = cleanup_shell_commands(source)

# Append new modules
nb['cells'].append({"cell_type": "markdown", "id": "header_cds", "source": ["## Clinical Decision Support & Qualitative Evaluation\n"]})
nb['cells'].append(treatment_logic_cell)
nb['cells'].append(viz_module_cell)

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Successfully enhanced major (8).ipynb")
