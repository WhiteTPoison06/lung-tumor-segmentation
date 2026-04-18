import json
import os
import re

notebook_path = r'E:\aryan\major (8).ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

def exhaustive_patch(source):
    # 1. Broad Kaggle cleanup
    # Replace the specific dataset root
    source = source.replace('/kaggle/input/datasets/pruthz/vsdbsdr', r'E:\aryan_v2\preprocessed\lung1')
    source = source.replace('/kaggle/input/datasets/pruthz/vsdbsdr/', r'E:\aryan_v2\preprocessed\lung1/')
    
    # Replace other kaggle dirs
    source = source.replace('/kaggle/working', './v8_outputs')
    source = source.replace('/kaggle/input', r'E:\aryan_v2')

    # 2. Specific Root Variables (ensure raw strings for Windows)
    source = re.sub(r'NSCLC_ROOT\s*=\s*["\'][^"\']+["\']', r"NSCLC_ROOT = r'E:\\aryan_v2'", source)
    source = re.sub(r'IMAGES_DIR\s*=\s*["\'][^"\']+["\']', r"IMAGES_DIR = r'E:\\aryan_v2\\preprocessed\\lung1\\images'", source)
    source = re.sub(r'LABELS_DIR\s*=\s*["\'][^"\']+["\']', r"LABELS_DIR = r'E:\\aryan_v2\\preprocessed\\lung1\\labels'", source)
    source = re.sub(r'VIZ_DIR\s*=\s*["\'][^"\']+["\']', r"VIZ_DIR = 'v8_outputs/visualizations'", source)
    source = re.sub(r'MODEL_DIR\s*=\s*["\'][^"\']+["\']', r"MODEL_DIR = 'v8_outputs/models'", source)

    # 3. Extension synchronization
    # Match endswith('.nii') or similar
    source = source.replace(".endswith('.nii')", ".endswith('.nii.gz')")
    source = source.replace('.endswith(".nii")', '.endswith(".nii.gz")')
    
    # 4. ID matching logic (ensure it expects _mask.nii.gz)
    if 'image_map' in source and 'label_map' in source:
        # If it's the standard mapping cell, ensure it handles _mask
        source = source.replace("replace('.nii', '')", "replace('.nii.gz', '')")
        source = source.replace("replace('_mask.nii.gz', '')", "replace('_mask.nii.gz', '')") # Already safe or needs fix

    # 5. Stabilization (Retry workers and cache just in case)
    source = re.sub(r'num_workers\s*=\s*[^,\s\)]+', 'num_workers=0', source)
    source = source.replace('CacheDataset', 'Dataset')

    # 6. Cleanup pip and interactive show
    lines = source.split('\n')
    new_lines = []
    for line in lines:
        if line.strip().startswith('!pip') or line.strip().startswith('!mkdir'):
            new_lines.append('# ' + line)
        else:
            new_lines.append(line)
    source = '\n'.join(new_lines)

    return source

# Apply to all code cells
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        if isinstance(cell['source'], list):
            cell['source'] = [exhaustive_patch(line) for line in cell['source']]
        else:
            cell['source'] = exhaustive_patch(cell['source'])

# Insert Path Verification Cell
verification_cell = {
    "cell_type": "code",
    "id": "path_verifier_2026",
    "metadata": {"trusted": True},
    "source": [
        "# ============================================================================\n",
        "# 🔎 AUTOMATED PATH VERIFICATION (RTX 5090 Environment)\n",
        "# ============================================================================\n",
        "import os\n",
        "print(f\"Checking paths in {NSCLC_ROOT}...\")\n",
        "if os.path.exists(IMAGES_DIR) and os.path.exists(LABELS_DIR):\n",
        "    imgs = [f for f in os.listdir(IMAGES_DIR) if f.endswith('.nii.gz')]\n",
        "    lbls = [f for f in os.listdir(LABELS_DIR) if f.endswith('.nii.gz')]\n",
        "    print(f\"✅ SUCCESS: Found {len(imgs)} images and {len(lbls)} labels.\")\n",
        "    if len(imgs) != len(lbls):\n",
        "        print(f\"⚠️  WARNING: Count mismatch! ({len(imgs)} vs {len(lbls)})\")\n",
        "else:\n",
        "    print(\"❌ ERROR: One or more paths do not exist!\")\n",
        "    print(f\"  IMAGES_DIR: {IMAGES_DIR} (Exists: {os.path.exists(IMAGES_DIR)})\")\n",
        "    print(f\"  LABELS_DIR: {LABELS_DIR} (Exists: {os.path.exists(LABELS_DIR)})\")\n"
    ]
}

# Find index to insert verifier (usually after path definitions)
insert_idx = 0
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code' and 'NSCLC_ROOT =' in str(cell['source']):
        insert_idx = i + 1
        break

nb['cells'].insert(insert_idx, verification_cell)

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print(f"Successfully overhauled paths in {notebook_path}")
