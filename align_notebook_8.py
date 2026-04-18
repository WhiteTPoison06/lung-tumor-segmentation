import json
import os
import re

notebook_path = r'E:\aryan\major (8).ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

def patch_cell(source):
    # 1. Path patching
    if 'NSCLC_ROOT =' in source:
        source = source.replace('NSCLC_ROOT = "/kaggle/input/datasets/pruthz/vsdbsdr"', 'NSCLC_ROOT = r"E:\\aryan_v2"')
        source = source.replace('NSCLC_ROOT = "/kaggle/input/datasets/pruthz/vsdbsdr/"', 'NSCLC_ROOT = r"E:\\aryan_v2"')
    
    if 'IMAGES_DIR =' in source:
        source = source.replace('IMAGES_DIR = "/kaggle/input/datasets/pruthz/vsdbsdr/images"', 'IMAGES_DIR = r"E:\\aryan_v2\\preprocessed\\lung1\\images"')
    
    if 'LABELS_DIR =' in source:
        source = source.replace('LABELS_DIR = "/kaggle/input/datasets/pruthz/vsdbsdr/labels"', 'LABELS_DIR = r"E:\\aryan_v2\\preprocessed\\lung1\\labels"')
    
    # 2. Extension patching
    if "endswith('.nii')" in source:
        source = source.replace("endswith('.nii')", "endswith('.nii.gz')")
    
    # 3. Performance Patch (Spacing)
    if 'Spacingd' in source and 'pixdim=(' in source:
        # Simple replacement for the common spacing (1.5, 1.5, 1.5) to (1.0, 1.0, 1.0)
        source = source.replace('pixdim=(1.5, 1.5, 1.5)', 'pixdim=(1.0, 1.0, 1.0)')
    
    # 4. Hardening (Workers & Cache)
    if 'num_workers=' in source:
        # Replace variable or number with 0
        source = re.sub(r'num_workers\s*=\s*[^,\)]+', 'num_workers=0', source)
    
    if 'CacheDataset' in source:
        source = source.replace('CacheDataset', 'Dataset')
        # Remove cache_rate if present
        source = re.sub(r'cache_rate\s*=\s*[^,\)]+', '', source)
        # Clean up commas if cache_rate was removed and left a trailing one
        source = source.replace(', ,', ',').replace('(,', '(').replace(', )', ')')

    # 5. Loss weighting
    if 'DiceCELoss' in source and 'softmax=True' in source:
        if 'weight=' not in source:
            source = source.replace('softmax=True,', 'softmax=True, weight=torch.tensor([0.2, 0.8]).to(device),')

    # 6. Comment out interactive shows
    if 'plt.show()' in source:
        source = source.replace('plt.show()', '# plt.show()')
    if 'fig.show()' in source:
        source = source.replace('fig.show()', '# fig.show()')

    # 7. Comment out pip installs
    if source.strip().startswith('!pip'):
        source = '# ' + source

    return source

# Process all code cells
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        # source can be a string or a list of strings
        if isinstance(cell['source'], list):
            cell['source'] = [patch_cell(line) for line in cell['source']]
        else:
            cell['source'] = patch_cell(cell['source'])

# Save backup and then overwrite
backup_path = notebook_path + '.backup'
with open(backup_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print(f"Successfully patched {notebook_path}")
