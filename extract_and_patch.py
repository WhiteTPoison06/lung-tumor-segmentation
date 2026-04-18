import json
import re
import os

def create_production_script(ipynb_path, output_path):
    with open(ipynb_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    script_lines = [
        "#!/usr/bin/env python3\n",
        "# Automatically generated from major.ipynb for stable execution\n",
        "import os\n",
        "import sys\n",
        "import torch\n",
        "\n",
        "if sys.platform == 'win32':\n",
        "    import io\n",
        "    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')\n",
        "    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')\n",
        "\n"
    ]
    
    for cell in data.get('cells', []):
        if cell.get('cell_type') != 'code':
            continue
            
        source = cell.get('source', [])
        cleaned_source = []
        
        for line in source:
            # Detect indentation
            indentMatch = re.match(r'^(\s*)', line)
            indent = indentMatch.group(1) if indentMatch else ""

            # 1. Skip pip installs
            if '%pip install' in line or '!pip install' in line:
                continue
                
            # 2. Skip magics
            if line.strip().startswith('%') or line.strip().startswith('!'):
                continue
            
            # 3. Patch Paths
            if 'NSCLC_ROOT =' in line:
                line = f'{indent}NSCLC_ROOT = r"E:\\aryan_v2"\n'
            elif 'IMAGES_DIR =' in line:
                line = f'{indent}IMAGES_DIR = r"E:\\aryan_v2\\preprocessed\\lung1\\images"\n'
            elif 'LABELS_DIR =' in line:
                line = f'{indent}LABELS_DIR = r"E:\\aryan_v2\\preprocessed\\lung1\\labels"\n'
                
            # 4. Patch Label Mapping Logic
            elif 'image_map =' in line and 'image_files' in line:
                line = f"{indent}image_map = {{f.replace('.nii.gz', ''): f for f in image_files}}\n"
            elif 'label_map =' in line and 'label_files' in line:
                line = f"{indent}label_map = {{f.replace('_mask.nii.gz', '').replace('.nii.gz', ''): f for f in label_files}}\n"
            
            # 5. Optimization: RAM safety and Disable causing MapLabelValued
            elif 'CACHE_RATE =' in line:
                line = f'{indent}CACHE_RATE = 0.0\n'
            elif 'NUM_WORKERS =' in line:
                line = f'{indent}NUM_WORKERS = 4\n' # Balanced for 5090
            
            elif 'MapLabelValued' in line:
                if 'from monai.transforms' in line:
                    # Keep the import but make sure MapLabelValued is included
                    if 'MapLabelValued' not in line:
                         line = line.replace('(', '(MapLabelValued, ')
                elif 'keys=["label"]' in line:
                    line = f"{indent}# {line.lstrip()}" # Comment out the execution
            
            cleaned_source.append(line)
        
        script_lines.extend(cleaned_source)
        script_lines.append("\n\n")

    with open(output_path, 'w', encoding='utf-8') as f:
        f.writelines(script_lines)
    
    print(f"Production script created at {output_path}")

if __name__ == "__main__":
    create_production_script(r"E:\aryan\major.ipynb", r"E:\aryan\major_production_high_perf.py")
