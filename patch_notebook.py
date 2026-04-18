import json
import sys

def patch_notebook(ipynb_path: str):
    with open(ipynb_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    for cell in data.get('cells', []):
        if cell.get('cell_type') != 'code':
            continue
            
        source = cell.get('source', [])
        
        # Patching paths in Cell 4
        if any('IMAGES_DIR =' in line for line in source) or any('NSCLC_ROOT =' in line for line in source):
            new_source = []
            for line in source:
                if 'NSCLC_ROOT =' in line:
                    new_source.append('NSCLC_ROOT = r"E:\\\\aryan_v2"\n')
                elif 'IMAGES_DIR =' in line:
                    new_source.append('IMAGES_DIR = r"E:\\\\aryan_v2\\\\preprocessed\\\\lung1\\\\images"\n')
                elif 'LABELS_DIR =' in line:
                    new_source.append('LABELS_DIR = r"E:\\\\aryan_v2\\\\preprocessed\\\\lung1\\\\labels"\n')
                else:
                    new_source.append(line)
            cell['source'] = new_source

        # Patching label mapping in Cell 5
        if any('image_map =' in line for line in source) and any('label_map =' in line for line in source):
            new_source = []
            for line in source:
                if 'image_map =' in line:
                    new_source.append("image_map = {f.replace('.nii.gz', ''): f for f in image_files}\n")
                elif 'label_map =' in line:
                    new_source.append("label_map = {f.replace('_mask.nii.gz', '').replace('.nii.gz', ''): f for f in label_files}\n")
                else:
                    new_source.append(line)
            cell['source'] = new_source

    with open(ipynb_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1)
    
    print("Notebook successfully patched for LUNG1 mapping!")

if __name__ == "__main__":
    patch_notebook("E:\\\\aryan\\\\major.ipynb")
