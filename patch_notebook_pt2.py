import json
import sys

def patch_notebook(ipynb_path: str):
    with open(ipynb_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    for i, cell in enumerate(data.get('cells', [])):
        if cell.get('cell_type') != 'code':
            continue
            
        source = cell.get('source', [])
        
        # Patching Cell 0: Strip Pip Installs
        if any('%pip install' in line for line in source):
            new_source = [line for line in source if '%pip install' not in line]
            if len(new_source) == 0 or (len(new_source) == 1 and new_source[0].strip() == ""):
                new_source = ["print('Environment pip checks bypassed for local RTX 5090 run.')\n"]
            cell['source'] = new_source

        # Patching Cell 1: Add MapLabelValued import
        if any('from monai.transforms import (' in line for line in source):
            new_source = []
            for line in source:
                new_source.append(line)
                if 'from monai.transforms import (' in line:
                    new_source.append("    MapLabelValued,\n")
            cell['source'] = new_source

    with open(ipynb_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1)
    
    print("Notebook successfully stripped of pip installs and missing imports injected!")

if __name__ == "__main__":
    patch_notebook(r"E:\\aryan\\major.ipynb")
