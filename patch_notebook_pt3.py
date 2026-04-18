import json
import sys

def patch_notebook(ipynb_path: str):
    with open(ipynb_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    for i, cell in enumerate(data.get('cells', [])):
        if cell.get('cell_type') != 'code':
            continue
            
        source = cell.get('source', [])
        
        # Patching Performance Constants in Cell 8
        if any('CACHE_RATE =' in line for line in source) and any('NUM_WORKERS =' in line for line in source):
            new_source = []
            for line in source:
                if 'CACHE_RATE =' in line:
                    new_source.append('CACHE_RATE = 0.0\n')
                elif 'NUM_WORKERS =' in line:
                    new_source.append('NUM_WORKERS = 2\n')
                else:
                    new_source.append(line)
            cell['source'] = new_source

    with open(ipynb_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1)
    
    print("Notebook successfully patched for RAM optimization!")

if __name__ == "__main__":
    patch_notebook(r"E:\\aryan\\major.ipynb")
