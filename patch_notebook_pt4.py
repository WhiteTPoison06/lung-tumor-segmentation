import json

def patch_notebook(ipynb_path: str):
    with open(ipynb_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    for i, cell in enumerate(data.get('cells', [])):
        if cell.get('cell_type') != 'code':
            continue
            
        source = cell.get('source', [])
        
        # Patching out MapLabelValued in cell 8 transforms
        new_source = []
        for line in source:
            if 'MapLabelValued' in line and 'keys=["label"]' in line:
                new_source.append(f"# {line}")  # Comment it out!
            else:
                new_source.append(line)
        
        cell['source'] = new_source

    with open(ipynb_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1)
    
    print("Notebook successfully stripped of redundant MapLabelValued transforms!")

if __name__ == "__main__":
    patch_notebook(r"E:\\aryan\\major.ipynb")
