import json
import os
import re

notebook_path = r'E:\aryan\major (8).ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

def surgical_replace(text):
    if not isinstance(text, str):
        return text
    
    # 1. Direct Kaggle Path Scrub
    # Handle the specific dataset string the user is seeing
    text = text.replace('/kaggle/input/datasets/pruthz/vsdbsdr', r'E:\aryan_v2\preprocessed\lung1')
    text = text.replace('/kaggle/input/datasets/pruthz/vsdbsdr/', r'E:\aryan_v2\preprocessed\lung1/')
    text = text.replace('/kaggle/working', './v8_outputs')
    text = text.replace('/kaggle/input/', r'E:\aryan_v2/')
    text = text.replace('/kaggle/input', r'E:\aryan_v2')

    # 2. Variable Repair (Force Raw Strings)
    # This specifically targets the line in the user's traceback
    text = re.sub(r'base\s*=\s*["\'][^"\']+["\']', r"base = r'E:\\aryan_v2\\preprocessed\\lung1'", text)
    text = re.sub(r'NSCLC_ROOT\s*=\s*["\'][^"\']+["\']', r"NSCLC_ROOT = r'E:\\aryan_v2'", text)
    text = re.sub(r'IMAGES_DIR\s*=\s*["\'][^"\']+["\']', r"IMAGES_DIR = r'E:\\aryan_v2\\preprocessed\\lung1\\images'", text)
    text = re.sub(r'LABELS_DIR\s*=\s*["\'][^"\']+["\']', r"LABELS_DIR = r'E:\\aryan_v2\\preprocessed\\lung1\\labels'", text)

    # 3. Extension and ID Match repair
    text = text.replace(".endswith('.nii')", ".endswith('.nii.gz')")
    text = text.replace(".endswith(\".nii\")", ".endswith(\".nii.gz\")")
    text = text.replace("replace('.nii', '')", "replace('.nii.gz', '')")

    return text

# Recursively clean the entire JSON structure
def clean_obj(obj):
    if isinstance(obj, dict):
        return {k: clean_obj(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        # Join source lines into a single string for robust patching
        if len(obj) > 0 and isinstance(obj[0], str):
            joined = "".join(obj)
            return [surgical_replace(joined)]
        return [clean_obj(v) for v in obj]
    elif isinstance(obj, str):
        return surgical_replace(obj)
    return obj

nb = clean_obj(nb)

# Final validation audit
nb_str = json.dumps(nb)
kaggle_count = nb_str.lower().count('kaggle')
vsdbsdr_count = nb_str.lower().count('vsdbsdr')

print(f"Audit Results:")
print(f"  Kaggle mentions remaining: {kaggle_count}")
print(f"  vsdbsdr mentions remaining: {vsdbsdr_count}")

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print(f"Surgical patch complete.")
