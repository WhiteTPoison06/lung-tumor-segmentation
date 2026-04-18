import re

notebook_path = r'E:\aryan\major (8).ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Total eradication of the specific Kaggle path (double quoted and single quoted)
# We handle both literal quotes and escaped JSON quotes
replacements = {
    '/kaggle/input/datasets/pruthz/vsdbsdr': r'E:\\aryan_v2\\preprocessed\\lung1',
    '/kaggle/working': r'E:\\aryan\\v8_outputs',
    '/kaggle/input': r'E:\\aryan_v2'
}

for k, v in replacements.items():
    content = content.replace(k, v)

# 2. Force 'r' prefix for critical variables to prevent \a, \p, etc issues
# Using broad string replace to catch all JSON variants
target_vars = ['base', 'NSCLC_ROOT', 'IMAGES_DIR', 'LABELS_DIR']
for var in target_vars:
    # Handle escaped JSON quotes: var = \"E:\\
    content = content.replace(f'{var} = \\"', f'{var} = r\\"')
    # Handle standard quotes: var = "E:\\
    content = content.replace(f'{var} = "', f'{var} = r"')

with open(notebook_path, 'w', encoding='utf-8') as f:
    f.write(content)

print("Final surgical overhaul complete.")

# 3. Final Count Audit
kaggle_count = content.lower().count('kaggle')
print(f"Total Kaggle mentions left in file: {kaggle_count}")
if kaggle_count > 0:
    for i, line in enumerate(content.split('\n')):
        if 'kaggle' in line.lower():
            print(f"Line {i+1}: {line.strip()}")
