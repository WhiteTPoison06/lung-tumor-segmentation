notebook_path = r'E:\aryan\major (8).ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    content = f.read()

# Force 'r' prefix for the base and NSCLC paths to avoid escape character issues
content = content.replace('base = "E:\\aryan_v2', 'base = r"E:\\aryan_v2')
content = content.replace('NSCLC_ROOT = "E:\\aryan_v2', 'NSCLC_ROOT = r"E:\\aryan_v2')
content = content.replace('IMAGES_DIR = "E:\\aryan_v2', 'IMAGES_DIR = r"E:\\aryan_v2')
content = content.replace('LABELS_DIR = "E:\\aryan_v2', 'LABELS_DIR = r"E:\\aryan_v2')

# Also handle single quotes
content = content.replace("base = 'E:\\aryan_v2", "base = r'E:\\aryan_v2")

with open(notebook_path, 'w', encoding='utf-8') as f:
    f.write(content)

print("Prefix repair complete.")
# Verification
lines = content.split('\n')
for i, line in enumerate(lines):
    if 'base =' in line or 'NSCLC_ROOT =' in line:
        print(f"Line {i+1}: {line.strip()}")
