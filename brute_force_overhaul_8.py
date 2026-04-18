import os
import re

notebook_path = r'E:\aryan\major (8).ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Global Scrub of both single and double quoted kaggle paths
# We use backslash escaping for the replacement to keep the JSON valid
content = content.replace('/kaggle/input/datasets/pruthz/vsdbsdr', r'E:\\aryan_v2\\preprocessed\\lung1')
content = content.replace('/kaggle/working', r'E:\\aryan\\v8_outputs')
content = content.replace('/kaggle/input', r'E:\\aryan_v2')

# 2. Specifically fix the 'base =' line the user is seeing
# Match: base = \"/kaggle/input/datasets/pruthz/vsdbsdr\"
# Replace with: base = r\"E:\\aryan_v2\\preprocessed\\lung1\"
content = re.sub(
    r'base = \\"/kaggle/input/datasets/pruthz/vsdbsdr\\"', 
    r'base = r\"E:\\\\aryan_v2\\\\preprocessed\\\\lung1\"', 
    content
)

# 3. Final safety check on other variables
content = re.sub(
    r'NSCLC_ROOT = \\"E:\\\\aryan_v2\\"', 
    r'NSCLC_ROOT = r\"E:\\\\aryan_v2\"', 
    content
)

with open(notebook_path, 'w', encoding='utf-8') as f:
    f.write(content)

print(f"Brute force overhaul complete.")

# 4. Verification Check
# Let's read the lines around the 'base =' to prove it to the user
print("\nVerifying specific cell content (Lines 170-190 approx):")
lines = content.split('\n')
for i, line in enumerate(lines):
    if 'base = ' in line:
        print(f"Line {i+1}: {line.strip()}")
