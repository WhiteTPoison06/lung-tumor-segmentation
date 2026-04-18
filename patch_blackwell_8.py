import json
import os

notebook_path = r"e:\aryan\major (8).ipynb"

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Patch the first cell (installation cell)
first_cell = nb['cells'][0]
first_cell['source'] = [
    "# 🚀 RTX 5090 Blackwell Fix (CUDA 13.2 Nightly): Install compatible PyTorch\n",
    "import sys\n",
    "import torch\n",
    "\n",
    "def check_compatibility():\n",
    "    if torch.cuda.is_available():\n",
    "        try:\n",
    "            # Try a simple tensor operation\n",
    "            torch.ones(1).cuda()\n",
    "            print(f\"✅ CUDA compatibility verified. PyTorch version: {torch.__version__}\")\n",
    "            print(f\"   CUDA version in PyTorch: {torch.version.cuda}\")\n",
    "            return True\n",
    "        except RuntimeError as e:\n",
    "            if \"no kernel image\" in str(e):\n",
    "                print(\"❌ PyTorch version mismatch for RTX 5090 (Blackwell)!\")\n",
    "                return False\n",
    "    return True\n",
    "\n",
    "if not check_compatibility():\n",
    "    print(\"Installing Blackwell-compatible PyTorch for CUDA 13.2 (Nightly)...\")\n",
    "    # Using cu132 nightly index per user request for RTX 5090 Blackwell support\n",
    "    !{sys.executable} -m pip install --quiet --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu132 --upgrade\n",
    "    print(\"✅ Update complete. PLEASE RESTART THE KERNEL NOW!\")\n",
    "else:\n",
    "    print(\"✅ Current environment is compatible with RTX 5090 (Blackwell).\")\n"
]

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Notebook installation cell updated for CUDA 13.2 (Nightly).")
