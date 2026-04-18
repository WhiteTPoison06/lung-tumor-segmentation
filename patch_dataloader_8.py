import json
import os

notebook_path = r"e:\aryan\major (8).ipynb"

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

found = False
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = cell['source']
        source_str = "".join(source)
        if "train_loader = DataLoader(" in source_str:
            print("Found target cell. Patching...")
            new_source = [
                "from monai.data import DataLoader, pad_list_data_collate\n",
                "import psutil, os\n",
                "\n",
                "# ─────────────────────────────────────────────────────────────────────────────\n",
                "# DataLoader notes for PersistentDataset:\n",
                "#\n",
                "# • num_workers: each worker reads a pre-processed .pt file from disk and\n",
                "#   runs ONLY the random augmentation transforms.  2–4 workers is enough\n",
                "#   because the bottleneck is now GPU compute, not IO decoding.\n",
                "#   (With Dataset, workers operated on in-memory tensors — faster but\n",
                "#    was causing the OOM crash when the parent process had 6+ GB already loaded)\n",
                "#\n",
                "# • persistent_workers=True: keeps workers alive between epochs.\n",
                "#   Safe with PersistentDataset; each worker holds its disk file handle open\n",
                "#   but NOT the full tensor → no RAM accumulation across epochs.\n",
                "#\n",
                "# • prefetch_factor=2: each worker pre-loads 2 batches ahead.\n",
                "#   Keeps GPU fed without buffering large volumes.\n",
                "# ─────────────────────────────────────────────────────────────────────────────\n",
                "\n",
                "# Determine safe num_workers based on available CPU cores\n",
                "CPU_COUNT     = psutil.cpu_count(logical=False) or 4\n",
                "TRAIN_WORKERS = min(4, CPU_COUNT - 1)   # leave cores free\n",
                "VAL_WORKERS   = min(2, CPU_COUNT - 1)\n",
                "\n",
                "train_loader = DataLoader(\n",
                "    train_ds,\n",
                "    batch_size=2,               # Reduced from 4 → 2 to further cut RAM per batch\n",
                "                                # (each 96³ float32 volume ≈ 3.5 MB;\n",
                "                                #  batch=2 + 2 prefetch = 4 volumes ≈ 14 MB in RAM)\n",
                "    shuffle=True,\n",
                "    num_workers=TRAIN_WORKERS,  # 🚀 Fixed: Must be > 0 for prefetch/persistent\n",
                "    pin_memory=True,\n",
                "    drop_last=True,\n",
                "    collate_fn=pad_list_data_collate,\n",
                "    persistent_workers=True,\n",
                "    prefetch_factor=2,\n",
                ")\n",
                "\n",
                "val_loader = DataLoader(\n",
                "    val_ds,\n",
                "    batch_size=1,               # 1 full 96³ volume at a time for sliding window\n",
                "    num_workers=VAL_WORKERS,    # 🚀 Fixed: Must be > 0 for prefetch/persistent\n",
                "    pin_memory=True,\n",
                "    collate_fn=pad_list_data_collate,\n",
                "    persistent_workers=True,\n",
                "    prefetch_factor=2,\n",
                ")\n",
                "\n",
                "ram = psutil.virtual_memory()\n",
                "print(f\"✅ DataLoaders ready\")\n",
                "print(f\"   train : {len(train_loader)} steps/epoch  \"\n",
                "      f\"(batch={train_loader.batch_size},  workers={TRAIN_WORKERS})\")\n",
                "print(f\"   val   : {len(val_loader)} steps/epoch  \"\n",
                "      f\"(batch=1,  workers={VAL_WORKERS})\")\n",
                "print(f\"   RAM   : {ram.available/1e9:.1f} GB free of {ram.total/1e9:.1f} GB total\")\n",
                "print(f\"\\n💡 Per-epoch RAM budget:\")\n",
                "print(f\"   • Each 96³ float32 volume ≈ 3.5 MB\")\n",
                "print(f\"   • batch=2 × 2 prefetch = ~14 MB in RAM at any moment\")\n",
                "print(f\"   • No full-dataset tensor in memory (PersistentDataset reads from disk)\")\n"
            ]
            cell['source'] = new_source
            found = True
            break # Assuming only one cell needs this specific update based on context

if found:
    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print("Notebook updated successfully.")
else:
    print("Could not find target cell.")
