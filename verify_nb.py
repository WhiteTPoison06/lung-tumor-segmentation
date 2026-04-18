import nbformat

nb = nbformat.read('e:/aryan/major.ipynb', as_version=4)
with open('e:/aryan/_check.txt', 'w', encoding='utf-8') as f:
    f.write(f"Total cells: {len(nb.cells)}\n\n")
    for i, c in enumerate(nb.cells):
        if c.cell_type == 'code':
            lines = c.source.split('\n')
            last_line = lines[-1].strip() if lines else ''
            f.write(f"Cell {i+1:2d} (id={c.get('id','?')[:16]}): FIRST: {lines[0][:80]}\n")
            f.write(f"{'':43s} LAST: {last_line[:80]}\n")
            
            if c.source.strip().endswith("mode=('bilinear', 'nearest')),"):
                f.write(f"  ⚠️  TRUNCATED CELL!\n")
            f.write("\n")
