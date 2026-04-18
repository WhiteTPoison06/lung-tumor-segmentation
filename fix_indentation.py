import sys

def wrap_in_main(py_path):
    with open(py_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    new_lines = []
    # Keep imports at the top (Line 1-11)
    new_lines.extend(lines[:12])
    
    # Add the guard
    new_lines.append("if __name__ == '__main__':\n")
    new_lines.append("    print('🚀 Entering Main Execution Loop...')\n")
    
    # Indent all subsequent lines
    for line in lines[12:]:
        # Skip original guard lines if they were added haphazardly
        if 'if __name__ == "__main__":' in line or 'if __name__ == \'__main__\':' in line:
            continue
        new_lines.append("    " + line)
        
    with open(py_path, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)
    
    print(f"Propagated main guard and indentation to {py_path}")

if __name__ == "__main__":
    wrap_in_main(r"E:\aryan\major_production_high_perf.py")
