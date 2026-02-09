import json
import os
import glob
from collections import Counter

def load_json(filename):
    filepath = os.path.join(os.path.dirname(__file__), filename)
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

def analyze_list(name, data, file):
    file.write(f"\n--- {name} Analysis ---\n")
    count = len(data)
    file.write(f"Count: {count}\n")
    if count == 0:
        return
    
    lengths = [len(s) for s in data]
    avg_len = sum(lengths) / count
    max_len = max(lengths)
    min_len = min(lengths)
    
    file.write(f"Length: Min={min_len}, Max={max_len}, Avg={avg_len:.1f}\n")
    file.write(f"Samples (First 5): {data[:5]}\n")
    file.write(f"Samples (Last 5):  {data[-5:]}\n")
    
    # Check for specific patterns
    has_suffix = sum(1 for s in data if "(SUBS)" in s or "(VTM)" in s)
    if has_suffix > 0:
        file.write(f"WARN: Found {has_suffix} items with (SUBS)/(VTM) suffix\n")
        
    has_plus = sum(1 for s in data if "+" in s)
    if has_plus > 0:
        file.write(f"INFO: Found {has_plus} combo items containing '+'\n")

def main():
    base_dir = "experiments/name_entity_extraction_benckmarks/"
    files = {
        "DRUG": base_dir + "entities_drug.json",
        "BRAND": base_dir + "entities_brand.json",
        "MANUFACTURER": base_dir + "entities_manufacturer.json",
        "FORM": base_dir + "entities_form.json",
        "STRENGTH": base_dir + "entities_strength.json"
    }
    
    loaded_data = {}
    output_path = "report.txt"
    
    with open(output_path, "w", encoding="utf-8") as report_file:
        for key, filename in files.items():
            try:
                # Need to handle path correctly if running from root
                if not os.path.exists(filename):
                     # Try relative to script location
                     filename = os.path.join(os.path.dirname(__file__), os.path.basename(filename))
                
                data = load_json(filename)
                loaded_data[key] = set(data) # Use set for faster overlap check
                analyze_list(key, list(data), report_file) # Pass list for order
            except Exception as e:
                report_file.write(f"Error loading {filename}: {e}\n")

        # Cross Analysis
        if "DRUG" in loaded_data and "BRAND" in loaded_data:
            overlap = loaded_data["DRUG"].intersection(loaded_data["BRAND"])
            report_file.write(f"\n--- Overlap Analysis (Drug vs Brand) ---\n")
            report_file.write(f"Count: {len(overlap)}\n")
            if overlap:
                report_file.write(f"Samples: {list(overlap)[:10]}\n")
                
    print(f"Analysis complete. Report saved to {output_path}")
