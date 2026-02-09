import os
import json
from neo4j import GraphDatabase
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
AUTH = (os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "password"))

def run_query(query):
    driver = None
    try:
        driver = GraphDatabase.driver(URI, auth=AUTH)
        driver.verify_connectivity()
        with driver.session() as session:
            result = session.run(query)
            # Filter out None/Empty values and strip whitespace
            return [str(record["name"]).strip() for record in result if record.get("name") and str(record["name"]).strip()]
    except Exception as e:
        print(f"Error executing query: {query}")
        print(f"Error details: {e}")
        return []
    finally:
        if driver:
            driver.close()

def save_json(data, filename):
    # Ensure directory exists using absolute path
    output_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)
    
    filepath = os.path.join(output_dir, filename)
    
    # 1. Clean data: Strip whitespace, filter empty strings
    cleaned_data = [str(item).strip() for item in data if item and str(item).strip()]
    
    # 2. Remove duplicates (using set) and Sort
    unique_data = sorted(list(set(cleaned_data)))
    
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(unique_data, f, ensure_ascii=False, indent=2)
    print(f"✅ Saved {len(unique_data)} unique items to {filename}")

def extract_nlem_placeholder():
    """
    Placeholder function for extracting NLEM entities.
    NLEM data is typically found in GP nodes (e.g., nlem_class, is_nlem).
    """
    # print("Extracting NLEM (GP)...")
    # # Example query: Match GP nodes with NLEM property
    # nlem_list = run_query("MATCH (n:GP) WHERE n.nlem_class IS NOT NULL RETURN DISTINCT n.nlem_class as name")
    # save_json(nlem_list, "entities_nlem.json")
    pass

def main():
    print(f"🚀 Connecting to Neo4j at {URI}...")
    
    # 1. DRUG (Generic Name) from SUBS and VTM
    print("\n1. Extracting DRUG names (SUBS + VTM)...")
    # SUBS: Substance mappings
    drugs_subs = run_query("MATCH (n:SUBS) RETURN DISTINCT n.name as name")
    print(f"   - Found {len(drugs_subs)} SUBS")
    
    # VTM: Virtual Therapeutic Moiety (Base formula)
    drugs_vtm = run_query("MATCH (n:VTM) RETURN DISTINCT n.name as name")
    print(f"   - Found {len(drugs_vtm)} VTM")
    
    drugs = drugs_subs + drugs_vtm
    save_json(drugs, "entities_drug.json")

    # 2. BRAND from TP (Trade Product)
    print("\n2. Extracting BRAND names (TP)...")
    # Try getting tradeName first, which is cleaner
    brands = run_query("MATCH (n:TP) WHERE n.trade_name IS NOT NULL RETURN DISTINCT n.trade_name as name")
    
    # If empty (depending on schema), fallback or specific logic
    if not brands:
        print("   ⚠️ No 'tradeName' property found, checking 'fsn'...")
        # Note: FSN usually contains Brand + Strength + Form. Might need parsing if tradeName isn't available.
        # But for now, let's grab what's available.
        brands = run_query("MATCH (n:TP) RETURN DISTINCT n.name as name")
        
    save_json(brands, "entities_brand.json")

    # 3. MANUFACTURER from TP
    print("\n3. Extracting MANUFACTURER names (TP)...")
    manufacturers = run_query("MATCH (n:TP) WHERE n.manufacturer IS NOT NULL RETURN DISTINCT n.manufacturer as name")
    save_json(manufacturers, "entities_manufacturer.json")

    # 4. FORM from GP (Generic Product)
    print("\n4. Extracting DOSAGE FORM (GP)...")
    # Correct property is 'dosageform' (lowercase)
    forms = run_query("MATCH (n:GP) WHERE n.dosageform IS NOT NULL RETURN DISTINCT n.dosageform as name")
    save_json(forms, "entities_form.json")

    # 5. STRENGTH from GP
    # Trying common property names for strength
    print("\n5. Extracting STRENGTH (GP)...")
    strengths = run_query("MATCH (n:GP) WHERE n.strength IS NOT NULL RETURN DISTINCT n.strength as name")
    # Sometimes strength is embedded in FSN, but if we have the property, great.
    save_json(strengths, "entities_strength.json")

    # 6. NLEM (Placeholder)
    # extract_nlem_placeholder()

    print("\n✅ Extraction complete!")

if __name__ == "__main__":
    main()
