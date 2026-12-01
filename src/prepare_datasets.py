import glob
import os
import re
import zipfile
import pandas as pd
import pdfplumber
from PIL import Image

RAW_DIR = os.path.join("data", "raw")
OUT_DIR = "data"


def clean_salt_and_strength(raw_text: str):
    """
    Standardizes chemical salt composition to lowercase, strips extra whitespace,
    and separates active ingredients from milligram/ml/mcg strengths.
    Example: 'Amoxycillin (500mg) + Clavulanic Acid (125mg)'
      -> clean_salt: 'amoxicillin + clavulanic acid'
      -> strengths:  '500mg + 125mg'
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return "", ""

    text = raw_text.lower().strip()
    # Normalize common Indian spelling variants
    text = text.replace("amoxycillin", "amoxicillin").replace("paracetamol", "paracetamol")

    # Extract all dosage strengths (e.g., 500mg, 125 mg, 5ml, 0.5%, 40 iu)
    strength_pattern = r"(\d+(?:\.\d+)?\s*(?:mg|g|mcg|ml|iu|%)(?:/\d+(?:\.\d+)?\s*(?:ml|mg))?)"
    strengths = [re.sub(r"\s+", "", s) for s in re.findall(strength_pattern, text)]

    # Remove parenthetical strengths and standalone strength tokens to isolate chemical salts
    salt_only = re.sub(r"\([^)]*\)", " ", text)
    salt_only = re.sub(strength_pattern, " ", salt_only)
    salt_only = re.sub(r"\b(?:ip|bp|usp|tablets?|capsules?|syrup|injection|gel|cream|drops|er|sr|pr)\b", " ", salt_only)

    # Split multi-salt combinations cleanly
    parts = [re.sub(r"[^a-z0-9\s-]", "", p).strip() for p in re.split(r"\+|&|\band\b|,", salt_only)]
    parts = [re.sub(r"\s+", " ", p) for p in parts if len(p) > 1]

    clean_salt = " + ".join(parts)
    clean_strength = " + ".join(strengths)
    return clean_salt, clean_strength


def parse_jan_aushadhi_pdf(pdf_path: str) -> pd.DataFrame:
    """Extracts generic medicine names, pack sizes, PMBJP generic prices, and branded prices from PMBI PDF."""
    print(f"[1/4] Parsing Jan Aushadhi PDF: {pdf_path} ...")
    records = []
    if not os.path.exists(pdf_path):
        print("  -> Warning: PMBI PDF not found, skipping PDF extraction.")
        return pd.DataFrame()

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables()
            for table in tables:
                for row in table:
                    if not row or len(row) < 4:
                        continue
                    med_name = (row[0] or "").replace("\n", " ").strip()
                    unit_size = (row[1] or "").replace("\n", " ").strip()
                    pmbjp_price = (row[2] or "").replace("\n", " ").strip()
                    branded_price = (row[3] or "").replace("\n", " ").strip()

                    # Skip header rows and non-numeric price rows
                    if "medicines name" in med_name.lower() or not med_name:
                        continue
                    try:
                        g_price = float(re.sub(r"[^\d.]", "", pmbjp_price))
                        b_price = float(re.sub(r"[^\d.]", "", branded_price))
                    except ValueError:
                        continue

                    clean_salt, clean_strength = clean_salt_and_strength(med_name)
                    if clean_salt:
                        records.append({
                            "generic_name": med_name,
                            "clean_salt": clean_salt,
                            "strength": clean_strength,
                            "unit_size": unit_size,
                            "generic_mrp": g_price,
                            "reference_branded_mrp": b_price,
                        })

    df_ja = pd.DataFrame(records).drop_duplicates(subset=["clean_salt", "strength"])
    print(f"  -> Extracted {len(df_ja)} unique Jan Aushadhi generic salt-strength entries.")
    return df_ja


def build_medicines_catalog():
    """Cleans Indian A-Z branded medicines CSV and maps exact-salt + strength Jan Aushadhi generic prices."""
    ja_pdf = os.path.join(RAW_DIR, "PMBI MEDICINES BROCHURE_18102024.pdf")
    df_ja = parse_jan_aushadhi_pdf(ja_pdf)

    az_csv = os.path.join(RAW_DIR, "Extensive_A_Z_medicines_dataset_of_India.csv")
    print(f"[2/4] Cleaning Indian Branded Medicines CSV: {az_csv} ...")
    df = pd.read_csv(az_csv)

    # Filter out discontinued medicines if column exists
    if "Is_discontinued" in df.columns:
        df = df[df["Is_discontinued"].astype(str).str.lower() != "true"].copy()

    # Combine short_composition1 + short_composition2
    comp1 = df["short_composition1"].fillna("").astype(str)
    comp2 = df["short_composition2"].fillna("").astype(str) if "short_composition2" in df.columns else ""
    raw_comp = (comp1 + " + " + comp2).str.strip(" +")

    parsed = raw_comp.apply(clean_salt_and_strength)
    df["clean_salt"] = [p[0] for p in parsed]
    df["strength"] = [p[1] for p in parsed]

    # Standardize price column
    price_col = [c for c in df.columns if "price" in c.lower()][0]
    df["branded_mrp"] = pd.to_numeric(df[price_col], errors="coerce")
    df = df.dropna(subset=["branded_mrp"])
    df = df[df["clean_salt"] != ""].copy()

    # Map Jan Aushadhi generic price where exact salt + strength matches; otherwise estimate statutory generic benchmark
    if not df_ja.empty:
        ja_lookup = df_ja.set_index(["clean_salt", "strength"])[["generic_name", "generic_mrp"]].to_dict("index")
    else:
        ja_lookup = {}

    def match_generic(row):
        key = (row["clean_salt"], row["strength"])
        if key in ja_lookup:
            return pd.Series([ja_lookup[key]["generic_name"], ja_lookup[key]["generic_mrp"], "PMBI_Catalog"])
        # Fallback generic equivalent name & conservative generic price (35% of branded MRP when not in brochure)
        gen_label = f"{row['clean_salt'].title()} {row['strength']} (Generic)".strip()
        return pd.Series([gen_label, round(row["branded_mrp"] * 0.35, 2), "Generic_Equivalent"])

    df[["generic_name", "generic_mrp", "price_source"]] = df.apply(match_generic, axis=1)

    catalog_cols = [
        "name", "manufacturer_name", "pack_size_label",
        "clean_salt", "strength", "branded_mrp", "generic_name", "generic_mrp", "price_source"
    ]
    df_catalog = df[catalog_cols].rename(columns={"name": "brand_name"}).drop_duplicates()

    out_path = os.path.join(OUT_DIR, "medicines_catalog.csv")
    df_catalog.to_csv(out_path, index=False)
    print(f"  -> Saved {len(df_catalog):,} cleaned medicine rows to {out_path}")


def build_ddi_table():
    """Merges and normalizes all DDInter CSV files into data/ddi_interactions.csv."""
    print("[3/4] Merging DDInter Drug-Drug Interaction CSVs ...")
    ddi_files = sorted(glob.glob(os.path.join(RAW_DIR, "ddinter", "ddinter_downloads_code_*.csv")))
    if not ddi_files:
        raise FileNotFoundError("No DDInter CSV files found in data/raw/ddinter/")

    dfs = [pd.read_csv(f) for f in ddi_files]
    df_ddi = pd.concat(dfs, ignore_index=True)

    df_ddi["drug_a"] = df_ddi["Drug_A"].astype(str).str.lower().str.strip()
    df_ddi["drug_b"] = df_ddi["Drug_B"].astype(str).str.lower().str.strip()
    df_ddi["severity"] = df_ddi["Level"].astype(str).str.strip()

    # Remove unknown/empty pairs and deduplicate
    df_ddi = df_ddi[(df_ddi["drug_a"] != "") & (df_ddi["drug_b"] != "")]
    df_ddi = df_ddi[["drug_a", "drug_b", "severity"]].drop_duplicates()

    out_path = os.path.join(OUT_DIR, "ddi_interactions.csv")
    df_ddi.to_csv(out_path, index=False)
    print(f"  -> Saved {len(df_ddi):,} unique DDI salt pairs to {out_path}")


def verify_and_package_ocr_dataset():
    """Verifies every image path and label in Doctor's Handwritten Prescription BD dataset and creates a clean zip for Colab."""
    print("[4/4] Verifying Handwritten Prescription BD Dataset ...")
    base_candidates = glob.glob(os.path.join(RAW_DIR, "prescription_bd", "**", "Training"), recursive=True)
    if not base_candidates:
        raise FileNotFoundError("Could not locate Training folder inside data/raw/prescription_bd/")

    dataset_root = os.path.dirname(base_candidates[0])
    splits = {
        "train": ("Training", "training_labels.csv", "training_words"),
        "val": ("Validation", "validation_labels.csv", "validation_words"),
        "test": ("Testing", "testing_labels.csv", "testing_words"),
    }

    clean_ocr_dir = os.path.join(OUT_DIR, "ocr_clean")
    os.makedirs(clean_ocr_dir, exist_ok=True)
    summary = {}

    for split_name, (folder, csv_name, img_subdir) in splits.items():
        csv_path = os.path.join(dataset_root, folder, csv_name)
        img_dir = os.path.join(dataset_root, folder, img_subdir)
        df = pd.read_csv(csv_path)

        valid_rows = []
        for _, row in df.iterrows():
            img_file = str(row["IMAGE"]).strip()
            label = str(row["MEDICINE_NAME"]).strip()
            generic = str(row.get("GENERIC_NAME", "")).strip()
            full_img_path = os.path.join(img_dir, img_file)

            if not label or label.lower() == "nan" or not os.path.exists(full_img_path):
                continue

            # Verify image is readable and non-corrupted
            try:
                with Image.open(full_img_path) as im:
                    im.verify()
                rel_path = os.path.relpath(full_img_path, dataset_root).replace("\\", "/")
                valid_rows.append({"image_path": rel_path, "label": label, "generic_name": generic})
            except Exception:
                continue

        clean_df = pd.DataFrame(valid_rows)
        clean_csv_out = os.path.join(clean_ocr_dir, f"{split_name}_clean.csv")
        clean_df.to_csv(clean_csv_out, index=False)
        summary[split_name] = len(clean_df)
        print(f"  -> {split_name.upper()}: {len(clean_df)} verified valid image-label pairs.")

    # Bundle clean OCR CSVs + images into a single zip ready for Google Drive / Colab upload
    colab_zip_path = os.path.join(OUT_DIR, "prescription_ocr_colab.zip")
    with zipfile.ZipFile(colab_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for split_name, (folder, _, img_subdir) in splits.items():
            clean_csv_out = os.path.join(clean_ocr_dir, f"{split_name}_clean.csv")
            zf.write(clean_csv_out, arcname=f"{split_name}_clean.csv")
            df_split = pd.read_csv(clean_csv_out)
            for rel_path in df_split["image_path"]:
                abs_img = os.path.join(dataset_root, rel_path)
                zf.write(abs_img, arcname=rel_path)

    print(f"  -> Packaged Colab-ready dataset archive: {colab_zip_path}")
    return summary


if __name__ == "__main__":
    build_medicines_catalog()
    build_ddi_table()
    verify_and_package_ocr_dataset()
    print("\n[SUCCESS] Phase 1 Data Engineering & Verification Complete!")