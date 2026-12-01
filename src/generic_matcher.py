import json
import os
import re
from typing import Dict, List, Optional
import faiss
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from sentence_transformers import SentenceTransformer

CATALOG_PATH = os.path.join("data", "medicines_catalog.csv")
FAISS_INDEX_PATH = os.path.join("models", "salt_faiss.index")
FAISS_META_PATH = os.path.join("models", "salt_faiss_meta.json")
EMBED_MODEL_NAME = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"


class BrandToGenericMatcher:
    def __init__(
        self,
        catalog_path: str = CATALOG_PATH,
        index_path: str = FAISS_INDEX_PATH,
        meta_path: str = FAISS_META_PATH,
        embed_model_name: str = EMBED_MODEL_NAME,
    ):
        if not os.path.exists(catalog_path):
            raise FileNotFoundError(f"Catalog not found at {catalog_path}. Run Phase 1 prepare_datasets.py first.")

        self.df = pd.read_csv(catalog_path)
        self.df["brand_name"] = self.df["brand_name"].fillna("").astype(str)
        self.df["clean_salt"] = self.df["clean_salt"].fillna("").astype(str).str.lower().str.strip()
        self.df["strength"] = self.df["strength"].fillna("").astype(str).str.lower().str.strip()

        # Extract core brand token (e.g. 'Augmentin 625 Duo Tablet' -> 'augmentin') for fast fuzzy recovery
        self.df["brand_core"] = self.df["brand_name"].apply(self._extract_core_brand)
        self.unique_brand_cores = sorted(list({b for b in self.df["brand_core"] if len(b) >= 3}))

        # Group catalog by (clean_salt, strength) for exact-salt + exact-strength lookup
        self.salt_strength_groups = {}
        for (salt, strength), grp in self.df.groupby(["clean_salt", "strength"]):
            if salt:
                cheapest = grp.sort_values("generic_mrp", ascending=True).iloc[0]
                median_branded = float(grp["branded_mrp"].median())
                self.salt_strength_groups[(salt, strength)] = {
                    "clean_salt": salt,
                    "strength": strength,
                    "generic_name": str(cheapest["generic_name"]),
                    "generic_mrp": float(cheapest["generic_mrp"]),
                    "typical_branded_mrp": round(median_branded, 2),
                    "price_source": str(cheapest["price_source"]),
                }

        self.embedder = SentenceTransformer(embed_model_name)
        self.index_path = index_path
        self.meta_path = meta_path

        if os.path.exists(index_path) and os.path.exists(meta_path):
            self.faiss_index = faiss.read_index(index_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                self.unique_salts: List[str] = json.load(f)
        else:
            self.build_and_save_faiss_index()

    @staticmethod
    def _extract_core_brand(brand_full: str) -> str:
        cleaned = re.sub(
            r"\b(tab|tablet|tablets|cap|capsule|capsules|syp|syrup|inj|injection|susp|suspension|drops|cream|gel|duo|plus|ds|sr|er|dt|md|forte|cv|ls|dx|m)\b",
            " ",
            brand_full.lower(),
        )
        cleaned = re.sub(r"\d+(?:\.\d+)?\s*(?:mg|g|mcg|ml|iu|%)", " ", cleaned)
        cleaned = re.sub(r"[^a-z\s-]", " ", cleaned)
        tokens = [t for t in cleaned.split() if len(t) >= 3]
        return tokens[0] if tokens else brand_full.lower().strip()

    def build_and_save_faiss_index(self):
        """Encodes all unique generic chemical salt compositions using BioBERT and saves models/salt_faiss.index."""
        print("[Phase 3] Building BioBERT FAISS index over unique chemical salts...")
        self.unique_salts = sorted(list({s for s in self.df["clean_salt"] if len(s) > 1}))
        embeddings = self.embedder.encode(
            self.unique_salts, batch_size=128, show_progress_bar=True, normalize_embeddings=True
        )
        embeddings = np.asarray(embeddings, dtype="float32")
        dim = embeddings.shape[1]

        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.unique_salts, f, indent=2)

        self.faiss_index = index
        print(f"  -> Saved FAISS index ({index.ntotal} unique salts, dim={dim}) to {self.index_path}")

    def parse_prescription_line(self, raw_line: str) -> Dict[str, str]:
        """
        Extracts structured medicine fields from noisy OCR text:
        - dosage_form (Tab/Cap/Syp/Inj/etc.)
        - brand_query (cleaned drug name)
        - strength (e.g., 500mg, 625mg)
        - frequency (e.g., 1-0-1, BD, TDS, SOS, OD, HS, PC, AC)
        """
        text = raw_line.strip()

        # 1. Dosage form
        form_match = re.search(
            r"\b(tab(?:let)?s?|cap(?:sule)?s?|syp|syrup|inj(?:ection)?|susp(?:ension)?|drops?|oint(?:ment)?|cream|gel)\b\.?",
            text,
            flags=re.IGNORECASE,
        )
        dosage_form = form_match.group(1).title() if form_match else "Tab"

        # 2. Frequency / timing codes
        freq_matches = re.findall(
            r"\b(\d-\d-\d|\d-\d-\d-\d|od|bd|b\.d\.|tds|t\.d\.s\.|qid|sos|hs|stat|pc|ac)\b",
            text,
            flags=re.IGNORECASE,
        )
        frequency = " ".join([f.upper().replace(".", "") for f in freq_matches]) if freq_matches else "As directed"

        # 3. Strength (explicit unit like 500mg or standalone strength number like Augmentin 625)
        strength_match = re.search(
            r"(\d+(?:\.\d+)?\s*(?:mg|g|mcg|ml|iu|%)(?:\s*\+\s*\d+(?:\.\d+)?\s*(?:mg|g|mcg|ml|iu|%))?)",
            text,
            flags=re.IGNORECASE,
        )
        if strength_match:
            strength = re.sub(r"\s+", "", strength_match.group(1).lower())
        else:
            num_match = re.search(r"\b(\d{2,4})\b", text)
            strength = f"{num_match.group(1)}mg" if num_match else ""

        # 4. Isolate brand/salt name by stripping dosage form, strength, frequency, and duration tokens
        clean_name = text
        if form_match:
            clean_name = re.sub(re.escape(form_match.group(0)), " ", clean_name, flags=re.IGNORECASE)
        if strength_match:
            clean_name = re.sub(re.escape(strength_match.group(0)), " ", clean_name, flags=re.IGNORECASE)
        clean_name = re.sub(
            r"\b(\d-\d-\d|\d-\d-\d-\d|od|bd|b\.d\.|tds|t\.d\.s\.|qid|sos|hs|stat|pc|ac|x\s*\d+\s*d(?:ays?)?|\d+\s*days?)\b",
            " ",
            clean_name,
            flags=re.IGNORECASE,
        )
        clean_name = re.sub(r"\b\d{2,4}\b", " ", clean_name)
        clean_name = re.sub(r"[^a-zA-Z0-9\s+-]", " ", clean_name)
        clean_name = re.sub(r"\s+", " ", clean_name).strip()

        return {
            "raw_text": raw_line,
            "dosage_form": dosage_form,
            "brand_query": clean_name,
            "strength": strength,
            "frequency": frequency,
        }

    def resolve_medicine(self, raw_line: str, fuzzy_threshold: int = 72) -> Dict:
        """
        Full Layer 2 resolution pipeline:
        1. Parse entities (Form, Brand, Strength, Frequency)
        2. RapidFuzz brand spelling recovery against catalog brands
        3. BioBERT FAISS fallback semantic salt matching if brand fuzzy score is low
        4. Exact-salt + exact-strength lookup & MRP savings calculation
        """
        parsed = self.parse_prescription_line(raw_line)
        query = parsed["brand_query"].lower().strip()
        req_strength = parsed["strength"]

        if not query:
            return {**parsed, "matched": False, "reason": "No recognizable medicine name extracted"}

        # Step A: RapidFuzz brand recovery (e.g. 'augmntn' -> 'augmentin')
        best_fuzzy = process.extractOne(query, self.unique_brand_cores, scorer=fuzz.QRatio)
        matched_salt = ""
        matched_brand_display = parsed["brand_query"].title()
        branded_mrp = 0.0
        match_method = "Unmatched"
        match_score = 0.0

        if best_fuzzy and best_fuzzy[1] >= fuzzy_threshold:
            core_hit, score, _ = best_fuzzy
            match_score = round(float(score), 2)
            match_method = f"RapidFuzz Brand ({match_score}%)"

            candidates = self.df[self.df["brand_core"] == core_hit].copy()
            # Prefer exact strength match and simpler salt composition first
            candidates["salt_len"] = candidates["clean_salt"].str.len()
            candidates = candidates.sort_values("salt_len", ascending=True)
            if req_strength:
                exact_str_cands = candidates[candidates["strength"].str.contains(re.escape(req_strength), na=False)]
                if not exact_str_cands.empty:
                    candidates = exact_str_cands

            top_brand_row = candidates.iloc[0]
            matched_salt = str(top_brand_row["clean_salt"])
            matched_brand_display = str(top_brand_row["brand_name"])
            branded_mrp = float(top_brand_row["branded_mrp"])
            if not req_strength:
                req_strength = str(top_brand_row["strength"])
        else:
            # Step B: Direct BioBERT FAISS semantic salt search (handles handwritten generic salt names like 'Aceta' / 'Paracetamol')
            q_vec = self.embedder.encode([query], normalize_embeddings=True)
            q_vec = np.asarray(q_vec, dtype="float32")
            scores, indices = self.faiss_index.search(q_vec, k=1)
            sim_score = float(scores[0][0])
            hit_idx = int(indices[0][0])
            if sim_score >= 0.65 and hit_idx >= 0:
                matched_salt = self.unique_salts[hit_idx]
                match_score = round(sim_score * 100, 2)
                match_method = f"BioBERT FAISS Salt ({match_score}%)"

        if not matched_salt:
            return {**parsed, "matched": False, "reason": "No confident salt match found in catalog"}

        # Step C: Exact-Salt + Exact-Strength Generic Lookup
        exact_key = (matched_salt, req_strength)
        generic_info = self.salt_strength_groups.get(exact_key)

        if not generic_info:
            # Find same salt with matching primary strength token or fallback to closest available strength of the EXACT same salt
            same_salt_keys = [k for k in self.salt_strength_groups.keys() if k[0] == matched_salt]
            if req_strength:
                partial_matches = [k for k in same_salt_keys if req_strength in k[1] or k[1] in req_strength]
                chosen_key = partial_matches[0] if partial_matches else (same_salt_keys[0] if same_salt_keys else None)
            else:
                chosen_key = same_salt_keys[0] if same_salt_keys else None

            if chosen_key:
                generic_info = self.salt_strength_groups[chosen_key]

        if not generic_info:
            return {**parsed, "matched": False, "clean_salt": matched_salt, "reason": "Salt found, no generic pricing entry"}

        if branded_mrp <= 0:
            branded_mrp = generic_info["typical_branded_mrp"]

        generic_mrp = generic_info["generic_mrp"]
        savings_rs = round(max(0.0, branded_mrp - generic_mrp), 2)
        savings_pct = round((savings_rs / branded_mrp) * 100, 1) if branded_mrp > 0 else 0.0

        return {
            "matched": True,
            "raw_text": raw_line,
            "dosage_form": parsed["dosage_form"],
            "brand_name": matched_brand_display,
            "clean_salt": generic_info["clean_salt"],
            "strength": generic_info["strength"],
            "frequency": parsed["frequency"],
            "generic_name": generic_info["generic_name"],
            "branded_mrp": round(branded_mrp, 2),
            "generic_mrp": round(generic_mrp, 2),
            "savings_rs": savings_rs,
            "savings_pct": savings_pct,
            "match_method": match_method,
            "price_source": generic_info["price_source"],
        }


if __name__ == "__main__":
    matcher = BrandToGenericMatcher()
    test_lines = [
        "Tab Augmntn 625 BD x 5 days",
        "Tab Azithral 500mg OD",
        "Aceta 500mg 1-0-1 SOS",
    ]
    for line in test_lines:
        print("\nINPUT:", line)
        print(json.dumps(matcher.resolve_medicine(line), indent=2))