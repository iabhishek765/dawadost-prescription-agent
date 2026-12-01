import json
import os
import re
from typing import Dict, List, Optional
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

DDI_PATH = os.path.join("data", "ddi_interactions.csv")


class DosageItem(BaseModel):
    medicine_name: str = Field(description="Brand or generic medicine name")
    active_salt: str = Field(description="Active chemical composition")
    morning: str = Field(description="Dose to take in the morning (e.g., '1 Tablet' or 'None')")
    afternoon: str = Field(description="Dose to take in the afternoon")
    night: str = Field(description="Dose to take at night")
    food_instruction: str = Field(description="Before food (AC), After food (PC), or With/Without food")
    precaution: str = Field(description="Short, patient-friendly clinical safety tip")


class ClinicalScheduleResponse(BaseModel):
    schedule: List[DosageItem]
    general_advice: str = Field(description="Brief overall patient counseling summary")

class MedicineUseInfo(BaseModel):
    medicine_name: str = Field(description="Brand or generic name")
    active_salt: str = Field(description="Active chemical salt composition")
    drug_class: str = Field(description="Therapeutic category, e.g., Broad-Spectrum Antibiotic, Analgesic/Antipyretic")
    what_it_treats: str = Field(description="Plain-language explanation of conditions/symptoms this medicine treats or cures")
    how_it_works: str = Field(description="One simple sentence explaining how the active salt works in the body")


class MedicineUsesListResponse(BaseModel):
    medicines_info: List[MedicineUseInfo]

class ClinicalSafetyAgent:
    def __init__(self, ddi_path: str = DDI_PATH):
        if not os.path.exists(ddi_path):
            raise FileNotFoundError(f"DDI table not found at {ddi_path}. Run Phase 1 prepare_datasets.py first.")

        df_ddi = pd.read_csv(ddi_path)
        self.ddi_lookup: Dict[tuple, str] = {}
        for _, row in df_ddi.iterrows():
            a = str(row["drug_a"]).lower().strip()
            b = str(row["drug_b"]).lower().strip()
            lvl = str(row["severity"]).strip()
            if a and b:
                self.ddi_lookup[(a, b)] = lvl
                self.ddi_lookup[(b, a)] = lvl

        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()

    def _split_individual_salts(self, salt_entries: List[str]) -> List[str]:
        """Splits combination compositions like 'amoxicillin + clavulanic acid' into individual active molecules."""
        molecules = []
        for entry in salt_entries:
            if not entry:
                continue
            for part in re.split(r"\+|&|,", str(entry).lower()):
                clean = part.strip()
                if clean and clean not in molecules:
                    molecules.append(clean)
        return molecules

    def check_drug_interactions(self, salt_list: List[str]) -> List[Dict[str, str]]:
        """
        Grounded DDI Checker: queries data/ddi_interactions.csv across all pairwise combinations
        of prescribed + ongoing patient medications.
        """
        molecules = self._split_individual_salts(salt_list)
        alerts = []
        seen_pairs = set()

        for i in range(len(molecules)):
            for j in range(i + 1, len(molecules)):
                d1, d2 = molecules[i], molecules[j]
                pair_key = tuple(sorted([d1, d2]))
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                severity = self.ddi_lookup.get((d1, d2))
                if severity and severity.lower() != "unknown":
                    sev_norm = "High" if severity.lower() == "major" else (
                        "Moderate" if severity.lower() == "moderate" else "Minor"
                    )
                    alerts.append({
                        "drug_a": d1.title(),
                        "drug_b": d2.title(),
                        "raw_level": severity,
                        "severity": sev_norm,
                        "recommendation": (
                            f"Verified {severity} interaction between {d1.title()} and {d2.title()} in DDInter database. "
                            "Consult your physician or pharmacist before co-administering."
                        ),
                    })

        # Sort High severity alerts first
        priority = {"High": 0, "Moderate": 1, "Minor": 2}
        alerts.sort(key=lambda x: priority.get(x["severity"], 3))
        return alerts

    def _fallback_dosage_translator(self, medicines: List[Dict]) -> Dict:
        """Deterministic medical abbreviation decoder when GEMINI_API_KEY is absent or offline."""
        items = []
        for m in medicines:
            freq = str(m.get("frequency", "")).upper()
            morn, aft, night = "As directed", "None", "None"
            food = "After food (PC)" if "PC" in freq else ("Before food (AC)" if "AC" in freq else "After meals (unless advised otherwise)")

            if "1-0-1" in freq or "BD" in freq:
                morn, aft, night = "1 Dose", "None", "1 Dose"
            elif "1-1-1" in freq or "TDS" in freq:
                morn, aft, night = "1 Dose", "1 Dose", "1 Dose"
            elif "1-0-0" in freq or "OD" in freq:
                morn, aft, night = "1 Dose", "None", "None"
            elif "0-0-1" in freq or "HS" in freq:
                morn, aft, night = "None", "None", "1 Dose (Bedtime)"
            elif "SOS" in freq:
                morn, aft, night = "Only when needed (SOS)", "Only when needed (SOS)", "Only when needed (SOS)"

            items.append({
                "medicine_name": m.get("brand_name") or m.get("raw_text", "Medicine"),
                "active_salt": m.get("clean_salt", "Unknown"),
                "morning": morn,
                "afternoon": aft,
                "night": night,
                "food_instruction": food,
                "precaution": "Complete the full prescribed course; do not double doses.",
            })

        return {
            "schedule": items,
            "general_advice": "Follow your doctor's exact timing instructions and confirm generic substitution with a licensed pharmacist.",
        }

    def explain_dosage_schedule(self, medicines: List[Dict]) -> Dict:
        """
        Translates Latin prescription codes (OD, BD, TDS, HS, PC, AC, SOS) into a plain-language
        Morning/Afternoon/Night schedule using Gemini structured Pydantic output.
        """
        if not medicines:
            return {"schedule": [], "general_advice": "No medicines provided."}

        if not self.gemini_api_key or self.gemini_api_key == "your_gemini_api_key_here":
            return self._fallback_dosage_translator(medicines)

        try:
            from google import genai
            client = genai.Client(api_key=self.gemini_api_key)
            prompt = (
                "You are a clinical pharmacist assistant. Translate the following extracted prescription "
                "medicines and Latin frequency codes (OD=once daily, BD=twice daily, TDS=three times daily, "
                "HS=at bedtime, PC=after food, AC=before food, SOS=as needed) into a clear, patient-friendly "
                "Morning / Afternoon / Night schedule with food instructions and a concise safety precaution.\n\n"
                f"Medicines JSON:\n{json.dumps(medicines, indent=2)}"
            )

            last_err = None
            for model_id in ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]:
                try:
                    response = client.models.generate_content(
                        model=model_id,
                        contents=prompt,
                        config={
                            "response_mime_type": "application/json",
                            "response_schema": ClinicalScheduleResponse,
                            "temperature": 0.1,
                        },
                    )
                    return json.loads(response.text)
                except Exception as inner_e:
                    last_err = inner_e
                    continue

            raise last_err
        except Exception as e:
            fallback = self._fallback_dosage_translator(medicines)
            fallback["general_advice"] += f" (Offline rule engine active: {str(e)[:60]})"
            return fallback

    def answer_prescription_question(
            self,
            user_question: str,
            medicines: List[Dict],
            ddi_alerts: List[Dict],
            chat_history: Optional[List[Dict[str, str]]] = None,
        ) -> str:
            """
            Prescription-Grounded Patient Q&A Assistant:
            Answers questions strictly using the scanned medicines JSON and verified DDI alerts.
            Refuses to diagnose or prescribe new drugs for unrelated symptoms.
            """
            if not user_question or not user_question.strip():
                return "Please enter a question about your scanned prescription."

            if not medicines:
                return "Please upload or select a prescription first so I can answer questions about your prescribed medicines."

            if not self.gemini_api_key or self.gemini_api_key == "your_gemini_api_key_here":
                return (
                    "Gemini API key not configured. Please check the Dosage Schedule & Safety Alerts tab "
                    "or consult your pharmacist directly."
                )

            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=self.gemini_api_key)

                system_instruction = (
                    "You are a grounded clinical pharmacist assistant embedded inside a Prescription-to-Generic "
                    "Medicine application. Answer the patient's question STRICTLY based on the provided Scanned "
                    "Prescription Medicines and Verified Drug-Drug Interaction (DDI) Alerts.\n"
                    "Rules:\n"
                    "1. Only discuss the medicines listed in the scanned prescription context (timing, food/drink "
                    "interactions like milk/coffee, missed dose steps, purpose of active chemical salts, or verified DDI warnings).\n"
                    "2. NEVER diagnose new medical conditions or prescribe/recommend new prescription drugs for new symptoms. "
                    "If the user describes new symptoms, politely advise consulting a licensed physician.\n"
                    "3. Keep answers clear, empathetic, concise (3-5 sentences), and remind the user to confirm changes with their doctor or pharmacist."
                )

                history_text = ""
                if chat_history:
                    recent = chat_history[-4:]
                    history_text = "\nRecent Conversation:\n" + "\n".join(
                        [f"{m['role'].title()}: {m['content']}" for m in recent]
                    )

                prompt = (
                    f"Scanned Prescription Medicines:\n{json.dumps(medicines, indent=2)}\n\n"
                    f"Verified DDI Alerts:\n{json.dumps(ddi_alerts, indent=2)}\n"
                    f"{history_text}\n\n"
                    f"Patient Question: {user_question.strip()}"
                )

                for model_id in ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]:
                    try:
                        response = client.models.generate_content(
                            model=model_id,
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                system_instruction=system_instruction,
                                temperature=0.2,
                            ),
                        )
                        return response.text.strip()
                    except Exception:
                        continue

                return "Unable to reach the clinical assistant right now. Please refer to your dosage schedule above or consult a pharmacist."
            except Exception as e:
                return f"Clinical assistant temporarily unavailable ({str(e)[:60]}). Please consult a licensed pharmacist."

    def explain_medicine_uses(self, medicines: List[Dict]) -> List[Dict]:
        """
        Generates a plain-language clinical summary for each resolved medicine explaining
        its therapeutic class, what conditions/symptoms it treats, and how it works.
        """
        if not medicines:
            return []

        if not self.gemini_api_key or self.gemini_api_key == "your_gemini_api_key_here":
            return [
                {
                    "medicine_name": m.get("brand_name") or m.get("raw_text", "Medicine"),
                    "active_salt": m.get("clean_salt", "Unknown"),
                    "drug_class": "Verified Pharmaceutical",
                    "what_it_treats": f"Contains {m.get('clean_salt', 'active ingredient')}. Consult your pharmacist or doctor for specific indication details.",
                    "how_it_works": "Acts on targeted physiological pathways as prescribed by your physician.",
                }
                for m in medicines
            ]

        try:
            from google import genai
            client = genai.Client(api_key=self.gemini_api_key)
            compact_meds = [
                {
                    "medicine_name": m.get("brand_name") or m.get("raw_text", ""),
                    "active_salt": m.get("clean_salt", ""),
                    "strength": m.get("strength", ""),
                }
                for m in medicines
            ]
            prompt = (
                "You are a clinical pharmacist educator. For each medicine below, explain clearly in simple, "
                "patient-friendly English: (1) its therapeutic drug class, (2) what conditions or symptoms it "
                "treats/cures, and (3) one short sentence on how it works.\n\n"
                f"Medicines:\n{json.dumps(compact_meds, indent=2)}"
            )

            for model_id in ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]:
                try:
                    response = client.models.generate_content(
                        model=model_id,
                        contents=prompt,
                        config={
                            "response_mime_type": "application/json",
                            "response_schema": MedicineUsesListResponse,
                            "temperature": 0.1,
                        },
                    )
                    data = json.loads(response.text)
                    return data.get("medicines_info", [])
                except Exception:
                    continue

            return []
        except Exception:
            return []

if __name__ == "__main__":
    agent = ClinicalSafetyAgent()
    sample_salts = ["warfarin", "aspirin", "amoxicillin + clavulanic acid"]
    print("DDI ALERTS:", json.dumps(agent.check_drug_interactions(sample_salts), indent=2))
    sample_meds = [{"brand_name": "Augmentin 625 Duo", "clean_salt": "amoxicillin + clavulanic acid", "frequency": "BD PC"}]
    print("SCHEDULE:", json.dumps(agent.explain_dosage_schedule(sample_meds), indent=2))