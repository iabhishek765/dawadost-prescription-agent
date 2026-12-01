<div align="center">
  <img src="assets/dawadost_logo.png" alt="DawaDost Logo" width="260" />

  # DawaDost™ — Your Smart Prescription Companion
  **Explainable Handwriting OCR • Exact-Salt Generic Savings • Grounded Clinical Safety & Patient Q&A**

  [![Python 3.12](https://img.shields.io/badge/Python-3.12-0D7A67?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
  [![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-0B253A?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
  [![PyTorch & TrOCR](https://img.shields.io/badge/Vision-ViT_TrOCR_+_XAI-0D7A67?style=for-the-badge&logo=pytorch&logoColor=white)](https://huggingface.co/)
  [![BioBERT + FAISS](https://img.shields.io/badge/Retrieval-BioBERT_+_FAISS-0B253A?style=for-the-badge)](https://github.com/facebookresearch/faiss)
  [![DDInter Safety](https://img.shields.io/badge/Clinical_Safety-160K_DDInter_Pairs-0D7A67?style=for-the-badge)](#)
</div>

---

## 🗺️ Overview

**DawaDost™** is an end-to-end multimodal clinical decision-support assistant built for the Indian pharmaceutical market. It decodes handwritten doctor prescriptions using a fine-tuned **Vision Transformer (TrOCR)** with **Cross-Attention Explainability (XAI)**, resolves noisy brand names to exact active chemical salts via a **Hybrid RapidFuzz + BioBERT/FAISS** engine, compares branded vs. generic MRPs, and provides plain-language medicine clinical guides, grounded drug-interaction alerts, dosage schedules, and prescription-grounded patient Q&A.

## 🎯 Project Goals

**DawaDost™** was designed around four core objectives for the Indian healthcare and pharmaceutical ecosystem:

1. **Legibility & Explainability:** Decode cursive handwritten prescriptions using a fine-tuned Vision Transformer (**TrOCR**) paired with cross-attention pen-stroke heatmaps and `<80%` Human-in-the-Loop verification flags.
2. **Affordability:** Resolve noisy brand names to identical active chemical salts and milligram strengths across **246,063** Indian pharmaceutical records to surface exact-salt generic equivalents (`70%–92%` typical cost reduction).
3. **Clinical Safety:** Eliminate ungrounded LLM medical hallucinations by checking pairwise drug interactions deterministically against a **160,235-pair DDInter** interaction database.
4. **Patient Empowerment:** Translate Latin dosage abbreviations (`OD`, `BD`, `TDS`, `PC`, `AC`, `SOS`) into plain-language Morning/Afternoon/Night schedules, therapeutic guides, and grounded patient Q&A.

---

## ✨ Key Features

- **🔍 Tab 1 — Vision & XAI Inspection:** Isolates handwritten prescription rows via Horizontal Ink Projection Profiling and decodes them with fine-tuned `microsoft/trocr-base-handwritten`, displaying token confidence badges and ViT cross-attention heatmaps.
- **💊 Tab 2 — Medicine Clinical Guide & Grounded Patient Q&A:** Explains each medicine's therapeutic class, conditions treated, and mechanism of action alongside a strictly grounded Q&A assistant restricted to the scanned prescription context.
- **💰 Tab 3 — Exact-Salt Generic Alternatives & Savings:** Computes branded vs. generic MRP comparisons and total prescription savings using a **Hybrid RapidFuzz + BioBERT/FAISS** semantic salt matcher.
- **🛡️ Tab 4 — Dosage Schedule & Safety Alerts:** Runs deterministic pairwise DDI checks (`High`, `Moderate`, `Minor`) and generates a structured daily medication timetable.

---

## 📊 Quantitative Evaluation Results

Evaluated on unseen handwritten test images, noisy OCR queries, and clinical drug-interaction test pairs (`reports/evaluation_metrics.csv`):

| System Component | Evaluation Split | Precision / Accuracy | Recall / Error Rate | Key Improvement |
| :--- | :--- | :---: | :---: | :--- |
| **OCR Baseline (Custom CRNN + CTC)** | Unseen Handwritten Test Set | `4.05%` Word Acc | `49.78%` CER / `95.95%` WER | Struggles with cursive medical ligatures |
| **OCR Production (Fine-Tuned ViT TrOCR)** | Unseen Handwritten Test Set | **`96.58%` Word Acc** | **`2.55%` CER / `3.42%` WER** | **94.88% CER reduction** over baseline |
| **Naive Exact String Matcher** | 15 Noisy OCR & Negative Queries | `100.0%` Precision | `0.0%` Recall | Fails on minor OCR character typos |
| **Hybrid RapidFuzz + BioBERT FAISS** | 15 Noisy OCR & Negative Queries | **`100.0%` Precision** | **`100.0%` Recall (`F1: 100.0%`)** | Recovers noisy spellings & rejects non-Rx lines |
| **Grounded DDInter Safety Checker** | 8 Clinical Drug-Pair Test Cases | **`100.0%` Precision** | **`80.0%` Recall (`F1: 88.9%`)** | Deterministic lookup across 160,235 pairs |
| **End-to-End Inference Pipeline** | 30 Unseen Test Images (CPU) | `100.0%` Auto-Verified | `~4.1 s` / image | Runs on CPU with XAI heatmap generation |

---

## 🛡️ Important ML Design Considerations

- **Zero Hallucination Safety Guardrail:** Large Language Models are never trusted to guess drug interactions or invent prescriptions. All DDI alerts are verified via exact lookup against `data/ddi_interactions.csv` (160,235 pairs), and patient Q&A is strictly bounded to the verified medicines on the uploaded sheet.
- **Human-in-the-Loop Confidence Gate:** Any OCR line scoring below `80%` token probability is highlighted for quick user confirmation before downstream generic pricing or safety checks execute.
- **Separation of Experimentation & Production:** Model training and CER/WER benchmarking reside inside `notebooks/`, while `src/` contains modular, stateless inference engines consumed by `app.py`.

---

## 🧪 Development & Experiments

The `notebooks/` directory documents the iterative modeling workflow:

- `01_baseline_crnn.ipynb` — Custom CNN + BiLSTM + CTC baseline training and Character/Word Error Rate evaluation.
- `02_finetune_trocr.ipynb` — Fine-tuning `microsoft/trocr-base-handwritten` on handwritten prescription crops and comparative benchmarking.

---

## 📁 Repository Structure

```text
dawadost-prescription-agent/
├── .streamlit/config.toml        # Clinical teal & mint UI theme configuration
├── assets/dawadost_logo.png      # Custom DawaDost™ brand emblem
├── data/
│   ├── ddi_interactions.csv      # 160,235-pair DDInter clinical interaction table
│   └── medicines_catalog.csv     # 246,063-entry Indian branded & generic salt catalog
├── models/
│   ├── trocr_prescription_ft/    # Fine-tuned ViT TrOCR weights & tokenizer
│   ├── salt_faiss.index          # BioBERT dense vector index for semantic salt matching
│   └── salt_faiss_meta.json      # FAISS metadata mapping
├── notebooks/
│   ├── 01_baseline_crnn.ipynb    # Baseline CRNN + CTC training & evaluation
│   └── 02_finetune_trocr.ipynb   # TrOCR fine-tuning & benchmarking
├── reports/
│   └── evaluation_metrics.csv    # Automated benchmark output table
├── src/
│   ├── __init__.py               # Package initialization
│   ├── prepare_datasets.py       # Dataset cleaning & FAISS index builder
│   ├── ocr_engine.py             # Horizontal ink projection + ViT TrOCR + XAI heatmaps
│   ├── generic_matcher.py        # Hybrid RapidFuzz + BioBERT/FAISS salt resolver
│   ├── clinical_agent.py         # DDInter safety checker, dosage schedule & grounded Q&A
│   └── run_benchmarks.py         # End-to-end precision, recall, F1 & latency suite
├── app.py                        # 4-Tab DawaDost™ Streamlit web application
└── requirements.txt              # Python dependencies
```

---

## ⚙️ Local Setup & Execution

1. **Clone the repository:**
   ```bash
   git clone https://github.com/iabhishek765/dawadost-prescription-agent.git
   cd dawadost-prescription-agent
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure your Gemini API key:**
   Create a `.env` file in the root directory:
   ```env
   GEMINI_API_KEY=your_google_gemini_api_key
   ```

4. **Launch DawaDost™:**
   ```bash
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser.

---

## 🔮 Future Improvements

- Adding same-class therapeutic duplication detection (e.g., flagging co-prescribed NSAIDs alongside metabolic DDI checks).
- Expanding fine-tuned TrOCR vocabulary coverage across multi-state Indian regional brand formularies.

---

## 📚 What I Learned

Building **DawaDost™** involved working across multiple areas of applied AI and software engineering:

- Fine-tuning Vision-Encoder-Decoder Transformers (`TrOCR`) for domain-specific medical handwriting recognition
- Extracting decoder cross-attention maps for visual explainability (XAI)
- Combining lexical fuzzy matching (`RapidFuzz`) with dense biomedical embeddings (`BioBERT` + `FAISS`)
- Designing deterministic clinical safety guardrails around LLM-powered patient Q&A
- Separating notebook experimentation from production inference pipelines in Python and Streamlit

---

## 👨‍💻 Author

**Abhishek Singh**  
B.Tech Computer Science Engineering (AI & ML)

- GitHub: [@iabhishek765](https://github.com/iabhishek765)
- Project: [DawaDost™ — Smart Prescription Companion](https://github.com/iabhishek765/dawadost-prescription-agent)

---

## ⭐ If you find this project interesting

Feel free to explore the repository, review the implementation, and share feedback.

> **Medical Disclaimer:** DawaDost™ is an educational AI decision-support prototype created to improve prescription readability and generic price transparency. Always consult a licensed physician or registered pharmacist before substituting any prescribed medication.