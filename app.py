import base64
import os
import pandas as pd
import streamlit as st
from PIL import Image

from src.ocr_engine import ExplainablePrescriptionOCR
from src.generic_matcher import BrandToGenericMatcher
from src.clinical_agent import ClinicalSafetyAgent

LOGO_PATH = os.path.join("assets", "dawadost_logo.png")

st.set_page_config(
    page_title="DawaDost™ — Your Smart Prescription Companion",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_logo_html(width_px: int = 215) -> str:
    """Renders the complete, unclipped landscape DawaDost logo or a crisp SVG fallback."""
    if os.path.exists(LOGO_PATH):
        with open(LOGO_PATH, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return (
            f'<div style="flex-shrink:0; display:flex; align-items:center; justify-content:center; '
            f'background:#071824; padding:4px; border-radius:14px; '
            f'border:1.5px solid rgba(94, 234, 212, 0.50); '
            f'box-shadow:0 6px 20px rgba(0, 0, 0, 0.35);">'
            f'<img src="data:image/png;base64,{b64}" '
            f'style="width:{width_px}px; height:auto; max-height:none; object-fit:contain; '
            f'display:block; border-radius:10px;" />'
            f'</div>'
        )
    return """
    <div style="display:flex;align-items:center;gap:12px;flex-shrink:0;">
      <div style="background:linear-gradient(135deg,#00B4D8,#0D9488);width:48px;height:48px;border-radius:12px;
                  display:flex;align-items:center;justify-content:center;color:white;font-weight:800;font-size:24px;">D+</div>
      <div>
        <div style="color:#FFFFFF;font-size:22px;font-weight:800;">DawaDost<sup style="font-size:11px;">TM</sup></div>
        <div style="color:#8CE0D4;font-size:10px;letter-spacing:1.4px;text-transform:uppercase;">Your Smart Prescription Companion</div>
      </div>
    </div>
    """


def inject_custom_css():
    st.markdown(
        """
        <style>
        /* Keyframes for Subtle Clinical Background & Card Motion */
        @keyframes medicalGridDrift {
            0%   { background-position: 0px 0px, 0% 50%; }
            50%  { background-position: 60px 60px, 100% 50%; }
            100% { background-position: 120px 120px, 0% 50%; }
        }
        @keyframes fadeSlideUp {
            from { opacity: 0; transform: translateY(8px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        @keyframes heroGlow {
            0%   { background-position: 0% 50%; }
            50%  { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        @keyframes pillPulse {
            0%, 100% { box-shadow: 0 0 0 0 rgba(94, 234, 212, 0.28); }
            50%      { box-shadow: 0 0 0 5px rgba(94, 234, 212, 0); }
        }

        /* Animated Clinical Cross + Teal Radial Ambient Background */
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background-color: #E3EFEF !important;
            background-image:
                url("data:image/svg+xml,%3Csvg width='120' height='120' viewBox='0 0 120 120' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' stroke='%230D7A67' stroke-opacity='0.075' stroke-width='1.5'%3E%3Cpath d='M58 22h4v12h12v4H62v12h-4V38H46v-4h12V22z'/%3E%3Ccircle cx='20' cy='88' r='5'/%3E%3Ccircle cx='100' cy='88' r='4'/%3E%3Cpath d='M25 88h70' stroke-dasharray='3 5'/%3E%3C/g%3E%3C/svg%3E"),
                radial-gradient(circle at 12% 15%, #CBE7E4 0%, #E4F1F1 45%, #D8EAEA 100%) !important;
            background-size: 120px 120px, 160% 160% !important;
            animation: medicalGridDrift 28s linear infinite !important;
            color: #102A38;
        }
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDeployButton"],
        .stDeployButton {
            display: none !important;
            visibility: hidden !important;
        }
        .block-container {
            padding-top: 1.4rem !important;
            padding-bottom: 2.2rem !important;
            max-width: 1380px;
        }

        /* Frosted Clinical Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #D6E8E8 0%, #E2EFEF 100%) !important;
            border-right: 1px solid #BFD6D6;
        }
        section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
            color: #0B253A !important;
            font-size: 0.95rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }

        /* DawaDost Top Hero Banner */
        .dd-hero {
            background: linear-gradient(125deg, #071926 0%, #0C3542 48%, #0D6E6E 88%, #094957 100%);
            background-size: 200% 200%;
            animation: heroGlow 14s ease infinite, fadeSlideUp 0.45s ease-out;
            border: 1px solid rgba(94, 234, 212, 0.32);
            border-radius: 16px;
            padding: 18px 26px;
            margin-bottom: 18px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 18px;
            box-shadow: 0 8px 24px rgba(7, 25, 38, 0.16);
        }
        .dd-hero-left {
            display: flex;
            align-items: center;
            gap: 20px;
            flex: 1 1 520px;
            min-width: 0;
        }
        .dd-hero-title {
            color: #FFFFFF !important;
            font-size: 1.60rem !important;
            font-weight: 800 !important;
            margin: 0 !important;
            line-height: 1.25 !important;
            letter-spacing: -0.02em;
            text-shadow: 0 2px 10px rgba(0, 0, 0, 0.25);
        }
        .dd-hero-brand {
            color: #5EEAD4 !important;
        }
        .dd-hero-sub {
            color: #D2F3EE !important;
            font-size: 0.90rem !important;
            margin: 6px 0 0 0 !important;
            line-height: 1.45 !important;
        }
        .dd-pill-row {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }
        .dd-pill {
            background: rgba(255, 255, 255, 0.13);
            border: 1px solid rgba(94, 234, 212, 0.42);
            color: #F0FDFA !important;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            animation: pillPulse 4s infinite;
        }

        /* Top 4 KPI Metric Cards */
        .dd-kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 14px;
            margin-bottom: 18px;
            animation: fadeSlideUp 0.45s ease-out;
        }
        .dd-kpi-card {
            background: rgba(255, 255, 255, 0.94);
            backdrop-filter: blur(6px);
            border: 1px solid #C6DCDC;
            border-radius: 13px;
            padding: 15px 18px;
            box-shadow: 0 3px 10px rgba(16, 42, 56, 0.05);
            transition: transform 0.22s ease, box-shadow 0.22s ease;
        }
        .dd-kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 18px rgba(13, 122, 103, 0.12);
        }
        .dd-kpi-card.highlight {
            background: linear-gradient(135deg, #0D7A67 0%, #095749 100%);
            border-color: #095749;
            color: #FFFFFF;
        }
        .dd-kpi-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #5C7684;
            margin-bottom: 4px;
        }
        .dd-kpi-card.highlight .dd-kpi-label {
            color: #BCEBE1;
        }
        .dd-kpi-val {
            font-size: 1.65rem;
            font-weight: 800;
            color: #102A38;
            line-height: 1.15;
        }
        .dd-kpi-card.highlight .dd-kpi-val {
            color: #FFFFFF;
        }
        .dd-kpi-sub {
            font-size: 0.78rem;
            color: #6B8492;
            margin-top: 3px;
        }
        .dd-kpi-card.highlight .dd-kpi-sub {
            color: #D2F5EE;
        }

        /* Section Headers & Subtitles */
        .dd-sec-title {
            font-size: 1.12rem;
            font-weight: 750;
            color: #0B253A;
            margin: 0 0 2px 0;
        }
        .dd-sec-desc {
            font-size: 0.84rem;
            color: #466170;
            margin: 0 0 12px 0;
        }

        /* Elevated White Containers on Animated Canvas */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: rgba(255, 255, 255, 0.95) !important;
            backdrop-filter: blur(6px);
            border-color: #C6DCDC !important;
            border-radius: 12px !important;
            box-shadow: 0 3px 10px rgba(16, 42, 56, 0.05);
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }
        [data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: #92C2BA !important;
            box-shadow: 0 6px 16px rgba(13, 122, 103, 0.09);
        }

        /* Confidence & Medicine Indication Cards */
        .dd-badge-ok {
            display: inline-block;
            background: #E6F6F2;
            color: #0B6E5B;
            border: 1px solid #B7E4D8;
            font-size: 0.76rem;
            font-weight: 700;
            padding: 3px 10px;
            border-radius: 999px;
            margin-bottom: 6px;
        }
        .dd-badge-warn {
            display: inline-block;
            background: #FFF6E5;
            color: #9A5B00;
            border: 1px solid #F5D491;
            font-size: 0.76rem;
            font-weight: 700;
            padding: 3px 10px;
            border-radius: 999px;
            margin-bottom: 6px;
        }
        .dd-med-card {
            background: rgba(255, 255, 255, 0.96);
            border: 1px solid #C6DCDC;
            border-left: 4px solid #0D7A67;
            border-radius: 11px;
            padding: 14px 17px;
            margin-bottom: 11px;
            box-shadow: 0 2px 8px rgba(16, 42, 56, 0.04);
            animation: fadeSlideUp 0.4s ease-out;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .dd-med-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(13, 122, 103, 0.10);
        }
        .dd-med-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 6px;
            margin-bottom: 5px;
        }
        .dd-med-name {
            font-weight: 750;
            font-size: 0.98rem;
            color: #0B253A;
        }
        .dd-med-class {
            background: #E6F5F3;
            color: #0B6E5B;
            font-size: 0.74rem;
            font-weight: 600;
            padding: 2px 10px;
            border-radius: 999px;
        }
        .dd-med-salt {
            font-size: 0.80rem;
            color: #4D6877;
            margin-bottom: 7px;
        }
        .dd-med-body {
            font-size: 0.86rem;
            color: #213B49;
            line-height: 1.48;
            margin: 3px 0;
        }

        /* Custom Chat Bubbles inside Ask DawaDost */
        .dd-chat-user {
            background: linear-gradient(135deg, #0D7A67 0%, #0A5F50 100%);
            color: #FFFFFF;
            padding: 10px 14px;
            border-radius: 14px 14px 3px 14px;
            margin: 8px 0 8px 16%;
            font-size: 0.88rem;
            line-height: 1.45;
            animation: fadeSlideUp 0.28s ease-out;
        }
        .dd-chat-bot {
            background: #EFF7F6;
            color: #102A38;
            border: 1px solid #CFE3E0;
            padding: 11px 14px;
            border-radius: 14px 14px 14px 3px;
            margin: 8px 8% 8px 0;
            font-size: 0.88rem;
            line-height: 1.5;
            animation: fadeSlideUp 0.28s ease-out;
        }

        /* Streamlit Tabs Polish */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background-color: rgba(208, 226, 226, 0.85);
            backdrop-filter: blur(6px);
            padding: 6px;
            border-radius: 12px;
            border: 1px solid #BFD4D4;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 9px;
            padding: 8px 16px;
            font-weight: 600;
            color: #2C4856;
            transition: all 0.2s ease;
        }
        .stTabs [aria-selected="true"] {
            background-color: #FFFFFF !important;
            color: #0D7A67 !important;
            box-shadow: 0 2px 8px rgba(16, 42, 56, 0.09);
        }

        /* Medical Disclaimer Footer */
        .dd-disclaimer {
            background: rgba(255, 249, 237, 0.94);
            border: 1px solid #F3DCAB;
            border-radius: 10px;
            padding: 11px 16px;
            font-size: 0.82rem;
            color: #6E4B0E;
            margin-top: 18px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Initializing DawaDost AI Engines (TrOCR Vision, BioBERT Salt Index & Safety Guardrails)...")
def load_ai_engines():
    ocr = ExplainablePrescriptionOCR()
    matcher = BrandToGenericMatcher()
    agent = ClinicalSafetyAgent()
    return ocr, matcher, agent


def main():
    inject_custom_css()

    # --- BRANDED HERO HEADER (Unclipped Full Logo + Crisp Title) ---
    st.markdown(
        f"""
        <div class="dd-hero">
          <div class="dd-hero-left">
            {get_logo_html(width_px=215)}
            <div>
              <div class="dd-hero-title">
                <span class="dd-hero-brand">DawaDost<sup style="font-size:0.55em;">TM</sup></span> &mdash; Your Smart Prescription Companion
              </div>
              <p class="dd-hero-sub">
                Explainable Handwriting Recognition &bull; Exact-Salt Generic Savings &bull; Grounded Clinical Safety &amp; Patient Q&amp;A
              </p>
            </div>
          </div>
          <div class="dd-pill-row">
            <span class="dd-pill">ViT TrOCR + XAI</span>
            <span class="dd-pill">BioBERT + FAISS Catalog</span>
            <span class="dd-pill">DDInter Verified Safety</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        ocr_engine, generic_matcher, clinical_agent = load_ai_engines()
    except Exception as e:
        st.error(f"Initialization Error: {e}")
        st.stop()

    # --- SIDEBAR CONTROLS (Upload Only) ---
    with st.sidebar:
        st.markdown("### Upload Prescription")
        st.caption("Upload a clear photo of your handwritten prescription to decode medicines, compare generic prices, and review safety guidance.")
        uploaded = st.file_uploader("Upload JPG or PNG prescription photo", type=["jpg", "jpeg", "png"])

        st.divider()
        st.markdown(
            """
            <div style="background:rgba(255,255,255,0.85);border:1px solid #C2D9D9;border-radius:10px;padding:12px;font-size:0.80rem;color:#2E4B59;line-height:1.5;">
              <strong>How DawaDost Works</strong><br>
              1. <b>Reads</b> doctor handwriting with pen-stroke heatmaps.<br>
              2. <b>Matches</b> exact chemical salts &amp; strengths to affordable generics.<br>
              3. <b>Explains</b> medicine uses &amp; checks drug interactions.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if uploaded is None:
        st.markdown(
            """
            <div style="background:rgba(255,255,255,0.94);border:1.5px dashed #7FB5AC;border-radius:14px;padding:38px 24px;text-align:center;margin-top:10px;animation:fadeSlideUp 0.45s ease-out;">
              <div style="font-size:1.18rem;font-weight:750;color:#0B253A;margin-bottom:6px;">
                Ready to Decode Your Prescription
              </div>
              <div style="font-size:0.90rem;color:#4D6877;max-width:560px;margin:0 auto;">
                Upload a handwritten prescription image (JPG or PNG) from the left panel to inspect line-by-line handwriting recognition, explore medicine uses &amp; Q&amp;A, and unlock exact-salt generic savings.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.stop()

    selected_image = Image.open(uploaded).convert("RGB")
    image_id = f"upload_{uploaded.name}_{uploaded.size}"

    if st.session_state.get("current_image_id") != image_id:
        with st.spinner("Analyzing handwriting strokes and extracting prescription lines..."):
            st.session_state["ocr_output"] = ocr_engine.process_prescription(selected_image)
            st.session_state["current_image_id"] = image_id
            st.session_state["chat_history"] = []

    ocr_output = st.session_state["ocr_output"]
    lines = ocr_output["lines"]

    # --- 4-TAB MAIN DASHBOARD ---
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 1. Vision & XAI Inspection",
        "💊 2. Medicine Guide & Patient Q&A",
        "💰 3. Generic Alternatives & Savings",
        "🛡️ 4. Dosage Schedule & Safety Alerts",
    ])

    # =========================================================================
    # TAB 1: VISION & XAI INSPECTION (Clean Side-by-Side Image + Line OCR)
    # =========================================================================
    with tab1:
        col_img, col_lines = st.columns([1.02, 1.18], gap="large")

        with col_img:
            st.markdown('<div class="dd-sec-title">Detected Prescription Regions</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="dd-sec-desc">Green boxes indicate high-confidence recognition (&ge;80%); red/amber boxes highlight lines recommended for quick review.</div>',
                unsafe_allow_html=True,
            )
            with st.container(border=True):
                st.image(
                    ocr_output["annotated_image"],
                    use_container_width=True,
                )

        with col_lines:
            st.markdown('<div class="dd-sec-title">Vision &amp; Explainability (Line-by-Line OCR)</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="dd-sec-desc">Inspect how DawaDost read each line. Edit any uncertain text box below to update medicine guides, generic matches, and safety checks instantly.</div>',
                unsafe_allow_html=True,
            )
            show_heatmaps = st.toggle("Show ViT Cross-Attention Pen-Stroke Heatmaps", value=True)

            verified_texts = []
            needs_review_count = 0
            for item in lines:
                lid = item["line_id"]
                conf_pct = item["confidence"] * 100
                needs_check = item["needs_verification"]
                if needs_check:
                    needs_review_count += 1

                with st.container(border=True):
                    c1, c2 = st.columns([1.22, 1])
                    with c1:
                        if needs_check:
                            st.markdown(
                                f'<span class="dd-badge-warn">Line {lid} &bull; {conf_pct:.1f}% Confidence &mdash; Please Verify</span>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                f'<span class="dd-badge-ok">Line {lid} &bull; {conf_pct:.1f}% Confidence &mdash; Verified</span>',
                                unsafe_allow_html=True,
                            )

                        edited_val = st.text_input(
                            f"Recognized Text (Line {lid})",
                            value=item["text"],
                            key=f"ocr_edit_{image_id}_{lid}",
                            label_visibility="collapsed",
                        )
                        verified_texts.append(edited_val)

                    with c2:
                        if show_heatmaps:
                            st.image(
                                item["heatmap_image"],
                                caption="Pen-Stroke Attention Overlay",
                                use_container_width=True,
                            )
                        else:
                            st.image(
                                item["crop_image"],
                                caption="Cropped Line",
                                use_container_width=True,
                            )

    # Resolve verified lines through Layer 2 (BioBERT + FAISS + RapidFuzz)
    resolved_meds = []
    for txt in verified_texts:
        if txt and txt.strip():
            res = generic_matcher.resolve_medicine(txt.strip())
            resolved_meds.append(res)

    # Deduplicate identical resolved medicines
    unique_matched = []
    seen_med_keys = set()
    for m in resolved_meds:
        if m.get("matched"):
            key = (m["brand_name"], m["clean_salt"], m["strength"])
            if key not in seen_med_keys:
                seen_med_keys.add(key)
                unique_matched.append(m)
    matched_meds = unique_matched

    # Run Grounded DDI check across prescribed salts
    all_salts = [m["clean_salt"] for m in matched_meds if m.get("clean_salt")]
    ddi_alerts = clinical_agent.check_drug_interactions(all_salts)

    # =========================================================================
    # TAB 2: MEDICINE CLINICAL GUIDE & GROUNDED PATIENT Q&A (Balanced 2-Column)
    # =========================================================================
    with tab2:
        col_guide, col_qa = st.columns([1.15, 1.05], gap="large")

        with col_guide:
            st.markdown('<div class="dd-sec-title">💊 Medicine Clinical Guide (Uses &amp; How They Work)</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="dd-sec-desc">Plain-language overview of what each identified medicine treats and its mechanism of action.</div>',
                unsafe_allow_html=True,
            )

            if not matched_meds:
                st.info("Verify or edit a medicine name in Tab 1 (for example, `Augmentin 625` or `Amoxicillin 500mg`) to view what it treats.")
            else:
                med_uses = clinical_agent.explain_medicine_uses(matched_meds)
                for info in med_uses:
                    st.markdown(
                        f"""
                        <div class="dd-med-card">
                          <div class="dd-med-header">
                            <span class="dd-med-name">{info['medicine_name']}</span>
                            <span class="dd-med-class">{info['drug_class']}</span>
                          </div>
                          <div class="dd-med-salt">Active Salt: <code>{info['active_salt']}</code></div>
                          <div class="dd-med-body"><strong>What it treats:</strong> {info['what_it_treats']}</div>
                          <div class="dd-med-body"><strong>How it works:</strong> {info['how_it_works']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        with col_qa:
            st.markdown('<div class="dd-sec-title">💬 Ask DawaDost About Your Prescription</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="dd-sec-desc">Grounded strictly in your scanned medicines &mdash; ask about meal timing, caffeine/milk interactions, or missed dose steps.</div>',
                unsafe_allow_html=True,
            )

            chat_box = st.container(border=True)
            with chat_box:
                if not st.session_state.get("chat_history"):
                    st.markdown(
                        f'<div class="dd-chat-bot">Hi, I am <strong>DawaDost</strong>. Ask me anything about the <strong>{len(matched_meds)}</strong> identified medicine(s) on your prescription &mdash; such as meal timing, caffeine/milk interactions, or missed dose steps.</div>',
                        unsafe_allow_html=True,
                    )
                for msg in st.session_state.get("chat_history", []):
                    if msg["role"] == "user":
                        st.markdown(f'<div class="dd-chat-user">{msg["content"]}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="dd-chat-bot">{msg["content"]}</div>', unsafe_allow_html=True)

            with st.form(key=f"qa_form_{image_id}", clear_on_submit=True):
                q_col1, q_col2 = st.columns([4.2, 1])
                with q_col1:
                    user_q = st.text_input(
                        "Ask DawaDost a question",
                        placeholder="e.g., Should I take this after food? What if I miss a dose?",
                        label_visibility="collapsed",
                    )
                with q_col2:
                    submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

            if submitted and user_q.strip():
                st.session_state["chat_history"].append({"role": "user", "content": user_q.strip()})
                with st.spinner("Reviewing your prescription context..."):
                    reply = clinical_agent.answer_prescription_question(
                        user_question=user_q.strip(),
                        medicines=matched_meds,
                        ddi_alerts=ddi_alerts,
                        chat_history=st.session_state["chat_history"][:-1],
                    )
                st.session_state["chat_history"].append({"role": "assistant", "content": reply})
                st.rerun()

    # Compute overall summary metrics for Tab 3 KPI cards
    total_branded = sum(m["branded_mrp"] for m in matched_meds)
    total_generic = sum(m["generic_mrp"] for m in matched_meds)
    total_saved = round(max(0.0, total_branded - total_generic), 2)
    overall_pct = round((total_saved / total_branded) * 100, 1) if total_branded > 0 else 0.0

    # =========================================================================
    # TAB 3: GENERIC ALTERNATIVES & SAVINGS
    # =========================================================================
    with tab3:
        st.markdown(
            f"""
            <div class="dd-kpi-grid">
              <div class="dd-kpi-card highlight">
                <div class="dd-kpi-label">Estimated Savings</div>
                <div class="dd-kpi-val">₹{total_saved:,.2f}</div>
                <div class="dd-kpi-sub">{overall_pct}% less than branded MRP</div>
              </div>
              <div class="dd-kpi-card">
                <div class="dd-kpi-label">Branded Total</div>
                <div class="dd-kpi-val">₹{total_branded:,.2f}</div>
                <div class="dd-kpi-sub">Across {len(matched_meds)} matched medicine(s)</div>
              </div>
              <div class="dd-kpi-card">
                <div class="dd-kpi-label">Generic Total</div>
                <div class="dd-kpi-val">₹{total_generic:,.2f}</div>
                <div class="dd-kpi-sub">Identical active salts &amp; strengths</div>
              </div>
              <div class="dd-kpi-card">
                <div class="dd-kpi-label">Safety &amp; OCR Review</div>
                <div class="dd-kpi-val">{len(ddi_alerts)} Alert(s)</div>
                <div class="dd-kpi-sub">{needs_review_count} OCR line(s) flagged for review</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="dd-sec-title">Exact-Salt Generic Equivalents &amp; Price Comparison</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="dd-sec-desc">Matched on identical active chemical composition and milligram strength from our verified Indian pharmaceutical catalog.</div>',
            unsafe_allow_html=True,
        )

        if not matched_meds:
            st.warning(
                "No catalog matches found for the current text lines. "
                "Edit the recognized text in Tab 1 (for example, `Augmentin 625 BD` or `Aceta 500mg`) to view generic equivalents."
            )
        else:
            table_rows = []
            for m in matched_meds:
                table_rows.append({
                    "Prescribed Brand": m["brand_name"],
                    "Active Chemical Salt": m["clean_salt"],
                    "Strength": m["strength"] or "Standard",
                    "Cheapest Generic Equivalent": m["generic_name"],
                    "Branded MRP": f"₹{m['branded_mrp']:.2f}",
                    "Generic MRP": f"₹{m['generic_mrp']:.2f}",
                    "You Save": f"₹{m['savings_rs']:.2f} ({m['savings_pct']}%)",
                    "Resolution Method": m["match_method"],
                })

            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        unmatched = [m for m in resolved_meds if not m.get("matched")]
        if unmatched:
            with st.expander(f"Unmatched or Non-Medicine Lines ({len(unmatched)})"):
                for u in unmatched:
                    st.write(f"- `{u.get('raw_text', '')}` — {u.get('reason', 'Skipped')}")

    # =========================================================================
    # TAB 4: DOSAGE SCHEDULE & SAFETY ALERTS
    # =========================================================================
    with tab4:
        st.markdown('<div class="dd-sec-title">1. Grounded Drug-Drug Interaction (DDI) Safety Check</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="dd-sec-desc">Cross-checked pairwise across all active salts on your prescription using our 160,235-pair DDInter clinical interaction database.</div>',
            unsafe_allow_html=True,
        )
        if not ddi_alerts:
            st.success("✅ **No Drug-Drug Interactions Detected** across the active ingredients identified on your prescription.")
        else:
            for alert in ddi_alerts:
                if alert["severity"] == "High":
                    st.error(
                        f"🚨 **HIGH SEVERITY INTERACTION:** {alert['drug_a']} + {alert['drug_b']} — {alert['recommendation']}"
                    )
                elif alert["severity"] == "Moderate":
                    st.warning(
                        f"⚠️ **MODERATE INTERACTION:** {alert['drug_a']} + {alert['drug_b']} — {alert['recommendation']}"
                    )
                else:
                    st.info(
                        f"ℹ️ **MINOR INTERACTION:** {alert['drug_a']} + {alert['drug_b']} — {alert['recommendation']}"
                    )

        st.divider()
        st.markdown('<div class="dd-sec-title">2. Plain-Language Daily Dosage Timetable</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="dd-sec-desc">Medical Latin abbreviations (OD, BD, TDS, PC, AC, SOS) translated into a clear Morning, Afternoon, and Night schedule.</div>',
            unsafe_allow_html=True,
        )
        if matched_meds:
            schedule_input = [
                {
                    "brand_name": m["brand_name"],
                    "clean_salt": m["clean_salt"],
                    "strength": m["strength"],
                    "frequency": m["frequency"],
                }
                for m in matched_meds
            ]
            schedule_data = clinical_agent.explain_dosage_schedule(schedule_input)
            sched_items = schedule_data.get("schedule", [])
            if sched_items:
                sched_df = pd.DataFrame(sched_items).rename(
                    columns={
                        "medicine_name": "Medicine",
                        "active_salt": "Active Salt",
                        "morning": "Morning",
                        "afternoon": "Afternoon",
                        "night": "Night",
                        "food_instruction": "Food Timing",
                        "precaution": "Key Safety Precaution",
                    }
                )
                st.dataframe(sched_df, use_container_width=True, hide_index=True)
            if schedule_data.get("general_advice"):
                st.info(f"💡 **Clinical Pharmacist Guidance:** {schedule_data['general_advice']}")
        else:
            st.info("Verify at least one medicine in Tab 1 to generate your plain-language daily dosage schedule.")

    # --- FOOTER MEDICAL DISCLAIMER ---
    st.markdown(
        """
        <div class="dd-disclaimer">
          <strong>Medical Disclaimer:</strong> DawaDost™ is an educational AI decision-support assistant designed to improve prescription readability and generic price transparency. Always consult a licensed physician or registered pharmacist before substituting any prescribed medication or altering your dosage schedule.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()