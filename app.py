import streamlit as st
import numpy as np
import pickle
import pandas as pd
import os
import tempfile
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

st.set_page_config(page_title="MedPredict", page_icon="🩺", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.stApp { background: linear-gradient(135deg, #f0f4ff 0%, #fafbff 100%); }
[data-testid="stSidebar"] { background: #1a1f3c !important; }
[data-testid="stSidebar"] * { color: #c8d0e8 !important; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #ffffff !important; }
.hero { background: linear-gradient(120deg, #1a1f3c 0%, #2d3561 100%); border-radius: 20px; padding: 2.5rem 2rem; margin-bottom: 2rem; color: white; }
.hero h1 { font-size: 2.2rem; font-weight: 700; margin: 0 0 0.5rem 0; color: white; }
.hero p { font-size: 1rem; opacity: 0.75; margin: 0; }
.info-cards { display: flex; gap: 1rem; margin-bottom: 2rem; }
.info-card { flex: 1; background: white; border-radius: 14px; padding: 1.2rem 1.5rem; box-shadow: 0 2px 12px rgba(0,0,0,0.06); text-align: center; }
.info-card .num { font-size: 1.8rem; font-weight: 700; color: #2d3561; }
.info-card .lbl { font-size: 0.8rem; color: #888; margin-top: 2px; }
.section-title { font-size: 1.1rem; font-weight: 600; color: #1a1f3c; margin-bottom: 0.75rem; }
[data-testid="stMultiSelect"] > div { border-radius: 12px !important; border: 2px solid #e0e4f0 !important; background: white !important; box-shadow: 0 2px 8px rgba(0,0,0,0.04) !important; padding: 4px !important; }
[data-testid="stMultiSelect"] > div:focus-within { border-color: #2d3561 !important; }
[data-testid="stMultiSelect"] span[data-baseweb="tag"] { background-color: #2d3561 !important; border-radius: 8px !important; color: white !important; font-size: 0.85rem !important; padding: 4px 10px !important; }
.stButton > button { background: linear-gradient(120deg, #2d3561, #4a5568) !important; color: white !important; border: none !important; border-radius: 12px !important; padding: 0.75rem 3rem !important; font-size: 1rem !important; font-weight: 600 !important; letter-spacing: 0.5px !important; box-shadow: 0 4px 15px rgba(45,53,97,0.3) !important; width: 100% !important; }
.warning-box { background: #fff8e1; border-left: 4px solid #f5a623; border-radius: 8px; padding: 0.75rem 1rem; color: #7d5a00; font-size: 0.9rem; margin-top: 0.5rem; }
.result-top { background: white; border: 2px solid #2d3561; border-radius: 18px; padding: 1.8rem; box-shadow: 0 8px 30px rgba(45,53,97,0.12); margin-bottom: 1.5rem; }
.result-other { background: white; border: 1.5px solid #e0e4f0; border-radius: 14px; padding: 1.2rem 1.5rem; box-shadow: 0 2px 10px rgba(0,0,0,0.05); margin-bottom: 1rem; }
.top-badge { display: inline-block; background: #2d3561; color: white; font-size: 0.72rem; font-weight: 600; padding: 3px 10px; border-radius: 20px; letter-spacing: 0.5px; margin-bottom: 0.8rem; }
.disease-name-big { font-size: 1.6rem; font-weight: 700; color: #1a1f3c; margin-bottom: 1rem; }
.disease-name-sm { font-size: 1.1rem; font-weight: 600; color: #1a1f3c; margin-bottom: 0.5rem; }
.conf-row { display: flex; align-items: center; gap: 1rem; margin-bottom: 0.8rem; }
.conf-bar-bg { flex: 1; height: 8px; background: #eef0f8; border-radius: 10px; overflow: hidden; }
.conf-bar-fill { height: 100%; border-radius: 10px; background: linear-gradient(90deg, #2d3561, #5c6bc0); }
.conf-pct { font-size: 0.95rem; font-weight: 600; color: #2d3561; min-width: 48px; }
.detail-row { display: flex; gap: 1.5rem; flex-wrap: wrap; margin-top: 0.5rem; }
.detail-item { background: #f4f6ff; border-radius: 10px; padding: 0.5rem 1rem; font-size: 0.85rem; }
.detail-item .dk { color: #888; font-size: 0.75rem; margin-bottom: 2px; }
.detail-item .dv { color: #1a1f3c; font-weight: 600; }
.divider { border: none; border-top: 1.5px solid #f0f2f8; margin: 1.5rem 0; }
[data-testid="stTabs"] [data-baseweb="tab-list"] { background: white; border-radius: 14px; padding: 6px; box-shadow: 0 2px 12px rgba(0,0,0,0.06); gap: 6px; margin-bottom: 1.5rem; }
[data-testid="stTabs"] [data-baseweb="tab"] { border-radius: 10px !important; font-weight: 600 !important; font-size: 1rem !important; padding: 0.6rem 2.5rem !important; color: #4a5568 !important; background: transparent !important; border: none !important; }
[data-testid="stTabs"] [aria-selected="true"] { background: linear-gradient(120deg, #2d3561, #4a5568) !important; color: white !important; box-shadow: 0 4px 12px rgba(45,53,97,0.3) !important; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] { display: none !important; }
</style>
""", unsafe_allow_html=True)


# ─── Load Resources ────────────────────────────────────────────
@st.cache_resource
def load_ann():
    m  = load_model("disease_model.h5", compile=False)
    le = pickle.load(open("label_encoder.pkl", "rb"))
    df = pd.read_csv("training.csv")
    meds = df.set_index("prognosis")["medicine"].to_dict()
    X   = df.drop(["prognosis", "medicine"], axis=1)
    return m, le, X, meds

@st.cache_resource
def load_cnn():
    m       = load_model("skin_disease_model.h5")
    classes = sorted(os.listdir("dataset/train"))
    return m, classes

ann_model, le, X, medicines = load_ann()
cnn_model, class_names      = load_cnn()

symptom_columns = list(X.columns)
display_names   = [s.replace("_", " ").title() for s in symptom_columns]
symptom_map     = dict(zip(display_names, symptom_columns))

doctor_map = {
    'Fungal infection':'Dermatologist','Allergy':'Allergist / Immunologist','GERD':'Gastroenterologist',
    'Chronic cholestasis':'Hepatologist','Drug Reaction':'Dermatologist','Peptic ulcer diseae':'Gastroenterologist',
    'AIDS':'Infectious Disease Specialist','Diabetes ':'Endocrinologist','Gastroenteritis':'Gastroenterologist',
    'Bronchial Asthma':'Pulmonologist','Hypertension ':'Cardiologist','Migraine':'Neurologist',
    'Cervical spondylosis':'Orthopedic / Neurologist','Paralysis (brain hemorrhage)':'Neurologist',
    'Jaundice':'Hepatologist','Malaria':'Infectious Disease Specialist','Chicken pox':'Dermatologist',
    'Dengue':'Infectious Disease Specialist','Typhoid':'Infectious Disease Specialist',
    'hepatitis A':'Hepatologist','Hepatitis B':'Hepatologist','Hepatitis C':'Hepatologist',
    'Hepatitis D':'Hepatologist','Hepatitis E':'Hepatologist','Alcoholic hepatitis':'Hepatologist',
    'Tuberculosis':'Pulmonologist','Common Cold':'General Physician','Pneumonia':'Pulmonologist',
    'Dimorphic hemmorhoids(piles)':'Proctologist','Heart attack':'Cardiologist','Varicella':'Dermatologist',
    'Hypothyroidism':'Endocrinologist','Hyperthyroidism':'Endocrinologist','Hypoglycemia':'Endocrinologist',
    'Osteoarthristis':'Orthopedic','Arthritis':'Rheumatologist',
    '(vertigo) Paroymsal  Positional Vertigo':'ENT Specialist','Acne':'Dermatologist',
    'Urinary tract infection':'Urologist','Psoriasis':'Dermatologist','Impetigo':'Dermatologist',
}


# ─── Sidebar ───────────────────────────────────────────────────
st.sidebar.markdown("## 🩺 MedPredict\n---")
st.sidebar.markdown("### 🧠 ANN Model")
st.sidebar.markdown(f"- **Symptoms:** {len(symptom_columns)}\n- **Diseases:** {len(le.classes_)}\n- **Accuracy:** ~95%")
st.sidebar.markdown("---\n### 🖼️ CNN Model")
st.sidebar.markdown(f"- **Skin Diseases:** {len(class_names)}\n- **Input Size:** 128 × 128 px")
st.sidebar.markdown("---\n⚠️ *For educational purposes only. Always consult a real doctor.*")


# ─── Hero ──────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🩺 Disease Prediction System</h1>
    <p>Predict diseases from symptoms using ANN, or detect skin diseases from images using CNN.</p>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════
tab_ann, tab_cnn = st.tabs(["🧠  ANN — Symptom-Based Prediction", "🖼️  CNN — Skin Disease Detection"])


# ── TAB 1 : ANN ───────────────────────────────────────────────
with tab_ann:
    st.markdown(f"""
    <div class="info-cards">
        <div class="info-card"><div class="num">{len(symptom_columns)}</div><div class="lbl">Symptoms</div></div>
        <div class="info-card"><div class="num">{len(le.classes_)}</div><div class="lbl">Diseases</div></div>
        <div class="info-card"><div class="num">~95%</div><div class="lbl">Accuracy</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Select Your Symptoms (max 3)</div>', unsafe_allow_html=True)
    selected = st.multiselect("", display_names, max_selections=3,
                              placeholder="Type or click to search symptoms...", key="ann_sym")
    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔍  Predict Disease", key="ann_btn"):
        if not selected:
            st.markdown('<div class="warning-box">⚠️ Please select at least one symptom before predicting.</div>', unsafe_allow_html=True)
        else:
            inp = np.zeros(len(symptom_columns))
            for sym in [symptom_map[s] for s in selected]:
                inp[symptom_columns.index(sym)] = 1

            probs   = ann_model.predict(inp.reshape(1, -1), verbose=0)[0]
            top3    = probs.argsort()[-3:][::-1]

            st.markdown("<hr class='divider'>", unsafe_allow_html=True)
            st.markdown('<div class="section-title">🔍 Prediction Results</div>', unsafe_allow_html=True)

            for rank, i in enumerate(top3):
                disease  = le.inverse_transform([i])[0]
                conf     = probs[i] * 100
                doctor   = doctor_map.get(disease, "General Physician")
                medicine = medicines.get(disease, "Consult your doctor")

                if rank == 0:
                    st.markdown(f"""
                    <div class="result-top">
                        <div class="top-badge">TOP MATCH</div>
                        <div class="disease-name-big">{disease}</div>
                        <div class="conf-row">
                            <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:{int(conf)}%"></div></div>
                            <div class="conf-pct">{conf:.1f}%</div>
                        </div>
                        <div class="detail-row">
                            <div class="detail-item"><div class="dk">Confidence</div><div class="dv">{conf:.2f}%</div></div>
                            <div class="detail-item"><div class="dk">Recommended Doctor</div><div class="dv">{doctor}</div></div>
                            <div class="detail-item"><div class="dk">Suggested Medicine</div><div class="dv">{medicine}</div></div>
                        </div>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-other">
                        <div class="disease-name-sm">#{rank+1} — {disease}</div>
                        <div class="conf-row">
                            <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:{int(conf)}%; opacity:0.6"></div></div>
                            <div class="conf-pct">{conf:.1f}%</div>
                        </div>
                        <div class="detail-row">
                            <div class="detail-item"><div class="dk">Doctor</div><div class="dv">{doctor}</div></div>
                            <div class="detail-item"><div class="dk">Medicine</div><div class="dv">{medicine}</div></div>
                        </div>
                    </div>""", unsafe_allow_html=True)


# ── TAB 2 : CNN ───────────────────────────────────────────────
with tab_cnn:
    st.markdown(f"""
    <div class="info-cards">
        <div class="info-card"><div class="num">{len(class_names)}</div><div class="lbl">Skin Diseases</div></div>
        <div class="info-card"><div class="num">128px</div><div class="lbl">Input Size</div></div>
        <div class="info-card"><div class="num">CNN</div><div class="lbl">Model Type</div></div>
    </div>
    """, unsafe_allow_html=True)

    # Image state
    if "cnn_image" not in st.session_state:
        st.session_state.cnn_image = None

    uploaded = st.file_uploader("", type=["jpg", "jpeg", "png", "jfif"],
                                 key="cnn_upload", label_visibility="collapsed")
    if uploaded:
        st.session_state.cnn_image = uploaded

    if st.session_state.cnn_image:
        st.markdown('<div class="section-title">Uploaded Image</div>', unsafe_allow_html=True)
        col_img, _ = st.columns([1, 2])
        with col_img:
            st.image(st.session_state.cnn_image, use_container_width=True)

        col_pred, col_rem = st.columns([3, 1])
        with col_pred:
            detect = st.button("🔍  Detect Skin Disease", key="cnn_btn")


        if detect:
            st.session_state.cnn_image.seek(0)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                tmp.write(st.session_state.cnn_image.read())
                tmp_path = tmp.name

            with st.spinner("Analyzing image..."):
                img     = image.load_img(tmp_path, target_size=(128, 128))
                arr     = np.expand_dims(image.img_to_array(img), axis=0) / 255.0
                probs   = cnn_model.predict(arr, verbose=0)[0]
                top_idx = int(np.argmax(probs))
                disease = class_names[top_idx].replace("_", " ").title()
                conf    = float(probs[top_idx]) * 100
            os.unlink(tmp_path)

            st.markdown("<hr class='divider'>", unsafe_allow_html=True)
            st.markdown('<div class="section-title">🔍 Detection Result</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="result-top">
                <div class="top-badge"></div>
                <div class="disease-name-big">{disease}</div>
                
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown('<div class="section-title">Upload a Skin Image for Detection</div>', unsafe_allow_html=True)
        st.markdown('<div class="warning-box">📁 Please upload a skin image (JPG / PNG) to begin detection.</div>', unsafe_allow_html=True)