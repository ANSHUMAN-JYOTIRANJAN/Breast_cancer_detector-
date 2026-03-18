"""
app.py  —  Cancer Survival Prediction · Streamlit App
Run:  streamlit run app.py
Requires:  model.pkl  and  feature_names.pkl  in the same directory.
"""

import pickle
import pandas as pd
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Page config (MUST be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CancerSight · Survival Predictor",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — refined dark-clinical aesthetic
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0d1117;
    color: #e2e8f0;
}
.stApp { background-color: #0d1117; }

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #111827 0%, #0d1117 100%);
    border-right: 1px solid #1e293b;
}
[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stNumberInput label {
    font-size: 0.78rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #64748b !important;
}

/* ── Inputs inside sidebar ── */
[data-testid="stSidebar"] .stSelectbox > div > div,
[data-testid="stSidebar"] .stNumberInput > div > div > input {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
    font-size: 0.9rem !important;
}
[data-testid="stSidebar"] .stSelectbox > div > div:focus-within,
[data-testid="stSidebar"] .stNumberInput > div > div > input:focus {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 3px rgba(56,189,248,0.1) !important;
}

/* ── Slider ── */
[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] div[role="slider"] {
    background: #38bdf8 !important;
}

/* ── Predict button ── */
div.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #0ea5e9, #6366f1);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 0.75rem 1.5rem;
    font-family: 'DM Sans', sans-serif;
    font-weight: 500;
    font-size: 1rem;
    letter-spacing: 0.02em;
    cursor: pointer;
    transition: opacity 0.2s, transform 0.1s;
    margin-top: 1rem;
}
div.stButton > button:hover  { opacity: 0.88; transform: translateY(-1px); }
div.stButton > button:active { transform: translateY(0); opacity: 1; }

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: #111827;
    border: 1px solid #1e293b;
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
}
[data-testid="metric-container"] label { color: #64748b !important; font-size: 0.75rem !important; text-transform: uppercase; letter-spacing: 0.07em; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #f1f5f9 !important; font-size: 1.8rem !important; font-weight: 500 !important; }

/* ── Divider ── */
hr { border-color: #1e293b; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Load artifacts
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("model.pkl",         "rb") as f: model         = pickle.load(f)
    with open("feature_names.pkl", "rb") as f: feature_names = pickle.load(f)
    return model, feature_names

try:
    model, feature_names = load_artifacts()
except FileNotFoundError:
    st.error("⚠️  Model files not found. Run `python save_model.py` first.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Hero header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 2.5rem 0 1.5rem;">
    <p style="font-family:'DM Sans';font-size:0.75rem;font-weight:500;letter-spacing:0.18em;
              text-transform:uppercase;color:#38bdf8;margin:0 0 0.5rem;">
        SEER Breast Cancer Dataset · Random Forest
    </p>
    <h1 style="font-family:'DM Serif Display',serif;font-size:clamp(2.2rem,4vw,3.2rem);
               font-weight:400;line-height:1.12;margin:0;color:#f1f5f9;">
        Cancer Survival<br><em style="color:#38bdf8;">Predictor</em>
    </h1>
    <p style="font-size:0.95rem;color:#64748b;margin:0.8rem 0 0;max-width:560px;line-height:1.7;">
        Enter patient clinical features in the sidebar. The model will predict
        whether the patient is likely to be <strong style="color:#4ade80;">Alive</strong>
        or <strong style="color:#f87171;">Dead</strong>, with a confidence score.
    </p>
</div>
<hr/>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — Patient Input Form
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1.2rem 0 0.5rem;">
        <p style="font-family:'DM Serif Display',serif;font-size:1.35rem;color:#f1f5f9;margin:0;">
            Patient Profile
        </p>
        <p style="font-size:0.78rem;color:#475569;margin:0.3rem 0 0;">
            Fill in the clinical features below
        </p>
    </div>
    <hr style="border-color:#1e293b;margin:0.8rem 0 1rem;"/>
    """, unsafe_allow_html=True)

    st.markdown("**Demographics**")
    age            = st.slider("Age", 20, 90, 50)
    race           = st.selectbox("Race", ["White", "Black", "Others"])
    marital_status = st.selectbox("Marital Status", ["Married", "Single", "Divorced", "Widowed", "Separated"])

    st.markdown("**Tumour Staging**")
    t_stage   = st.selectbox("T Stage",   ["T1", "T2", "T3", "T4"])
    n_stage   = st.selectbox("N Stage",   ["N1", "N2", "N3"])
    sixth_stage = st.selectbox("6th Stage", ["IIA", "IIB", "IIIA", "IIIB", "IIIC"])
    grade     = st.selectbox("Grade",     ["Grade I", "Grade II", "Grade III", "Grade IV"])
    a_stage   = st.selectbox("A Stage",   ["Regional", "Distant"])

    st.markdown("**Tumour Characteristics**")
    tumor_size      = st.number_input("Tumor Size (mm)", 1, 140, 30)
    estrogen        = st.selectbox("Estrogen Status",     ["Positive", "Negative"])
    progesterone    = st.selectbox("Progesterone Status", ["Positive", "Negative"])

    st.markdown("**Node Examination**")
    regional_node_examined = st.number_input("Regional Nodes Examined", 0, 61, 10)
    regional_node_positive = st.number_input("Regional Nodes Positive", 0, 46, 2)
    survival_months        = st.number_input("Survival Months",         1, 107, 36)

    predict_btn = st.button("🔬  Run Prediction")

# ─────────────────────────────────────────────────────────────────────────────
# Prediction logic
# ─────────────────────────────────────────────────────────────────────────────
def build_input():
    data = pd.DataFrame([{
        "Age":                    age,
        "Tumor Size":             tumor_size,
        "Regional Node Examined": regional_node_examined,
        "Reginol Node Positive":  regional_node_positive,
        "Survival Months":        survival_months,
        "Race":                   race,
        "Marital Status":         marital_status,
        "T Stage":                t_stage,
        "N Stage":                n_stage,
        "6th Stage":              sixth_stage,
        "Grade":                  grade,
        "A Stage":                a_stage,
        "Estrogen Status":        estrogen,
        "Progesterone Status":    progesterone,
    }])
    encoded = pd.get_dummies(data)
    encoded = encoded.reindex(columns=feature_names, fill_value=0)
    return encoded

# ─────────────────────────────────────────────────────────────────────────────
# Results section
# ─────────────────────────────────────────────────────────────────────────────
col_result, col_info = st.columns([1, 1], gap="large")

if predict_btn:
    input_df  = build_input()
    pred      = model.predict(input_df)[0]
    proba     = model.predict_proba(input_df)[0]
    alive_pct = round(proba[1] * 100, 1)
    dead_pct  = round(proba[0] * 100, 1)
    label     = "Alive" if pred == 1 else "Dead"
    color     = "#4ade80" if pred == 1 else "#f87171"
    icon      = "✅" if pred == 1 else "⚠️"
    confidence = alive_pct if pred == 1 else dead_pct

    with col_result:
        st.markdown(f"""
        <div style="background:#111827;border:1px solid #1e293b;border-radius:18px;padding:2rem 2rem 1.8rem;margin-bottom:1.2rem;">
            <p style="font-size:0.72rem;font-weight:500;letter-spacing:0.14em;text-transform:uppercase;
                      color:#475569;margin:0 0 0.6rem;">Prediction Result</p>
            <div style="display:flex;align-items:center;gap:1rem;margin-bottom:1rem;">
                <span style="font-size:2.8rem;">{icon}</span>
                <span style="font-family:'DM Serif Display',serif;font-size:3rem;color:{color};line-height:1;">
                    {label}
                </span>
            </div>
            <div style="background:#0d1117;border-radius:10px;padding:0.8rem 1rem;">
                <p style="margin:0;font-size:0.8rem;color:#64748b;">Confidence Score</p>
                <div style="display:flex;align-items:center;gap:0.8rem;margin-top:0.4rem;">
                    <div style="flex:1;height:8px;background:#1e293b;border-radius:99px;overflow:hidden;">
                        <div style="height:100%;width:{confidence}%;background:{color};border-radius:99px;
                                    transition:width 0.6s ease;"></div>
                    </div>
                    <span style="font-size:1rem;font-weight:500;color:{color};min-width:44px;">{confidence}%</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        m1, m2 = st.columns(2)
        m1.metric("Alive Probability",  f"{alive_pct}%")
        m2.metric("Dead Probability",   f"{dead_pct}%")

    with col_info:
        st.markdown("""
        <div style="background:#111827;border:1px solid #1e293b;border-radius:18px;
                    padding:1.8rem 2rem;height:100%;">
            <p style="font-size:0.72rem;font-weight:500;letter-spacing:0.14em;
                      text-transform:uppercase;color:#475569;margin:0 0 1rem;">Patient Summary</p>
        """, unsafe_allow_html=True)

        summary_items = [
            ("Age",             age),
            ("Race",            race),
            ("Marital Status",  marital_status),
            ("T / N Stage",     f"{t_stage} / {n_stage}"),
            ("Grade",           grade),
            ("A Stage",         a_stage),
            ("Tumor Size",      f"{tumor_size} mm"),
            ("Estrogen",        estrogen),
            ("Progesterone",    progesterone),
            ("Nodes Examined",  regional_node_examined),
            ("Nodes Positive",  regional_node_positive),
            ("Survival Months", survival_months),
        ]

        rows_html = ""
        for i, (k, v) in enumerate(summary_items):
            bg = "#0d1117" if i % 2 == 0 else "transparent"
            rows_html += f"""
            <div style="display:flex;justify-content:space-between;padding:0.45rem 0.6rem;
                        background:{bg};border-radius:6px;">
                <span style="font-size:0.82rem;color:#64748b;">{k}</span>
                <span style="font-size:0.82rem;color:#e2e8f0;font-weight:500;">{v}</span>
            </div>"""

        st.markdown(rows_html + "</div>", unsafe_allow_html=True)

else:
    # Default placeholder
    with col_result:
        st.markdown("""
        <div style="background:#111827;border:1px dashed #1e293b;border-radius:18px;
                    padding:3rem 2rem;text-align:center;color:#334155;">
            <div style="font-size:3rem;margin-bottom:1rem;">🎗️</div>
            <p style="font-size:1rem;color:#475569;margin:0;">
                Fill in the patient details in the sidebar<br>and click <strong style="color:#38bdf8;">Run Prediction</strong>
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_info:
        st.markdown("""
        <div style="background:#111827;border:1px solid #1e293b;border-radius:18px;padding:1.8rem 2rem;">
            <p style="font-size:0.72rem;font-weight:500;letter-spacing:0.14em;text-transform:uppercase;
                      color:#475569;margin:0 0 1rem;">About This Model</p>
            <div style="display:flex;flex-direction:column;gap:0.9rem;">
                <div style="display:flex;gap:1rem;align-items:flex-start;">
                    <span style="font-size:1.2rem;">🌲</span>
                    <div>
                        <p style="margin:0;font-size:0.85rem;font-weight:500;color:#e2e8f0;">Random Forest Classifier</p>
                        <p style="margin:0;font-size:0.78rem;color:#64748b;">100 estimators · random_state=42</p>
                    </div>
                </div>
                <div style="display:flex;gap:1rem;align-items:flex-start;">
                    <span style="font-size:1.2rem;">📊</span>
                    <div>
                        <p style="margin:0;font-size:0.85rem;font-weight:500;color:#e2e8f0;">SEER Breast Cancer Dataset</p>
                        <p style="margin:0;font-size:0.78rem;color:#64748b;">4,024 patients · 15 features</p>
                    </div>
                </div>
                <div style="display:flex;gap:1rem;align-items:flex-start;">
                    <span style="font-size:1.2rem;">🎯</span>
                    <div>
                        <p style="margin:0;font-size:0.85rem;font-weight:500;color:#e2e8f0;">~89% Test Accuracy</p>
                        <p style="margin:0;font-size:0.78rem;color:#64748b;">70/30 train-test split</p>
                    </div>
                </div>
                <div style="display:flex;gap:1rem;align-items:flex-start;">
                    <span style="font-size:1.2rem;">⚕️</span>
                    <div>
                        <p style="margin:0;font-size:0.85rem;font-weight:500;color:#e2e8f0;">For Educational Use Only</p>
                        <p style="margin:0;font-size:0.78rem;color:#64748b;">Not a substitute for clinical judgment</p>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<hr style="margin-top:3rem;"/>
<p style="text-align:center;font-size:0.75rem;color:#334155;padding-bottom:1rem;">
    CancerSight · Built with Streamlit &amp; scikit-learn · SEER Breast Cancer Dataset
</p>
""", unsafe_allow_html=True)
