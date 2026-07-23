import streamlit as st
import pandas as pd
import joblib

# ---------- Load your trained model, scaler, and columns (unchanged) ----------
model = joblib.load("Insurence_data.pkl")     # KNeighborsRegressor(n_neighbors=30)
scaler = joblib.load("scaler.pkl")            # StandardScaler fit on x_train
columns = joblib.load("columns.pkl")          # ['age', 'sex', 'bmi', 'children', 'smoker']

st.set_page_config(
    page_title="Insurance Charges Estimator",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------- Design system (DARK MODE) ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

/* Global overrides */
html, body, .stApp {
    background: #000000;
    font-family: 'Inter', sans-serif;
    color: #ffffff;
    font-weight: bold;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { display: none; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1080px; }

/* Hero */
.app-hero {
    padding: 2.2rem 2.4rem; border-radius: 18px; margin-bottom: 1.6rem;
    background: linear-gradient(135deg, #111111 0%, #222222 100%);
    color: #ffffff;
}
.app-hero .eyebrow {
    font-family: 'Space Grotesk', monospace; letter-spacing: .14em; text-transform: uppercase;
    font-size: .72rem; color: #aaaaaa; margin-bottom: .55rem;
}
.app-hero h1 {
    font-family: 'Fraunces', serif; font-weight: 700; font-size: 2.1rem;
    margin: 0 0 .4rem 0; line-height: 1.15; color: #ffffff;
}
.app-hero p {
    margin: 0; color: #cccccc; font-size: .98rem; max-width: 50ch;
}

/* Card containers (st.container border=True) */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #1a1a1a;
    border-radius: 16px;
    border: 1px solid #333333;
}

.section-label {
    font-family: 'Space Grotesk', monospace; letter-spacing: .1em; text-transform: uppercase;
    font-size: .72rem; color: #ffffff; font-weight: 700; margin-bottom: .7rem;
}

/* Input fields */
.stNumberInput input, .stSelectbox div[data-baseweb="select"] {
    border-radius: 9px !important;
    background-color: #333333 !important;
    color: #ffffff !important;
    border: 1px solid #555555 !important;
}
.stNumberInput label, .stSelectbox label {
    color: #ffffff !important; font-weight: bold;
}

/* Button */
.stButton>button {
    background: #333333; color: #ffffff; border: 1px solid #ffffff; border-radius: 10px;
    padding: .65rem 1.4rem; font-weight: 700; font-family: 'Inter', sans-serif; width: 100%;
    transition: background .15s ease;
}
.stButton>button:hover { background: #555555; color: #ffffff; }

/* Quote panel */
.quote-card {
    background: #111111; border-radius: 16px; padding: 2rem 1.6rem;
    text-align: center; color: #ffffff;
}
.quote-card .quote-label {
    font-family: 'Space Grotesk', monospace; letter-spacing: .12em; text-transform: uppercase;
    font-size: .72rem; color: #aaaaaa; margin-bottom: .7rem;
}
.quote-card .quote-value {
    font-family: 'Fraunces', serif; font-weight: 700; font-size: 2.6rem;
    color: #ffffff; line-height: 1.1;
}
.quote-card .quote-sub {
    font-size: .78rem; color: #aaaaaa; margin-top: .6rem;
}

.quote-placeholder {
    border: 1px dashed #555555; border-radius: 16px; padding: 2.8rem 1.4rem;
    text-align: center; color: #ffffff; font-size: .92rem; font-weight: bold;
}

/* DataFrame / Table dark styling */
.stDataFrame, .stTable {
    background-color: #1a1a1a !important;
    color: #ffffff !important;
}
.stDataFrame th, .stTable th {
    background-color: #333333 !important;
    color: #ffffff !important;
    font-weight: bold;
}
.stDataFrame td, .stTable td {
    color: #ffffff !important;
    font-weight: bold;
}

/* Caption */
.stCaption {
    color: #ffffff !important; font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------- Hero ----------
st.markdown("""
<div class="app-hero">
  <div class="eyebrow">Predictive Estimate · KNN Regression</div>
  <h1>Insurance Charges Estimator</h1>
  <p>Enter a policyholder's profile to get an instant, data-driven estimate of medical insurance charges.</p>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.3, 1], gap="large")

# ---------- Inputs (exact same 5 features the model was trained on) ----------
with left:
    with st.container(border=True):
        st.markdown('<div class="section-label">Policyholder Details</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)
            bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
            children = st.number_input("Number of Children", min_value=0, max_value=10, value=0, step=1)
        with c2:
            sex = st.selectbox("Sex", ["Male", "Female"])
            smoker = st.selectbox("Smoker", ["No", "Yes"])

        sex_val = 1 if sex == "Male" else 0
        smoker_val = 1 if smoker == "Yes" else 0
        input_df = pd.DataFrame([[age, sex_val, bmi, children, smoker_val]], columns=columns)

        predict_clicked = st.button("Predict Charges", type="primary")

# ---------- Output (single prediction, same as before) ----------
with right:
    if predict_clicked:
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0][0]
        st.markdown(f"""
        <div class="quote-card">
          <div class="quote-label">Estimated Charges</div>
          <div class="quote-value">Rs{prediction:,.2f}</div>
          <div class="quote-sub">KNeighborsRegressor · n_neighbors=30</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="quote-placeholder">
          Fill in the policyholder details and press<br><strong>Predict Charges</strong> to see the estimate.
        </div>
        """, unsafe_allow_html=True)

st.markdown('<div class="section-label" style="margin-top:1.6rem;">Input Summary</div>', unsafe_allow_html=True)
st.dataframe(input_df, hide_index=True, use_container_width=True)

st.caption("Model: KNeighborsRegressor (n_neighbors=15) | Trained on age, sex, bmi, children, smoker")