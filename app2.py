import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import hashlib
import pickle
import requests
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# ================= PAGE CONFIG =================
st.set_page_config(page_title="DiabSense by Supritha", page_icon="🩺", layout="wide")

# ================= DATABASE SETUP =================
DB = "users.db"

def init_db():
    conn = sqlite3.connect(DB)
    c = conn.cursor()

    # --- Migrate old users table if it exists but is missing new columns ---
    c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='users'")
    if c.fetchone():
        existing_cols = {row[1] for row in c.execute("PRAGMA table_info(users)")}
        if "full_name" not in existing_cols:
            c.execute("ALTER TABLE users ADD COLUMN full_name TEXT NOT NULL DEFAULT ''")
            # Backfill full_name from username for existing rows
            c.execute("UPDATE users SET full_name = username WHERE full_name = ''")
        if "email" not in existing_cols:
            c.execute("ALTER TABLE users ADD COLUMN email TEXT")
        if "role" not in existing_cols:
            c.execute("ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'User'")
            c.execute("UPDATE users SET role = 'User' WHERE role IS NULL")
        if "created_at" not in existing_cols:
            c.execute("ALTER TABLE users ADD COLUMN created_at TEXT")
            c.execute("UPDATE users SET created_at = ? WHERE created_at IS NULL",
                      (datetime.now().isoformat(),))
    else:
        c.execute("""
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL DEFAULT '',
                username TEXT UNIQUE NOT NULL,
                email TEXT,
                password TEXT NOT NULL,
                role TEXT DEFAULT 'User',
                created_at TEXT
            )
        """)

    # --- Create or migrate predictions table ---
    c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='predictions'")
    if c.fetchone():
        pred_cols = {row[1] for row in c.execute("PRAGMA table_info(predictions)")}
        for col in ["pregnancies", "skin", "insulin", "dpf"]:
            if col not in pred_cols:
                c.execute(f"ALTER TABLE predictions ADD COLUMN {col} REAL DEFAULT 0")
        if "probability" not in pred_cols:
            c.execute("ALTER TABLE predictions ADD COLUMN probability REAL DEFAULT 0")
    else:
        c.execute("""
            CREATE TABLE predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user TEXT NOT NULL,
                pregnancies REAL, glucose REAL, bp REAL,
                skin REAL, insulin REAL, bmi REAL,
                dpf REAL, age REAL,
                risk TEXT, probability REAL,
                date TEXT
            )
        """)
    # --- Create or migrate health_logs table ---
    c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='health_logs'")
    if c.fetchone():
        hl_cols = {row[1] for row in c.execute("PRAGMA table_info(health_logs)")}
        for col in ["hb", "notes"]:
            if col not in hl_cols:
                c.execute(f"ALTER TABLE health_logs ADD COLUMN {col} {'TEXT' if col == 'notes' else 'REAL'} DEFAULT {'NULL' if col == 'notes' else '0'}")
    else:
        c.execute("""
            CREATE TABLE health_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user TEXT NOT NULL,
                bp REAL, hb REAL, glucose REAL, bmi REAL,
                notes TEXT, date TEXT
            )
        """)
    conn.commit()
    conn.close()

def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

def register_user(full_name, username, email, password):
    try:
        conn = sqlite3.connect(DB)
        c = conn.cursor()
        c.execute(
            "INSERT INTO users (full_name,username,email,password,role,created_at) VALUES (?,?,?,?,?,?)",
            (full_name, username, email, hash_pw(password), "User", datetime.now().isoformat())
        )
        conn.commit()
        conn.close()
        return True, "Account created successfully!"
    except sqlite3.IntegrityError as e:
        if "username" in str(e): return False, "Username already taken."
        if "email" in str(e):    return False, "Email already registered."
        return False, "Registration failed."

def login_user(username, password):
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute("SELECT full_name, username, role FROM users WHERE username=? AND password=?",
              (username, hash_pw(password)))
    row = c.fetchone()
    conn.close()
    return (True, row[0], row[1], row[2]) if row else (False, None, None, None)

def save_prediction(user, vals, risk, prob):
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute("""INSERT INTO predictions
        (user,pregnancies,glucose,bp,skin,insulin,bmi,dpf,age,risk,probability,date)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (user, *vals, risk, prob, datetime.now().isoformat()))
    conn.commit(); conn.close()

def get_predictions(user):
    conn = sqlite3.connect(DB)
    df = pd.read_sql("SELECT * FROM predictions WHERE user=? ORDER BY date DESC", conn, params=(user,))
    conn.close()
    return df

def save_health_log(user, bp, hb, glucose, bmi, notes):
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute("INSERT INTO health_logs (user,bp,hb,glucose,bmi,notes,date) VALUES (?,?,?,?,?,?,?)",
              (user, bp, hb, glucose, bmi, notes, datetime.now().isoformat()))
    conn.commit(); conn.close()

def get_health_logs(user):
    conn = sqlite3.connect(DB)
    df = pd.read_sql("SELECT * FROM health_logs WHERE user=? ORDER BY date DESC", conn, params=(user,))
    conn.close()
    return df

init_db()

# ================= ML MODEL =================
@st.cache_resource
def load_model():
    try:
        with open("model.pkl", "rb") as f:
            return pickle.load(f)
    except:
        # Fallback: retrain on the fly
        from sklearn.naive_bayes import GaussianNB
        from sklearn.model_selection import train_test_split
        df = pd.read_csv("diabetes.csv")
        X = df.drop("Outcome", axis=1)
        y = df["Outcome"]
        model = GaussianNB()
        model.fit(X, y)
        return model

model = load_model()

# ================= ASSETS =================
# Lottie removed — was causing periodic screen dimming due to re-renders
bg_img = "https://images.unsplash.com/photo-1576091160550-2173dba999ef?ixlib=rb-1.2.1&auto=format&fit=crop&w=1950&q=80"

# ================= CSS =================
st.markdown(f"""
<style>
    .stApp {{
        background-image: linear-gradient(rgba(0,0,0,0.65), rgba(0,0,0,0.75)), url("{bg_img}");
        background-size: cover;
        background-attachment: fixed;
    }}
    section.main > div {{ padding-top: 0rem; }}

    .glass-panel {{
        background: rgba(255,255,255,0.07);
        backdrop-filter: blur(16px);
        border-radius: 20px;
        padding: 32px;
        border: 1px solid rgba(255,255,255,0.12);
        margin-bottom: 20px;
    }}
    .hero-text {{
        font-size: 4.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00f2fe, #4facfe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }}
    .stat-card {{
        background: rgba(255,255,255,0.07);
        border-radius: 16px;
        padding: 20px;
        border: 1px solid rgba(255,255,255,0.1);
        text-align: center;
    }}
    .risk-high  {{ color: #ff4d4d !important; font-size:2rem; font-weight:800; }}
    .risk-low   {{ color: #00f2aa !important; font-size:2rem; font-weight:800; }}
    p, h1, h2, h3, h4, label {{ color: white !important; }}

    /* Auth column glass — top aligned */
    [data-testid="column"]:nth-of-type(2) {{
        display: flex;
        align-items: flex-start;
        justify-content: center;
        min-height: 90vh;
        padding-top: 40px;
    }}
    [data-testid="column"]:nth-of-type(2) > div:first-child {{
        background: rgba(255,255,255,0.08);
        backdrop-filter: blur(16px);
        border-radius: 20px;
        padding: 36px;
        border: 1px solid rgba(255,255,255,0.12);
        width: 100%;
        margin-top: 0;
    }}

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
        background: rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 4px;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 10px;
        color: rgba(255,255,255,0.55) !important;
        font-weight: 600;
        padding: 8px 20px;
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(90deg, #00f2fe, #4facfe) !important;
        color: white !important;
    }}
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {{ display: none; }}

    /* Sidebar */
    [data-testid="stSidebar"] {{
        background: rgba(10,10,30,0.85) !important;
        border-right: 1px solid rgba(255,255,255,0.08);
    }}

    /* Radio nav — hide the dot, style like menu items */
    [data-testid="stSidebar"] .stRadio > div {{
        gap: 4px;
    }}
    [data-testid="stSidebar"] .stRadio label {{
        display: flex;
        align-items: center;
        padding: 10px 14px !important;
        border-radius: 10px;
        cursor: pointer;
        font-size: 0.95rem;
        font-weight: 500;
        color: rgba(255,255,255,0.75) !important;
        transition: background 0.2s ease, color 0.2s ease;
    }}
    [data-testid="stSidebar"] .stRadio label:hover {{
        background: rgba(255,255,255,0.08);
        color: white !important;
    }}
    [data-testid="stSidebar"] .stRadio label[data-baseweb="radio"] span:first-child,
    [data-testid="stSidebar"] .stRadio [data-testid="stMarkdownContainer"] p {{
        color: white !important;
    }}
    /* Hide the radio dot circle */
    [data-testid="stSidebar"] .stRadio [data-baseweb="radio"] > div:first-child {{
        display: none !important;
    }}
    /* Highlight selected item */
    [data-testid="stSidebar"] .stRadio label:has(input:checked) {{
        background: linear-gradient(90deg, rgba(0,242,254,0.15), rgba(79,172,254,0.15));
        border-left: 3px solid #4facfe;
        color: white !important;
    }}

    .stButton button {{
        transition: all 0.3s ease;
    }}
    .stButton button:hover {{
        transform: scale(1.04);
        box-shadow: 0 0 18px rgba(0,242,254,0.5);
    }}
    /* ========== PAGE ANIMATIONS ========== */
    @keyframes fadeSlideUp {{
        from {{ opacity:0; transform:translateY(30px); }}
        to   {{ opacity:1; transform:translateY(0); }}
    }}
    @keyframes fadeSlideLeft {{
        from {{ opacity:0; transform:translateX(-30px); }}
        to   {{ opacity:1; transform:translateX(0); }}
    }}
    @keyframes fadeSlideRight {{
        from {{ opacity:0; transform:translateX(30px); }}
        to   {{ opacity:1; transform:translateX(0); }}
    }}
    @keyframes fadeIn {{
        from {{ opacity:0; }}
        to   {{ opacity:1; }}
    }}
    @keyframes popIn {{
        0%   {{ opacity:0; transform:scale(0.92); }}
        60%  {{ transform:scale(1.03); }}
        100% {{ opacity:1; transform:scale(1); }}
    }}

    /* Base animation classes */
    .animate  {{ opacity:0; animation: fadeSlideUp 0.7s ease forwards; }}
    .d1 {{ animation-delay:0.05s; }}
    .d2 {{ animation-delay:0.2s;  }}
    .d3 {{ animation-delay:0.35s; }}

    /* Page-level wrappers — applied via JS injection below */
    .page-fade  {{ opacity:0; animation: fadeSlideUp   0.6s ease forwards; }}
    .page-left  {{ opacity:0; animation: fadeSlideLeft 0.6s ease forwards; }}
    .page-right {{ opacity:0; animation: fadeSlideRight 0.6s ease forwards; }}
    .page-pop   {{ opacity:0; animation: popIn         0.5s ease forwards; }}

    /* Stagger children of animated containers */
    .page-fade  > *, .page-left > *, .page-right > * {{
        opacity:0;
        animation: fadeSlideUp 0.55s ease forwards;
    }}
    .page-fade  > *:nth-child(1) {{ animation-delay:0.1s; }}
    .page-fade  > *:nth-child(2) {{ animation-delay:0.22s; }}
    .page-fade  > *:nth-child(3) {{ animation-delay:0.34s; }}
    .page-fade  > *:nth-child(4) {{ animation-delay:0.46s; }}
    .page-fade  > *:nth-child(5) {{ animation-delay:0.58s; }}

    /* Metric cards pop in */
    [data-testid="metric-container"] {{
        opacity:0;
        animation: popIn 0.5s ease forwards;
    }}
    [data-testid="stHorizontalBlock"] [data-testid="metric-container"]:nth-child(1) {{ animation-delay:0.1s; }}
    [data-testid="stHorizontalBlock"] [data-testid="metric-container"]:nth-child(2) {{ animation-delay:0.22s; }}
    [data-testid="stHorizontalBlock"] [data-testid="metric-container"]:nth-child(3) {{ animation-delay:0.34s; }}
    [data-testid="stHorizontalBlock"] [data-testid="metric-container"]:nth-child(4) {{ animation-delay:0.46s; }}

    /* Charts fade in */
    [data-testid="stArrowVegaLiteChart"],
    .js-plotly-plot {{
        opacity:0;
        animation: fadeIn 0.8s ease 0.3s forwards;
    }}

    /* Dataframes slide up */
    [data-testid="stDataFrame"] {{
        opacity:0;
        animation: fadeSlideUp 0.6s ease 0.2s forwards;
    }}

    /* Sidebar nav items stagger in */
    [data-testid="stSidebar"] .stRadio label {{
        opacity:0;
        animation: fadeSlideLeft 0.4s ease forwards;
    }}
    [data-testid="stSidebar"] .stRadio label:nth-child(1) {{ animation-delay:0.1s; }}
    [data-testid="stSidebar"] .stRadio label:nth-child(2) {{ animation-delay:0.18s; }}
    [data-testid="stSidebar"] .stRadio label:nth-child(3) {{ animation-delay:0.26s; }}
    [data-testid="stSidebar"] .stRadio label:nth-child(4) {{ animation-delay:0.34s; }}
    [data-testid="stSidebar"] .stRadio label:nth-child(5) {{ animation-delay:0.42s; }}
    [data-testid="stSidebar"] .stRadio label:nth-child(6) {{ animation-delay:0.50s; }}

    /* Expander animate */
    [data-testid="stExpander"] {{
        opacity:0;
        animation: fadeSlideUp 0.6s ease 0.1s forwards;
    }}

    /* Input widgets slide up */
    [data-testid="stTextInput"],
    [data-testid="stNumberInput"],
    [data-testid="stSlider"],
    [data-testid="stTextArea"],
    [data-testid="stSelectbox"] {{
        opacity:0;
        animation: fadeSlideUp 0.5s ease forwards;
    }}

    /* Buttons pop */
    .stButton {{
        opacity:0;
        animation: popIn 0.45s ease 0.3s forwards;
    }}

    /* Page title */
    h1 {{
        opacity:0;
        animation: fadeSlideLeft 0.6s ease forwards !important;
    }}

    /* Subheaders */
    h2, h3 {{
        opacity:0;
        animation: fadeSlideUp 0.5s ease 0.15s forwards !important;
    }}

    /* Info / success / warning boxes */
    [data-testid="stAlert"] {{
        opacity:0;
        animation: fadeSlideUp 0.5s ease 0.2s forwards;
    }}
</style>
""", unsafe_allow_html=True)

# ================= SESSION =================
for k, v in [("auth", False), ("user", ""), ("username", ""), ("role", "")]:
    if k not in st.session_state:
        st.session_state[k] = v

# ================= AUTH SCREEN =================
if not st.session_state.auth:
    col1, col2 = st.columns([1.5, 1])

    with col1:
        st.markdown("""
        <div style='padding-top: 280px;'>
            <h1 class='hero-text animate d1'>DIABSENSE BY SUPRITHA</h1>
            <div class='animate d2' style='margin-top: 14px;'>
                <h3 style='color:white; font-size:1.4rem; font-weight:700;'>
                    Next-Generation Diabetes Risk Intelligence
                </h3>
            </div>
            <div class='animate d2' style='color:rgba(255,255,255,0.72); font-size:0.97rem; margin-top:14px; line-height:1.85;'>
                <p>
                    Diabetes is one of the fastest-growing chronic diseases worldwide, affecting millions of people
                    across all age groups. Early detection is the most powerful tool we have to prevent complications
                    such as heart disease, kidney failure, and vision loss.
                </p>
                <p style='margin-top:10px;'>
                    <strong style='color:#4facfe;'>DiabSense by Supritha</strong> is an intelligent clinical decision
                    support system that analyses key health indicators — including blood glucose, BMI, insulin levels,
                    and family history — to predict an individual's risk of developing Type 2 Diabetes.
                </p>
                <p style='margin-top:10px;'>
                    Built on the <strong style='color:#4facfe;'>Gaussian Naïve Bayes</strong> algorithm and trained on
                    real-world clinical data, this platform delivers fast, accurate, and explainable risk assessments
                    to support both patients and healthcare professionals in making informed decisions.
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        tab_login, tab_signup = st.tabs(["🔐 Login", "✨ Sign Up"])

        with tab_login:
            st.markdown("<br>", unsafe_allow_html=True)
            l_user = st.text_input("Username", key="l_user")
            l_pw   = st.text_input("Password", type="password", key="l_pw")
            if st.button("Login", use_container_width=True, key="btn_login"):
                if not l_user or not l_pw:
                    st.warning("Please enter username and password.")
                else:
                    ok, full_name, uname, role = login_user(l_user, l_pw)
                    if ok:
                        st.session_state.update(auth=True, user=full_name, username=uname, role=role)
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

        with tab_signup:
            st.markdown("<br>", unsafe_allow_html=True)
            s_name  = st.text_input("Full Name",        key="s_name",  placeholder="Dr. Jane Smith")
            s_user  = st.text_input("Username",          key="s_user",  placeholder="janesmith")
            s_email = st.text_input("Email",             key="s_email", placeholder="jane@hospital.com")
            s_pw    = st.text_input("Password",          key="s_pw",    type="password")
            s_pw2   = st.text_input("Confirm Password",  key="s_pw2",   type="password")
            if st.button("Create Account", use_container_width=True, key="btn_signup"):
                if not all([s_name, s_user, s_email, s_pw, s_pw2]):
                    st.warning("Please fill in all fields.")
                elif len(s_pw) < 6:
                    st.warning("Password must be at least 6 characters.")
                elif s_pw != s_pw2:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = register_user(s_name, s_user, s_email, s_pw)
                    if ok:
                        st.success(f"✅ {msg} Please switch to Login.")
                    else:
                        st.error(msg)
    st.stop()

# ================= SIDEBAR =================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2864/2864440.png", width=70)
    st.markdown(f"### 👤 {st.session_state.user}")
    st.caption(f"Role: {st.session_state.role}")
    st.divider()

    pages = ["🏠 Live Dashboard", "🧬 Risk Assessment", "📋 Health Log", "📊 My History", "📂 Dataset Explorer", "📬 Contact Us"]

    menu = st.radio("Navigation", pages, label_visibility="collapsed")
    st.divider()
    if st.button("🚪 Logout", use_container_width=True):
        for k in ["auth", "user", "username", "role"]:
            st.session_state[k] = "" if k != "auth" else False
        st.rerun()

# ================= LIVE DASHBOARD =================
if menu == "🏠 Live Dashboard":
    st.markdown("<h1 class='animate d1'>📊 Patient Performance Overview</h1>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Active Cases",   "1,204", "+12")
    with c2: st.metric("Avg Glucose",    "118 mg/dL", "-3%")
    with c3: st.metric("Risk Level",     "Medium", delta_color="inverse")
    with c4: st.metric("AI Confidence",  "76.6%", "Live Model")

    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Population Risk Distribution")
        df_pop = pd.DataFrame(np.random.randint(10, 100, size=(10, 4)),
                              columns=["Low", "Mild", "Moderate", "High"])
        fig = px.area(df_pop, color_discrete_sequence=["#00f2aa","#4facfe","#f7b731","#ff4d4d"])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="white", legend=dict(font=dict(color="white")))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Weekly Glucose Trend")
        days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        glucose_vals = np.random.randint(90, 160, 7)
        fig2 = px.line(x=days, y=glucose_vals, markers=True,
                       labels={"x": "Day", "y": "Glucose mg/dL"},
                       color_discrete_sequence=["#4facfe"])
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="white")
        st.plotly_chart(fig2, use_container_width=True)

    # Recent predictions mini-table
    st.subheader("🕒 Your Recent Assessments")
    hist = get_predictions(st.session_state.username)
    if not hist.empty:
        display = hist[["date","glucose","bmi","age","risk","probability"]].head(5).copy()
        display["probability"] = (display["probability"] * 100).round(1).astype(str) + "%"
        display["date"] = pd.to_datetime(display["date"]).dt.strftime("%d %b %Y %H:%M")
        st.dataframe(display, use_container_width=True, hide_index=True)
    else:
        st.info("No assessments yet. Head to Risk Assessment to get started.")

# ================= RISK ASSESSMENT =================
elif menu == "🧬 Risk Assessment":
    st.markdown("<h1 class='animate d1'>🧬 AI Risk Diagnostic</h1>", unsafe_allow_html=True)
    st.caption("Enter patient vitals below. The model uses Gaussian Naïve Bayes trained on 768 clinical records.")

    col_in, col_res = st.columns([1, 1])

    with col_in:
        st.subheader("Patient Vitals")
        pregnancies = st.slider("Pregnancies",              0, 17, 1)
        glucose     = st.slider("Blood Glucose (mg/dL)",   40, 300, 110)
        bp          = st.slider("Blood Pressure (mmHg)",   40, 180, 80)
        skin        = st.slider("Skin Thickness (mm)",      0,  99, 20)
        insulin     = st.slider("Insulin (μU/mL)",          0, 846, 80)
        bmi         = st.number_input("BMI",            10.0, 70.0, 25.0, step=0.1)
        dpf         = st.number_input("Diabetes Pedigree Function", 0.0, 2.5, 0.5, step=0.01)
        age         = st.slider("Age", 18, 100, 30)

        if st.button("🔬 Run Diagnostic", use_container_width=True):
            features = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])
            prob = model.predict_proba(features)[0][1]
            risk = "High" if prob >= 0.5 else "Low"
            save_prediction(st.session_state.username,
                            [pregnancies, glucose, bp, skin, insulin, bmi, dpf, age],
                            risk, prob)
            st.session_state.last_risk = risk
            st.session_state.last_prob = prob
            st.session_state.last_vitals = dict(Glucose=glucose, BP=bp, BMI=bmi, Age=age)

    with col_res:
        st.subheader("Diagnostic Result")
        if "last_risk" in st.session_state:
            risk  = st.session_state.last_risk
            prob  = st.session_state.last_prob
            color = "#ff4d4d" if risk == "High" else "#00f2aa"
            icon  = "⚠️" if risk == "High" else "✅"

            st.markdown(f"""
            <div style='text-align:center; padding:20px;'>
                <div style='font-size:4rem;'>{icon}</div>
                <div style='font-size:2.5rem; font-weight:800; color:{color};'>
                    {risk.upper()} RISK
                </div>
                <div style='font-size:1.2rem; color:rgba(255,255,255,0.7); margin-top:8px;'>
                    Diabetes Probability: <strong style='color:{color}'>{prob*100:.1f}%</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.progress(float(prob))

            if risk == "High":
                st.warning("⚠️ Recommend: Immediate clinical consultation, dietary adjustment, and glucose monitoring.")
            else:
                st.success("✅ Recommend: Maintain current lifestyle, annual screening advised.")

            # Radar chart of vitals
            vitals = st.session_state.last_vitals
            norm = {"Glucose": 300, "BP": 180, "BMI": 60, "Age": 100}
            vals_norm = [vitals[k]/norm[k] for k in vitals]
            cats = list(vitals.keys())
            fig_radar = go.Figure(go.Scatterpolar(
                r=vals_norm + [vals_norm[0]],
                theta=cats + [cats[0]],
                fill='toself',
                fillcolor='rgba(79,172,254,0.2)',
                line=dict(color='#4facfe', width=2)
            ))
            fig_radar.update_layout(
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(visible=True, range=[0,1], color="white"),
                    angularaxis=dict(color="white")
                ),
                paper_bgcolor="rgba(0,0,0,0)", font_color="white",
                showlegend=False, height=300
            )
            st.plotly_chart(fig_radar, use_container_width=True)
        else:
            st.info("ℹ️ Enter patient vitals and click Run Diagnostic.")

# ================= HEALTH LOG =================
elif menu == "📋 Health Log":
    st.markdown("<h1 class='animate d1'>📋 Health Log</h1>", unsafe_allow_html=True)
    st.caption("Track your daily health metrics over time.")

    with st.expander("➕ Add New Entry", expanded=True):
        lc1, lc2 = st.columns(2)
        with lc1:
            log_bp      = st.number_input("Blood Pressure (mmHg)", 40.0, 200.0, 80.0)
            log_hb      = st.number_input("Hemoglobin (g/dL)",      5.0,  20.0, 13.5)
        with lc2:
            log_glucose = st.number_input("Glucose (mg/dL)",       40.0, 400.0, 110.0)
            log_bmi     = st.number_input("BMI",                   10.0,  70.0,  22.0)
        log_notes = st.text_area("Notes (optional)", placeholder="Any symptoms, medications, or observations...")
        if st.button("💾 Save Entry", use_container_width=True):
            save_health_log(st.session_state.username, log_bp, log_hb, log_glucose, log_bmi, log_notes)
            st.success("✅ Health entry saved!")
            st.rerun()

    logs = get_health_logs(st.session_state.username)
    if not logs.empty:
        st.subheader("📈 Trends")
        logs["date"] = pd.to_datetime(logs["date"])

        tc1, tc2 = st.columns(2)
        with tc1:
            fig_g = px.line(logs, x="date", y="glucose", markers=True,
                            title="Glucose Over Time",
                            color_discrete_sequence=["#4facfe"])
            fig_g.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                font_color="white")
            st.plotly_chart(fig_g, use_container_width=True)
        with tc2:
            fig_b = px.line(logs, x="date", y="bmi", markers=True,
                            title="BMI Over Time",
                            color_discrete_sequence=["#00f2aa"])
            fig_b.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                font_color="white")
            st.plotly_chart(fig_b, use_container_width=True)

        st.subheader("📄 Log Entries")
        disp = logs[["date","bp","hb","glucose","bmi","notes"]].copy()
        disp["date"] = disp["date"].dt.strftime("%d %b %Y %H:%M")
        st.dataframe(disp, use_container_width=True, hide_index=True)
    else:
        st.info("No health logs yet. Add your first entry above!")

# ================= MY HISTORY =================
elif menu == "📊 My History":
    st.markdown("<h1 class='animate d1'>📊 My Prediction History</h1>", unsafe_allow_html=True)
    hist = get_predictions(st.session_state.username)

    if hist.empty:
        st.info("No predictions yet. Run a Risk Assessment first.")
    else:
        # Summary cards
        total   = len(hist)
        n_high  = (hist["risk"] == "High").sum()
        n_low   = (hist["risk"] == "Low").sum()
        avg_prob = hist["probability"].mean() * 100

        m1, m2, m3, m4 = st.columns(4)
        with m1: st.metric("Total Assessments", total)
        with m2: st.metric("High Risk",  n_high,  delta_color="inverse")
        with m3: st.metric("Low Risk",   n_low)
        with m4: st.metric("Avg Probability", f"{avg_prob:.1f}%")

        st.markdown("<br>", unsafe_allow_html=True)
        hc1, hc2 = st.columns(2)

        with hc1:
            # Risk distribution pie
            fig_pie = px.pie(values=[n_high, n_low], names=["High Risk","Low Risk"],
                             color_discrete_sequence=["#ff4d4d","#00f2aa"],
                             title="Risk Distribution")
            fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
            st.plotly_chart(fig_pie, use_container_width=True)

        with hc2:
            # Probability over time
            hist["date_dt"] = pd.to_datetime(hist["date"])
            fig_line = px.line(hist.sort_values("date_dt"), x="date_dt", y="probability",
                               markers=True, title="Risk Probability Over Time",
                               color_discrete_sequence=["#f7b731"])
            fig_line.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   font_color="white")
            st.plotly_chart(fig_line, use_container_width=True)

        st.subheader("Full Assessment Records")
        disp2 = hist[["date","glucose","bp","bmi","age","risk","probability"]].copy()
        disp2["probability"] = (disp2["probability"]*100).round(1).astype(str) + "%"
        disp2["date"] = pd.to_datetime(disp2["date"]).dt.strftime("%d %b %Y %H:%M")
        st.dataframe(disp2, use_container_width=True, hide_index=True)

# ================= DATASET EXPLORER =================
elif menu == "📂 Dataset Explorer":
    st.markdown("<h1 class='animate d1'>📂 Diabetes Dataset Explorer</h1>", unsafe_allow_html=True)
    st.caption("Explore the PIMA Indian Diabetes dataset used to train the model.")

    df_data = pd.read_csv("diabetes.csv")

    st.subheader("Dataset Overview")
    d1, d2, d3 = st.columns(3)
    with d1: st.metric("Total Records", len(df_data))
    with d2: st.metric("Diabetic", int(df_data["Outcome"].sum()))
    with d3: st.metric("Non-Diabetic", int((df_data["Outcome"] == 0).sum()))

    tab1, tab2, tab3 = st.tabs(["📊 Distributions", "🔗 Correlations", "📄 Raw Data"])

    with tab1:
        feature = st.selectbox("Select feature", df_data.columns[:-1])
        fig_hist = px.histogram(df_data, x=feature, color="Outcome",
                                color_discrete_map={0: "#4facfe", 1: "#ff4d4d"},
                                barmode="overlay", nbins=30,
                                labels={"Outcome": "Diabetic"},
                                title=f"{feature} by Outcome")
        fig_hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font_color="white")
        st.plotly_chart(fig_hist, use_container_width=True)

    with tab2:
        corr = df_data.corr()
        fig_heat = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                             title="Feature Correlation Heatmap")
        fig_heat.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
        st.plotly_chart(fig_heat, use_container_width=True)

    with tab3:
        st.dataframe(df_data, use_container_width=True, hide_index=True)
        st.caption(f"Showing all {len(df_data)} rows · 9 features")

# ================= ADMIN PANEL =================
elif menu == "📬 Contact Us":
    st.markdown("<h1 class='animate d1'>📬 Contact Us</h1>", unsafe_allow_html=True)
    st.caption("Have a question, feedback, or need support? We'd love to hear from you.")

    st.markdown("<br>", unsafe_allow_html=True)

    # Info cards row
    ci1, ci2, ci3 = st.columns(3)
    with ci1:
        st.markdown("""
        <div style='background:rgba(255,255,255,0.07);border-radius:16px;padding:24px;text-align:center;border:1px solid rgba(255,255,255,0.1);'>
            <div style='font-size:2rem;'>📧</div>
            <div style='color:white;font-weight:700;margin:8px 0 4px;'>Email Us</div>
            <div style='color:rgba(255,255,255,0.6);font-size:0.9rem;'>supritha@diabsense.ai</div>
        </div>
        """, unsafe_allow_html=True)
    with ci2:
        st.markdown("""
        <div style='background:rgba(255,255,255,0.07);border-radius:16px;padding:24px;text-align:center;border:1px solid rgba(255,255,255,0.1);'>
            <div style='font-size:2rem;'>📞</div>
            <div style='color:white;font-weight:700;margin:8px 0 4px;'>Call Us</div>
            <div style='color:rgba(255,255,255,0.6);font-size:0.9rem;'>+91 (800) 555-0199</div>
        </div>
        """, unsafe_allow_html=True)
    with ci3:
        st.markdown("""
        <div style='background:rgba(255,255,255,0.07);border-radius:16px;padding:24px;text-align:center;border:1px solid rgba(255,255,255,0.1);'>
            <div style='font-size:2rem;'>🕐</div>
            <div style='color:white;font-weight:700;margin:8px 0 4px;'>Support Hours</div>
            <div style='color:rgba(255,255,255,0.6);font-size:0.9rem;'>Mon–Fri, 9am–6pm IST</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Contact form
    st.subheader("✉️ Send us a Message")
    cf1, cf2 = st.columns(2)
    with cf1:
        c_name    = st.text_input("Your Name",    value=st.session_state.user, key="c_name")
    with cf2:
        c_subject = st.selectbox("Subject", [
            "General Inquiry", "Technical Support", "Report a Bug",
            "Feature Request", "Data & Privacy", "Other"
        ], key="c_subject")

    c_message = st.text_area("Message", height=160,
                              placeholder="Describe your question or issue in detail...",
                              key="c_message")

    if st.button("🚀 Send Message", use_container_width=True, key="btn_contact"):
        if not c_message.strip():
            st.warning("Please write a message before sending.")
        else:
            st.success(f"✅ Thanks {c_name}! Your message has been received. We'll get back to you within 24 hours.")
            st.balloons()

    st.markdown("<br>", unsafe_allow_html=True)
    st.divider()
    st.markdown("""
    <div style='text-align:center; color:rgba(255,255,255,0.4); font-size:0.85rem;'>
        DiabSense by Supritha &nbsp;·&nbsp; Powered by Gaussian Naïve Bayes &nbsp;·&nbsp; © 2026 DiabSense by Supritha Health Technologies
    </div>
    """, unsafe_allow_html=True)
