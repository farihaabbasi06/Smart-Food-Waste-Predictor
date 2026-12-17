"""Smart Food Waste Predictor - Streamlit app (version 2).

Uses the models trained in project.ipynb and saved in the model/ folder.
Run from the project root (the folder that contains model/):
    streamlit run app.py
"""
import json
import re
from datetime import date, timedelta
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_DIR = Path(__file__).parent / "model"
STORAGES = ["fridge", "freezer", "pantry"]
STORAGE_NAME = {"fridge": "Fridge", "freezer": "Freezer", "pantry": "Pantry"}
STORAGE_ICON = {"fridge": "❄️", "freezer": "🧊", "pantry": "🧺"}

# color = fills and stripes, text = readable text on white, soft = tinted badge bg
RISK = {
    "Low":    {"color": "#3E8E6A", "text": "#236345", "soft": "#E9F6EF", "verdict": "Fine for now"},
    "Medium": {"color": "#E0A526", "text": "#8F6000", "soft": "#FDF4DF", "verdict": "Plan to use it soon"},
    "High":   {"color": "#D2452F", "text": "#B32D19", "soft": "#FDECE9", "verdict": "Use it today"},
}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}
ZONES = [("Low", 0.0, 0.5), ("Medium", 0.5, 0.85), ("High", 0.85, 1.4)]   # share of shelf life used
SCALE = 1.4

st.set_page_config(page_title="Smart Food Waste Predictor", page_icon="🥬", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700;12..96,800&family=Figtree:wght@400;500;600;700&display=swap');

:root {
    color-scheme: light;
    --ink: #12302C;
    --muted: #526E68;
    --bg: #F1F6F3;
    --panel: #FFFFFF;
    --surface-soft: #F7FAF8;
    --line: #D4E2DB;
    --accent: #0E6B5C;
    --accent-dark: #0A4F44;
    --accent-soft: #E5F3EE;
    --shadow-sm: 0 2px 8px rgba(18, 48, 44, 0.05);
    --shadow-md: 0 10px 28px rgba(18, 48, 44, 0.07);
}

html, body, [class*="css"], .stApp {
    font-family: 'Figtree', system-ui, -apple-system, sans-serif;
    color: var(--ink) !important;
}

.stApp {
    background:
        radial-gradient(900px 420px at 8% -5%, rgba(62, 142, 106, 0.12), transparent 60%),
        radial-gradient(700px 360px at 95% 0%, rgba(14, 107, 92, 0.09), transparent 55%),
        var(--bg) !important;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { max-width: 1140px; padding-top: 2rem; padding-bottom: 3.5rem; }

h1, h2, h3, h4 {
    font-family: 'Bricolage Grotesque', sans-serif !important;
    color: var(--ink) !important;
    letter-spacing: -.015em;
}

/* Force light, high-contrast widget styling even if Streamlit runs in Dark Theme */
label,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] span,
.stMarkdown p,
.stMarkdown li {
    color: var(--ink) !important;
}

[data-testid="stWidgetLabel"] p {
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    margin-bottom: 0.25rem !important;
}

/* Text inputs, date inputs & selectboxes */
div[data-baseweb="input"],
div[data-baseweb="base-input"],
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1.5px solid var(--line) !important;
    border-radius: 10px !important;
    color: var(--ink) !important;
    box-shadow: 0 1px 2px rgba(18, 48, 44, 0.03) !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
}

div[data-baseweb="input"]:focus-within,
div[data-baseweb="select"] > div:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(14, 107, 92, 0.14) !important;
}

div[data-baseweb="input"] input,
div[data-baseweb="base-input"] input,
div[data-baseweb="select"] input,
div[data-baseweb="select"] span {
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
    background-color: transparent !important;
    font-weight: 500 !important;
}

div[data-baseweb="input"] input::placeholder {
    color: #849D97 !important;
    -webkit-text-fill-color: #849D97 !important;
}

div[data-baseweb="select"] svg,
div[data-testid="stDateInput"] svg {
    fill: var(--muted) !important;
    color: var(--muted) !important;
}

/* Dropdown popover list */
div[data-baseweb="popover"],
ul[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
    border: 1px solid var(--line) !important;
    border-radius: 10px !important;
    box-shadow: var(--shadow-md) !important;
}
ul[data-baseweb="menu"] li {
    color: var(--ink) !important;
    background-color: #FFFFFF !important;
}
ul[data-baseweb="menu"] li:hover,
ul[data-baseweb="menu"] li[aria-selected="true"] {
    background-color: var(--accent-soft) !important;
    color: var(--accent-dark) !important;
}

/* Radio buttons as clean tactile chips */
div[data-testid="stRadio"] > div[role="radiogroup"] {
    gap: 0.5rem !important;
    flex-wrap: wrap !important;
}
div[data-testid="stRadio"] label[data-baseweb="radio"] {
    background: #FFFFFF !important;
    border: 1.5px solid var(--line) !important;
    border-radius: 10px !important;
    padding: 0.45rem 0.9rem !important;
    margin: 0 !important;
    transition: all 0.16s ease;
}
div[data-testid="stRadio"] label[data-baseweb="radio"]:hover {
    border-color: var(--accent) !important;
    background: var(--surface-soft) !important;
}
div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
    background: var(--accent-soft) !important;
    border-color: var(--accent) !important;
}
div[data-testid="stRadio"] label[data-baseweb="radio"] p {
    color: var(--ink) !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
}
div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
    color: var(--accent-dark) !important;
}

/* Bordered Streamlit containers -> crisp cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--panel) !important;
    border: 1px solid var(--line) !important;
    border-radius: 16px !important;
    padding: 1.25rem 1.35rem !important;
    box-shadow: var(--shadow-sm) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 0.35rem;
    margin-bottom: 1rem;
}
.stTabs [data-baseweb="tab"] {
    font-weight: 700 !important;
    font-size: 0.94rem !important;
    color: var(--muted) !important;
    border-radius: 9px !important;
    padding: 0.5rem 1.1rem !important;
    border: none !important;
    background: transparent !important;
    transition: all 0.16s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--ink) !important;
    background: rgba(14, 107, 92, 0.06) !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background: var(--accent) !important;
    color: #FFFFFF !important;
    box-shadow: 0 2px 6px rgba(14, 107, 92, 0.25);
}
.stTabs [data-baseweb="tab"][aria-selected="true"] p {
    color: #FFFFFF !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}

/* Buttons */
div.stButton > button,
div.stDownloadButton > button {
    background: var(--accent) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--accent) !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    padding: 0.52rem 1.05rem !important;
    box-shadow: 0 2px 6px rgba(14, 107, 92, 0.18) !important;
    transition: all 0.16s ease !important;
    width: 100%;
}
div.stButton > button p,
div.stDownloadButton > button p {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}
div.stButton > button:hover,
div.stDownloadButton > button:hover {
    background: var(--accent-dark) !important;
    border-color: var(--accent-dark) !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(14, 107, 92, 0.24) !important;
}
div.stButton > button:disabled {
    opacity: 0.48 !important;
    transform: none !important;
    box-shadow: none !important;
}

/* Hero header */
.top {
    background: linear-gradient(135deg, #FFFFFF 0%, #F5FAF7 100%);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 1.65rem 2rem;
    margin-bottom: 1.4rem;
    box-shadow: var(--shadow-sm);
    position: relative;
    overflow: hidden;
}
.top::after {
    content: "";
    position: absolute;
    right: -40px;
    top: -40px;
    width: 200px;
    height: 200px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(62, 142, 106, 0.13) 0%, transparent 70%);
    pointer-events: none;
}
.eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--accent);
    background: var(--accent-soft);
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 0.65rem;
}
.top h1 {
    font-size: 2.45rem;
    font-weight: 800;
    margin: 0 0 0.45rem 0;
    line-height: 1.08;
    letter-spacing: -.025em;
}
.top p {
    max-width: 680px;
    font-size: 1.02rem;
    color: var(--muted) !important;
    margin: 0 0 0.55rem 0;
    line-height: 1.55;
}
.top .facts {
    font-size: 0.86rem;
    color: #5E7B75 !important;
    margin: 0;
    font-weight: 500;
}

.card-kicker {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin-bottom: 0.55rem;
}

/* Main prediction panel */
.panel {
    background: var(--panel);
    border: 1px solid var(--line);
    border-top: 6px solid var(--s);
    border-radius: 16px;
    padding: 26px 28px;
    box-shadow: var(--shadow-md);
}
.panel.empty {
    border-top-color: var(--line);
    box-shadow: var(--shadow-sm);
    text-align: center;
    padding: 44px 28px;
}
.verdict-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
}
.verdict {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-weight: 800;
    font-size: 2.15rem;
    line-height: 1.1;
    color: var(--c);
}
.risk-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
    background: var(--soft);
    color: var(--c);
    border: 1px solid rgba(0, 0, 0, 0.05);
}
.risk-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--s);
}
.what {
    margin: 8px 0 18px 0;
    color: var(--muted);
    line-height: 1.5;
    font-size: 0.98rem;
}

/* 3-column stats grid (prevents awkward wrapping) */
.figs {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-top: 10px;
}
.fig {
    background: var(--surface-soft);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 14px 15px;
}
.fig b {
    display: block;
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.85rem;
    font-weight: 800;
    line-height: 1.1;
    color: var(--ink);
    margin-bottom: 4px;
}
.fig span {
    display: block;
    font-size: 0.82rem;
    color: var(--muted);
    line-height: 1.35;
}

.votes {
    margin-top: 18px;
    padding: 12px 14px;
    background: var(--surface-soft);
    border: 1px solid var(--line);
    border-radius: 10px;
    font-size: 0.88rem;
    color: var(--muted);
    line-height: 1.5;
    display: flex;
    flex-direction: column;
    gap: 8px;
}
.vote-tags {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
}
.vote-tag {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--ink);
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 2px 10px;
}

/* Zone timeline bar */
.zones { position: relative; padding: 20px 0 28px 0; }
.segs {
    display: flex;
    height: 30px;
    border-radius: 9px;
    overflow: hidden;
    box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.06);
}
.seg {
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.8rem;
    font-weight: 700;
    color: #fff;
    letter-spacing: 0.01em;
}
.seg:nth-child(2) { color: var(--ink); }
.pin {
    position: absolute;
    top: 8px;
    width: 4px;
    height: 46px;
    margin-left: -2px;
    background: var(--ink);
    border-radius: 2px;
    box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.75);
}
.pin::before {
    content: "";
    position: absolute;
    top: -5px;
    left: -5px;
    width: 14px;
    height: 14px;
    border-radius: 50%;
    background: var(--ink);
    border: 2px solid #FFFFFF;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.25);
}
.endtick {
    position: absolute;
    top: 20px;
    height: 30px;
    border-left: 2px dashed var(--ink);
    opacity: 0.55;
}
.endlbl {
    position: absolute;
    top: 56px;
    transform: translateX(-50%);
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--muted);
    white-space: nowrap;
}
.zones.compact { padding: 12px 0 4px 0; }
.compact .segs { height: 10px; border-radius: 5px; }
.compact .pin { top: 6px; height: 22px; width: 3px; margin-left: -1.5px; box-shadow: none; }
.compact .pin::before { display: none; }
.compact .endtick { top: 12px; height: 10px; }

/* Kitchen summary counters & item cards */
.count {
    background: var(--panel);
    border: 1px solid var(--line);
    border-top: 4px solid var(--s);
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 14px;
    box-shadow: var(--shadow-sm);
}
.count b {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.9rem;
    font-weight: 800;
    color: var(--c);
    display: block;
    line-height: 1.1;
}
.count span {
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--muted);
}

.item {
    background: var(--panel);
    border: 1px solid var(--line);
    border-left: 6px solid var(--s);
    border-radius: 12px;
    padding: 14px 18px 10px 18px;
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 2px 20px;
    align-items: center;
    box-shadow: var(--shadow-sm);
    margin-bottom: 8px;
}
.item .nm {
    font-weight: 700;
    font-size: 1.03rem;
    color: var(--ink);
}
.item .mt {
    font-size: 0.85rem;
    color: var(--muted);
    margin-top: 2px;
}
.item .rt { text-align: right; }
.item .rt b {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.55rem;
    font-weight: 800;
    color: var(--c);
}
.item .bar { grid-column: 1 / -1; }
.badge-chip {
    display: inline-block;
    padding: 1px 8px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    background: var(--soft);
    color: var(--c);
    margin-top: 2px;
}

/* About tab cards */
.about-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin: 0.5rem 0 1.4rem 0;
}
.about-card {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: var(--shadow-sm);
}
.about-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 26px;
    height: 26px;
    border-radius: 50%;
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 800;
    font-size: 0.84rem;
    margin-bottom: 8px;
}
.about-card h5 {
    font-family: 'Bricolage Grotesque', sans-serif;
    margin: 0 0 6px 0;
    font-size: 1.02rem;
    color: var(--ink);
}
.about-card p {
    margin: 0;
    font-size: 0.89rem;
    color: var(--muted);
    line-height: 1.5;
}
.metric-val {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.9rem;
    font-weight: 800;
    color: var(--accent);
    line-height: 1.1;
    margin-bottom: 4px;
}
.limits-box {
    background: #FFFDF7;
    border: 1px solid #EADCB8;
    border-left: 5px solid #E0A526;
    border-radius: 12px;
    padding: 16px 20px;
    margin-top: 0.5rem;
}
.limits-box ul {
    margin: 0;
    padding-left: 1.15rem;
    color: var(--ink);
    font-size: 0.92rem;
    line-height: 1.6;
}
.limits-box li + li { margin-top: 6px; }

.note {
    font-size: 0.84rem;
    color: var(--muted);
    margin-top: 28px;
    padding: 12px 16px;
    background: rgba(255, 255, 255, 0.7);
    border: 1px solid var(--line);
    border-radius: 10px;
    max-width: 780px;
    line-height: 1.5;
}

@media (max-width: 780px) {
    .top { padding: 1.25rem 1.3rem; }
    .top h1 { font-size: 1.9rem; }
    .figs, .about-grid { grid-template-columns: 1fr; }
}
</style>
""",
    unsafe_allow_html=True,
)


def h(s):
    """Join HTML lines so Markdown never treats indented lines as code blocks."""
    return "".join(line.strip() for line in s.splitlines())


# ------------------------------------------------------------ model loading
@st.cache_resource
def load_assets():
    info = json.load(open(MODEL_DIR / "model_info.json"))
    classifiers = {
        "Decision Tree": joblib.load(MODEL_DIR / "risk_decision_tree.pkl"),
        "KNN": joblib.load(MODEL_DIR / "risk_knn.pkl"),
    }
    lr = joblib.load(MODEL_DIR / "remaining_days_linear.pkl")
    fk = pd.read_csv(MODEL_DIR / "foodkeeper_lookup.csv")
    return info, classifiers, lr, fk


try:
    INFO, CLASSIFIERS, LR, FK = load_assets()
except Exception as e:
    st.error(f"Could not load the model folder: {e}")
    st.info("Run this app from the project root (the folder that contains model/), "
            "inside the same virtual environment you trained in.")
    st.stop()

SHELF_COL = INFO["shelf_columns"]
M = INFO["metrics"]

# One row per FoodKeeper food, labelled "Name (subtitle)"
FOODS = FK.copy()
_sub = FOODS["Name_subtitle"].fillna("").astype(str)
FOODS["label"] = np.where(_sub != "", FOODS["Name"] + " (" + _sub + ")", FOODS["Name"])
_dup = FOODS["label"].duplicated(keep=False)
FOODS.loc[_dup, "label"] = FOODS.loc[_dup, "label"] + " #" + FOODS.loc[_dup, "ID"].astype(str)
FOODS = FOODS.sort_values("label").set_index("label")


def pretty(label):
    return re.sub(r" #\d+$", "", label)


def storages_for(row):
    return [s for s in STORAGES if pd.notna(row[SHELF_COL[s]])]


def find_food(name, storage):
    q = name.lower()
    ok = FOODS[FOODS[SHELF_COL[storage]].notna()]
    names = ok["Name"].str.lower()
    for hit in (ok[names == q], ok[names.str.startswith(q)]):
        if len(hit):
            return hit.index[0]
    return None


def predict(row, storage, purchase_date):
    """Same features the models were trained on in project.ipynb."""
    shelf = float(row[SHELF_COL[storage]])
    days = max((date.today() - purchase_date).days, 0)
    x = pd.DataFrame([{
        "days_stored": days, "shelf_life_days": shelf, "nova_group": np.nan,
        "pct_used": days / shelf, "nominal_days_left": shelf - days,
        "storage_condition": storage, "fk_category": row["fk_category"],
        "nutriscore_grade": "unknown",
    }])
    votes = {name: m.predict(x)[0] for name, m in CLASSIFIERS.items()}
    left = round(max(float(LR.predict(x)[0]), 0), 1)
    return {"days": days, "shelf": shelf, "pct": days / shelf, "left": left, "votes": votes}


def plural(n, word):
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def zonebar(pct, risk, compact=False):
    pos = min(max(pct, 0), SCALE) / SCALE * 100
    end = 1 / SCALE * 100
    segs = ""
    for name, lo, hi in ZONES:
        width = (hi - lo) / SCALE * 100
        opacity = 1 if name == risk else 0.28
        text = "" if compact else name
        segs += (f'<div class="seg" style="width:{width:.2f}%;background:{RISK[name]["color"]};'
                 f'opacity:{opacity}">{text}</div>')
    tail = "" if compact else f'<div class="endlbl" style="left:{end:.2f}%">shelf life ends</div>'
    cls = "zones compact" if compact else "zones"
    return (f'<div class="{cls}"><div class="segs">{segs}</div>'
            f'<div class="endtick" style="left:{end:.2f}%"></div>'
            f'<div class="pin" style="left:{pos:.2f}%"></div>{tail}</div>')


def use_by(left):
    if left >= 365:
        return f"in about {left / 365:.1f} years"
    return "around " + (date.today() + timedelta(days=round(left))).strftime("%a %d %b")


def food_picker(prefix):
    """Search box, food list, then only the storage places FoodKeeper has data for."""
    q = st.text_input("Search for a food", key=f"{prefix}_q", placeholder="for example milk, apple, tofu").strip()
    labels = FOODS.index.tolist()
    if q:
        labels = [l for l in labels if q.lower() in l.lower()]
    if not labels:
        st.warning("No food matches that. Try a shorter word, like 'chick' for chicken.")
        return None, None, None
    label = st.selectbox("Food", labels, format_func=pretty, key=f"{prefix}_food")
    row = FOODS.loc[label]
    storage = st.radio(
        "Where do you keep it?",
        storages_for(row),
        format_func=lambda s: f"{STORAGE_ICON[s]} {STORAGE_NAME[s]}",
        horizontal=True,
        key=f"{prefix}_st_{label}",
    )
    return label, row, storage


# -------------------------------------------------------------------- page
st.markdown(
    h("""
<div class="top">
<div class="eyebrow">🥬 Freshness &amp; Shelf-Life Assistant</div>
<h1>Smart Food Waste Predictor</h1>
<p>Pick a food, say when you bought it and where you keep it. You get its spoilage risk and the days left, so you can eat it before it goes bad.</p>
<p class="facts">Built on USDA FoodKeeper shelf-life data and 55,000 Open Food Facts products.</p>
</div>"""),
    unsafe_allow_html=True,
)

if "kitchen" not in st.session_state:
    st.session_state.kitchen = []
    st.session_state.next_id = 1

tab1, tab2, tab3 = st.tabs(["Check one food", "My kitchen", "About the models"])

# ------------------------------------------------------------ tab 1: one food
with tab1:
    left_col, right_col = st.columns([1, 1.35], gap="large")
    with left_col:
        with st.container(border=True):
            st.markdown('<div class="card-kicker">Food details</div>', unsafe_allow_html=True)
            label, row, storage = food_picker("one")
            bought = st.date_input("Date of purchase", value=date.today(), max_value=date.today(), key="one_date")

    with right_col:
        if label is None:
            st.markdown(
                h('<div class="panel empty" style="--s:#D4E2DB">'
                  '<div class="verdict" style="color:#12302C;font-size:1.65rem">No food selected</div>'
                  '<div class="what" style="margin-bottom:0">Search for a food on the left to inspect its spoilage risk and remaining shelf life.</div>'
                  '</div>'),
                unsafe_allow_html=True,
            )
        else:
            r = predict(row, storage, bought)
            risk = r["votes"]["Decision Tree"]
            c = RISK[risk]
            if r["votes"]["Decision Tree"] == r["votes"]["KNN"]:
                agree = f'Both models agree: {r["votes"]["Decision Tree"].lower()} risk.'
            else:
                agree = (f'The Decision Tree says {r["votes"]["Decision Tree"].lower()} risk and KNN says '
                         f'{r["votes"]["KNN"].lower()} risk. This food is close to a risk boundary.')
            st.markdown(
                h(f"""
<div class="panel" style="--s:{c['color']}; --c:{c['text']}; --soft:{c['soft']}">
<div class="verdict-row">
<div class="verdict">{c['verdict']}</div>
<div class="risk-pill"><span class="risk-dot"></span>{risk} risk</div>
</div>
<div class="what">{escape(pretty(label))} in the {STORAGE_NAME[storage].lower()}, bought {plural(r['days'], 'day')} ago.</div>
{zonebar(r['pct'], risk)}
<div class="figs">
<div class="fig"><b style="color:{c['text']}">{r['left']:g}</b><span>days left, used by {use_by(r['left'])}</span></div>
<div class="fig"><b>{min(r['pct'], 9.99) * 100:.0f}%</b><span>of shelf life used</span></div>
<div class="fig"><b>{r['shelf']:g}</b><span>days typical shelf life</span></div>
</div>
<div class="votes">
<div>{agree}</div>
<div class="vote-tags">
<span class="vote-tag">Decision Tree: {escape(str(r["votes"]["Decision Tree"]))}</span>
<span class="vote-tag">KNN: {escape(str(r["votes"]["KNN"]))}</span>
</div>
</div>
</div>"""),
                unsafe_allow_html=True,
            )

# ------------------------------------------------------------- tab 2: kitchen
with tab2:
    add_col, list_col = st.columns([1, 1.5], gap="large")
    with add_col:
        with st.container(border=True):
            st.markdown("#### Add what you have")
            k_label, k_row, k_storage = food_picker("kit")
            k_date = st.date_input("Date of purchase", value=date.today(), max_value=date.today(), key="kit_date")
            k_model = st.selectbox("Risk model", list(CLASSIFIERS), key="kit_model")
            st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
            b1, b2, b3 = st.columns(3)
            if b1.button("Add item", key="add", disabled=k_label is None):
                st.session_state.kitchen.append({"id": st.session_state.next_id, "label": k_label,
                                                 "storage": k_storage, "date": k_date})
                st.session_state.next_id += 1
            if b2.button("Load sample", key="sample"):
                today = date.today()
                for name, storage_, ago in [("Tofu", "fridge", 10), ("Broccoli", "fridge", 4), ("Eggs", "fridge", 20),
                                            ("Bacon", "fridge", 3), ("Peanut butter", "pantry", 100),
                                            ("Ice cream", "freezer", 60)]:
                    lab = find_food(name, storage_)
                    if lab:
                        st.session_state.kitchen.append({"id": st.session_state.next_id, "label": lab,
                                                         "storage": storage_, "date": today - timedelta(days=ago)})
                        st.session_state.next_id += 1
            if b3.button("Clear all", key="clear"):
                st.session_state.kitchen = []

    with list_col:
        st.markdown("#### Use these first")
        items = st.session_state.kitchen
        if not items:
            st.markdown(
                h('<div class="panel empty" style="--s:#D4E2DB">'
                  '<div class="verdict" style="color:#12302C;font-size:1.5rem">Your kitchen is empty</div>'
                  '<div class="what" style="margin-bottom:0">Add what is in your fridge, freezer and pantry, or press Load sample to see how the list works.</div>'
                  '</div>'),
                unsafe_allow_html=True,
            )
        else:
            rows = []
            for it in items:
                r = predict(FOODS.loc[it["label"]], it["storage"], it["date"])
                rows.append({**it, **r, "risk": r["votes"][k_model]})
            rows.sort(key=lambda x: (RISK_ORDER[x["risk"]], x["left"]))

            cols = st.columns(3)
            for col, name in zip(cols, ["High", "Medium", "Low"]):
                n = sum(1 for x in rows if x["risk"] == name)
                col.markdown(
                    h(f'<div class="count" style="--s:{RISK[name]["color"]};--c:{RISK[name]["text"]}">'
                      f'<b>{n}</b><span>{name} risk</span></div>'),
                    unsafe_allow_html=True,
                )

            for x in rows:
                c = RISK[x["risk"]]
                card, rm = st.columns([8, 1.4])
                card.markdown(
                    h(f"""
<div class="item" style="--s:{c['color']}; --c:{c['text']}; --soft:{c['soft']}">
<div><div class="nm">{escape(pretty(x['label']))}</div>
<div class="mt">{STORAGE_ICON[x['storage']]} {STORAGE_NAME[x['storage']]} · bought {plural(x['days'], 'day')} ago · {min(x['pct'], 9.99) * 100:.0f}% of shelf life used</div></div>
<div class="rt"><b>{x['left']:g}</b> <span class="mt">days left</span><div><span class="badge-chip">{c['verdict']}</span></div></div>
<div class="bar">{zonebar(x['pct'], x['risk'], compact=True)}</div>
</div>"""),
                    unsafe_allow_html=True,
                )
                rm.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
                if rm.button("Remove", key=f"rm_{x['id']}"):
                    st.session_state.kitchen = [i for i in items if i["id"] != x["id"]]
                    (st.rerun if hasattr(st, "rerun") else st.experimental_rerun)()

            out = pd.DataFrame([{"food": pretty(x["label"]), "storage": x["storage"], "bought": x["date"],
                                 "risk": x["risk"], "days_left": x["left"],
                                 "shelf_life_used_pct": round(x["pct"] * 100)} for x in rows])
            st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
            st.download_button("Download list as CSV", out.to_csv(index=False).encode("utf-8"),
                               file_name="use_soon_list.csv", mime="text/csv")

# ------------------------------------------------------------- tab 3: about
with tab3:
    st.markdown("#### How it works")
    st.markdown(
        h("""
<div class="about-grid">
<div class="about-card">
<div class="about-num">1</div>
<h5>Pick a food &amp; storage</h5>
<p>Its typical shelf life for the place you keep it comes directly from USDA FoodKeeper guidelines.</p>
</div>
<div class="about-card">
<div class="about-num">2</div>
<h5>Measure elapsed time</h5>
<p>The app calculates how many days have passed since purchase and what share of the shelf life is used.</p>
</div>
<div class="about-card">
<div class="about-num">3</div>
<h5>Predict risk &amp; days left</h5>
<p>Two classifiers (Decision Tree and KNN) predict the risk level, and Linear Regression estimates days left.</p>
</div>
</div>"""),
        unsafe_allow_html=True,
    )

    st.markdown("#### Model results on the held-out 20% test set")
    st.markdown(
        h(f"""
<div class="about-grid">
<div class="about-card">
<div class="card-kicker">Decision Tree</div>
<div class="metric-val">{M['decision_tree_accuracy']:.1%}</div>
<p>Accuracy predicting Low, Medium or High risk.</p>
</div>
<div class="about-card">
<div class="card-kicker">KNN</div>
<div class="metric-val">{M['knn_accuracy']:.1%}</div>
<p>Accuracy predicting Low, Medium or High risk.</p>
</div>
<div class="about-card">
<div class="card-kicker">Linear Regression</div>
<div class="metric-val">{M['linear_regression_mae_days']} days</div>
<p>Average error predicting days left (R² {M['linear_regression_r2']}).</p>
</div>
</div>"""),
        unsafe_allow_html=True,
    )

    st.markdown("#### Limits you should know about")
    st.markdown(
        h("""
<div class="limits-box">
<ul>
<li>The training labels were simulated from FoodKeeper shelf-life values with random variation. No dataset records how long real products lasted, so the accuracy shows the models learned that relationship, not real-world spoilage.</li>
<li>Only foods listed in FoodKeeper can be predicted, and only for the storage places FoodKeeper gives a number for.</li>
<li>Some common foods, like regular milk in the fridge, only have use-by-date guidance in FoodKeeper, so they have no day count.</li>
</ul>
</div>"""),
        unsafe_allow_html=True,
    )

st.markdown(
    "<div class='note'>Predictions are estimates from shelf-life guidelines. Always check smell and appearance before eating.</div>",
    unsafe_allow_html=True,
)
