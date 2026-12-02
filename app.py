from threat_intel import check_threat_intelligence
from xai_explainer import explain_prediction
import base64
import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import math
import re
import time
from collections import Counter
from urllib.parse import urlparse
import plotly.graph_objects as go
import plotly.express as px
from sklearn.base import BaseEstimator, TransformerMixin
import database

# --- ICÔNES SVG FLAT MONOCHROMES ---
SVG_SCAN_ML = """
<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#F9FAFB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle; margin-right:10px; margin-bottom:3px;">
  <path d="M3 7V5a2 2 0 0 1 2-2h2"/>
  <path d="M17 3h2a2 2 0 0 1 2 2v2"/>
  <path d="M21 17v2a2 2 0 0 1-2 2h-2"/>
  <path d="M7 21H5a2 2 0 0 1-2-2v-2"/>
  <circle cx="12" cy="8" r="1.5"/>
  <circle cx="8.5" cy="15" r="1.5"/>
  <circle cx="15.5" cy="15" r="1.5"/>
  <path d="M11 9.2 9.3 13.7"/>
  <path d="M13 9.2 14.7 13.7"/>
  <path d="M10 15h4"/>
</svg>
"""

SVG_BRAIN = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#00E5FF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle; margin-right:8px; margin-bottom:2px;">
  <rect x="4" y="4" width="16" height="16" rx="2"/>
  <rect x="9" y="9" width="6" height="6"/>
  <path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/>
  <path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>
</svg>
"""

SVG_ALERT = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#F9FAFB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle; margin-right:8px; margin-bottom:2px;">
  <circle cx="12" cy="12" r="10"/>
  <line x1="12" y1="8" x2="12" y2="12"/>
  <line x1="12" y1="16" x2="12.01" y2="16"/>
</svg>
"""

SVG_CHECK = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#F9FAFB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle; margin-right:8px; margin-bottom:2px;">
  <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>
  <polyline points="22 4 12 14.01 9 11.01"/>
</svg>
"""

# --- FONCTIONS & CLASSE REQUISES PAR LE MODÈLE SÉRIALISÉ ---
def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())

def max_consecutive_consonants(s: str) -> int:
    consonants = set("bcdfghjklmnpqrstvwxyz")
    max_c, curr_c = 0, 0
    for char in s.lower():
        if char in consonants:
            curr_c += 1
            max_c = max(max_c, curr_c)
        else:
            curr_c = 0
    return max_c

class LexicalFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        features = []
        vowels = set("aeiou")
        digits = set("0123456789")
        for domain in X:
            d = str(domain).lower().strip()
            parts = d.split(".")
            sld = parts[-2] if len(parts) >= 2 else parts[0]
            len_sld = len(sld)
            features.append([
                len(d),
                len_sld,
                shannon_entropy(sld),
                max(0, len(parts) - 2),
                (sum(1 for c in sld if c in digits) / len_sld) if len_sld > 0 else 0.0,
                (sum(1 for c in sld if c in vowels) / len_sld) if len_sld > 0 else 0.0,
                d.count("-"),
                max_consecutive_consonants(sld),
            ])
        return np.array(features)

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="DomainScan ML | Threat Intelligence",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- INITIALISATION DES ÉTATS DE SESSION ---
if "edit_history" not in st.session_state:
    st.session_state.edit_history = False
if "select_all_rows" not in st.session_state:
    st.session_state.select_all_rows = False
if "delete_msg" not in st.session_state:
    st.session_state.delete_msg = ""

# --- CSS PERSONNALISÉ STYLE SOC ---
CSS_STYLE = """
<style>
    [data-testid="stHeaderActionElements"],
    .stMarkdown h1 a, .stMarkdown h2 a, .stMarkdown h3 a {
        display: none !important;
    }
    .stApp { background-color: #060E1E; color: #F9FAFB; }
    .soc-header {
        background: linear-gradient(90deg, #09162E 0%, #0F264D 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        border: 1px solid rgba(0, 229, 255, 0.28);
        margin-bottom: 1.5rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .soc-title { font-size: 1.8rem; font-weight: 800; color: #F9FAFB; margin: 0; display: flex; align-items: center; }
    .soc-subtitle { color: #9CA3AF; font-size: 0.95rem; margin-top: 0.25rem; }
    .status-card {
        padding: 1.4rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .status-safe { background-color: rgba(16, 185, 129, 0.12); border-color: #10B981; color: #D1FAE5; }
    .status-suspicious { background-color: rgba(245, 158, 11, 0.12); border-color: #F59E0B; color: #FEF3C7; }
    .status-malicious { background-color: rgba(239, 68, 68, 0.12); border-color: #EF4444; color: #FEE2E2; }
    .status-invalid { background-color: rgba(249, 115, 22, 0.15); border-color: #F97316; color: #FFEDD5; }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.8rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .badge-safe { background-color: #10B981; color: #064E3B; }
    .badge-suspicious { background-color: #F59E0B; color: #451A03; }
    .badge-malicious { background-color: #EF4444; color: #450A0A; }
    .badge-invalid { background-color: #F97316; color: #431407; }
    .metric-box {
        background-color: #09162E;
        border: 1px solid rgba(0, 229, 255, 0.28);
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .metric-label { color: #9CA3AF; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .metric-val { color: #F9FAFB; font-size: 1.4rem; font-weight: 700; margin-top: 0.25rem; }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #00E5FF 0%, #10B981 100%);
    }
    div[data-testid="stVerticalBlock"]:has(#history-table-zone) button[kind="secondary"] {
        background: rgba(11, 33, 69, 0.75);
        color: #F9FAFB !important;
        border: 1px solid rgba(0, 229, 255, 0.3);
        border-radius: 8px;
        padding: 0.2rem 0.55rem;
        min-height: 2rem;
        opacity: 0.55;
        transition: opacity 0.2s ease, transform 0.2s ease, border-color 0.2s ease;
    }
    div[data-testid="stVerticalBlock"]:has(#history-table-zone):hover button[kind="secondary"] {
        opacity: 1;
        border-color: #00E5FF;
        transform: scale(1.05);
    }
    div[data-testid="stTextInput"] div[data-baseweb="input"],
    div[data-testid="stTextInput"] div[data-baseweb="base-input"] {
        background-color: #071329 !important;
        border: 1px solid rgba(0, 229, 255, 0.4) !important;
        border-radius: 10px !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within {
        border-color: #00E5FF !important;
        box-shadow: 0 0 14px rgba(0, 229, 255, 0.35) !important;
    }
    div[data-testid="stTextInput"] input {
        background-color: #071329 !important;
        color: #F8FAFC !important;
        -webkit-text-fill-color: #F8FAFC !important;
    }
    div[data-testid="stTextInput"] input::placeholder {
        color: #94A3B8 !important;
        -webkit-text-fill-color: #94A3B8 !important;
    }
    div[data-testid="stFormSubmitButton"] button {
        background: linear-gradient(135deg, #0284C7 0%, #00E5FF 100%) !important;
        color: #041024 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 15px rgba(0, 229, 255, 0.3);
        transition: transform 0.15s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stFormSubmitButton"] button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(0, 229, 255, 0.45);
    }
    button[data-baseweb="tab"] {
        background-color: rgba(9, 22, 46, 0.7) !important;
        color: #94A3B8 !important;
        border-radius: 8px 8px 0 0 !important;
        font-weight: 700 !important;
        padding: 0.6rem 1.2rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #F9FAFB !important;
        border-bottom: 2px solid #00E5FF !important;
        background-color: rgba(15, 38, 77, 0.85) !important;
    }
    button span[data-testid="stIconMaterial"] {
        color: inherit !important;
    }
</style>
"""
st.markdown(CSS_STYLE, unsafe_allow_html=True)

# --- CHARGEMENT DE L'ARRIÈRE-PLAN CYBER ---
def load_background_base64() -> tuple[str, str]:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    assets_dir = os.path.join(base_dir, "assets")
    if not os.path.exists(assets_dir):
        return "", ""
    for fname in os.listdir(assets_dir):
        if fname.lower().endswith((".webp", ".png", ".jpg", ".jpeg")):
            fpath = os.path.join(assets_dir, fname)
            if fname.lower().endswith(".webp"):
                mime = "image/webp"
            elif fname.lower().endswith(".png"):
                mime = "image/png"
            else:
                mime = "image/jpeg"
            with open(fpath, "rb") as f:
                return base64.b64encode(f.read()).decode(), mime
    return "", ""

bg_base64, bg_mime = load_background_base64()

if bg_base64:
    st.markdown(
        f"""
        <style>
        .stApp, [data-testid="stAppViewContainer"] {{
            background-image: linear-gradient(rgba(6, 14, 30, 0.76), rgba(6, 14, 30, 0.84)),
                              url("data:{bg_mime};base64,{bg_base64}") !important;
            background-size: cover !important;
            background-position: center !important;
            background-repeat: no-repeat !important;
            background-attachment: fixed !important;
        }}
        [data-testid="stHeader"] {{
            background: rgba(0, 0, 0, 0) !important;
        }}
        .soc-header, .metric-box {{
            background: rgba(9, 22, 46, 0.78) !important;
            backdrop-filter: blur(10px);
        }}
        </style>
        """,
        unsafe_allow_html=True
    )
else:
    st.warning("Aucune image trouvée dans le dossier `assets/`. Placez `bg_cyber.webp` dans `domain_shield_app/assets/`.")

# --- INITIALISATION BASE SQLITE & CHARGEMENT MODÈLE ---
database.init_db()

@st.cache_resource
def load_model():
    return joblib.load("models/best_domain_detector.pkl")

model = load_model()

# --- VALIDATION & EXTRACTION D'URL / DOMAINE ---
DOMAIN_REGEX = re.compile(
    r"^(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,24}$"
)

def validate_and_extract_domain(url_input: str):
    raw = url_input.strip().lower()
    if not raw or " " in raw:
        return None
    if "://" in raw and not raw.startswith(("http://", "https://")):
        return None
    raw_to_parse = raw if raw.startswith(("http://", "https://")) else "http://" + raw
    try:
        parsed = urlparse(raw_to_parse)
        domain = parsed.hostname or ""
        if domain.startswith("www."):
            domain = domain[4:]
        if not domain or not DOMAIN_REGEX.match(domain):
            return None
        return domain
    except Exception:
        return None

# --- GRAPHIQUES ---
def create_risk_gauge(risk_score: float):
    bar_color = "#10B981" if risk_score < 35 else ("#F59E0B" if risk_score < 70 else "#EF4444")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_score,
        number={'suffix': "%", 'font': {'size': 36, 'color': '#F9FAFB'}},
        title={'text': "Score de Risque IA", 'font': {'size': 15, 'color': '#9CA3AF'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#4B5563"},
            'bar': {'color': bar_color},
            'bgcolor': "#1F2937",
            'borderwidth': 0,
            'steps': [
                {'range': [0, 35], 'color': 'rgba(16, 185, 129, 0.15)'},
                {'range': [35, 70], 'color': 'rgba(245, 158, 11, 0.15)'},
                {'range': [70, 100], 'color': 'rgba(239, 68, 68, 0.15)'}
            ],
        }
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=240, margin=dict(l=20, r=20, t=40, b=10))
    return fig

def create_features_radar(feats: np.ndarray):
    categories = ['Entropie SLD (x20)', 'Longueur (x2)', 'Ratio Chiffres (%)', 'Consonnes Max (x10)', 'Sous-domaines (x25)']
    values = [
        min(feats[2] * 20, 100),
        min(feats[0] * 2, 100),
        min(feats[4] * 100, 100),
        min(feats[7] * 10, 100),
        min(feats[3] * 25, 100)
    ]
    fig = go.Figure(data=go.Scatterpolar(
        r=values, theta=categories, fill='toself',
        line_color='#00E5FF', fillcolor='rgba(0, 229, 255, 0.2)'
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="#111827",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#374151", tickfont=dict(color="#9CA3AF", size=9)),
            angularaxis=dict(gridcolor="#374151", tickfont=dict(color="#E5E7EB", size=11))
        ),
        paper_bgcolor="rgba(0,0,0,0)", showlegend=False, height=260,
        margin=dict(l=40, r=40, t=30, b=20),
        title={'text': "Empreinte Lexicale du Domaine", 'font': {'size': 14, 'color': '#9CA3AF'}, 'x': 0.5}
    )
    return fig

# --- EN-TÊTE ---
st.markdown(
    f'<div class="soc-header">'
    f'<div><div class="soc-title">{SVG_SCAN_ML}DomainScan ML</div>'
    f'<div class="soc-subtitle">Renseignement sur les menaces (OSINT), analyse lexicale prédictive &amp; explicabilité IA (DGA / Phishing)</div></div>'
    f'<div><span class="badge" style="background-color:#071329; color:#00E5FF; border:1px solid #00E5FF;">Moteur XGBoost Actif</span></div>'
    f'</div>',
    unsafe_allow_html=True
)

# --- ONGLETS D'ANALYSE (UNITAIRE & PAR LOT) ---
tab_single, tab_batch = st.tabs([":material/search: Analyse Unitaire", ":material/folder_open: Analyse par Lot (Batch CSV / TXT)"])

# ==============================================================================
# ONGLET 1 : ANALYSE UNITAIRE
# ==============================================================================
with tab_single:
    with st.form(key="scan_form", border=False):
        col_input, col_btn = st.columns([5, 1])
        with col_input:
            user_url = st.text_input(
                "Cible à analyser",
                placeholder="Entrez un domaine ou une URL (ex: paypa1-verify-account.com ou univ-tunis.tn)...",
                label_visibility="collapsed"
            )
        with col_btn:
            analyze_clicked = st.form_submit_button("Scanner", icon=":material/radar:", use_container_width=True, type="primary")

    if analyze_clicked:
        domain = validate_and_extract_domain(user_url)

        if domain is None:
            st.markdown(
                f'<div class="status-card status-invalid">'
                f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                f'<span style="font-size:1.2rem; font-weight:700; display:flex; align-items:center;">{SVG_ALERT}URL ou nom de domaine invalide</span>'
                f'<span class="badge badge-invalid">ERREUR DE SYNTAXE</span></div>'
                f'<p style="margin-top:0.6rem; margin-bottom:0; font-size:0.95rem;">'
                f'Veuillez vérifier l\'URL saisie (<code>{user_url.strip() or "champ vide"}</code>). '
                f'Assurez-vous d\'entrer un format valide avec une extension reconnue (ex. <b>exemple.com</b> ou <b>https://site.tn</b>).'
                f'</p></div>',
                unsafe_allow_html=True
            )
        else:
            progress_placeholder = st.empty()
            with progress_placeholder.container():
                col_prog, col_stop = st.columns([5, 1])
                with col_prog:
                    progress_bar = st.progress(0, text="Initialisation du pipeline d'analyse...")
                with col_stop:
                    if st.button("Arrêter", icon=":material/stop_circle:", key="stop_single_btn", use_container_width=True):
                        st.stop()

                time.sleep(0.20)

                progress_bar.progress(25, text="Vérification des bases de signalement OSINT (URLhaus, Phishark, TweetFeed)...")
                ti_result = check_threat_intelligence(domain)

                if ti_result["is_reported"]:
                    # COURT-CIRCUIT : Domaine connu dans les flux OSINT -> Pas d'analyse lexicale ni XGBoost
                    progress_bar.progress(85, text=f"Alerte Threat Intelligence : domaine répertorié sur {ti_result['source']} (analyse lexicale ignorée)...")
                    time.sleep(0.25)

                    feats = None
                    entropy_val = 0.0
                    proba_malicious = 100.0
                    status_label, css_class, badge_class, icon_svg, db_status = (
                        f"MALVEILLANT (SIGNALÉ : {ti_result['source'].upper()})",
                        "status-malicious",
                        "badge-malicious",
                        SVG_ALERT,
                        "Malveillant",
                    )
                    advice = (
                        f"Alerte confirmée par renseignement sur les menaces ({ti_result['source']}) : "
                        f"{ti_result['details']} Analyse lexicale non requise — blocage immédiat recommandé."
                    )
                else:
                    # Domaine absent des flux OSINT -> Extraction lexicale & Inférence XGBoost
                    progress_bar.progress(50, text="Extraction des descripteurs lexicaux & calcul de l'entropie de Shannon...")
                    extractor = LexicalFeatureExtractor()
                    feats = extractor.transform([domain])[0]
                    entropy_val = float(feats[2])
                    time.sleep(0.20)

                    progress_bar.progress(75, text="Vectorisation n-grammes TF-IDF & inférence du modèle XGBoost...")
                    proba_malicious = float(model.predict_proba([domain])[0][1]) * 100
                    time.sleep(0.20)

                    if proba_malicious < 35:
                        status_label, css_class, badge_class, icon_svg, db_status = (
                            "LÉGITIME / SÛR", "status-safe", "badge-safe", SVG_CHECK, "Légitime"
                        )
                        advice = "Aucune anomalie lexicale majeure détectée et aucun signalement OSINT connu. Structure conforme à un domaine standard."
                    elif proba_malicious < 70:
                        status_label, css_class, badge_class, icon_svg, db_status = (
                            "SUSPECT (À VÉRIFIER)", "status-suspicious", "badge-suspicious", SVG_ALERT, "Suspect"
                        )
                        advice = "Domaine absent des listes noires connues, mais présentant des caractéristiques lexicales atypiques. Vérification manuelle recommandée."
                    else:
                        status_label, css_class, badge_class, icon_svg, db_status = (
                            "MALVEILLANT / CRITIQUE", "status-malicious", "badge-malicious", SVG_ALERT, "Malveillant"
                        )
                        advice = "Forte probabilité de domaine malveillant détectée par analyse lexicale IA (menace potentielle Zero-Day). Blocage recommandé."

                progress_bar.progress(95, text="Journalisation de l'audit dans la base SQLite...")
                database.save_analysis(domain, proba_malicious, db_status, entropy_val)
                time.sleep(0.15)

                progress_bar.progress(100, text="Analyse terminée.")
                time.sleep(0.15)

            progress_placeholder.empty()

            st.markdown(
                f'<div class="status-card {css_class}">'
                f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                f'<span style="font-size:1.3rem; font-weight:700; display:flex; align-items:center;">{icon_svg}{domain}</span>'
                f'<span class="badge {badge_class}">{status_label}</span></div>'
                f'<p style="margin-top:0.6rem; margin-bottom:0; font-size:0.95rem;">{advice}</p></div>',
                unsafe_allow_html=True
            )

            # --- PANNEAU EXPLICABILITÉ IA (XAI) ---
            if ti_result["is_reported"]:
                explanations = [{
                    "level": "high",
                    "title": f"Indicateur de Compromission (IoC) confirmé via {ti_result['source']}",
                    "detail": f"{ti_result['details']} Le domaine étant activement répertorié dans un flux Threat Intelligence (OSINT), la classification est immédiate sans inférence lexicale."
                }]
            else:
                explanations = explain_prediction(domain, feats, proba_malicious, ti_result)

            xai_items_html = []
            for item in explanations:
                if item["level"] == "high":
                    dot_color, border_c, bg_c = "#EF4444", "rgba(239, 68, 68, 0.35)", "rgba(239, 68, 68, 0.08)"
                elif item["level"] == "medium":
                    dot_color, border_c, bg_c = "#F59E0B", "rgba(245, 158, 11, 0.35)", "rgba(245, 158, 11, 0.08)"
                else:
                    dot_color, border_c, bg_c = "#10B981", "rgba(16, 185, 129, 0.35)", "rgba(16, 185, 129, 0.08)"

                xai_items_html.append(
                    f'<div style="background:{bg_c}; border:1px solid {border_c}; border-left:4px solid {dot_color}; '
                    f'border-radius:8px; padding:0.65rem 0.9rem; margin-bottom:0.5rem;">'
                    f'<div style="font-weight:700; color:#F9FAFB; font-size:0.9rem;">● {item["title"]}</div>'
                    f'<div style="color:#CBD5E1; font-size:0.84rem; margin-top:0.15rem;">{item["detail"]}</div>'
                    f'</div>'
                )

            st.markdown(
                f'<div style="background:rgba(9, 22, 46, 0.82); border:1px solid rgba(0, 229, 255, 0.28); '
                f'border-radius:12px; padding:1rem 1.2rem; margin-bottom:1.1rem; backdrop-filter:blur(10px);">'
                f'<div style="color:#00E5FF; font-weight:700; font-size:0.95rem; margin-bottom:0.65rem; letter-spacing:0.03em; display:flex; align-items:center;">'
                f'{SVG_BRAIN}EXPLICABILITÉ IA (XAI) — FACTEURS DÉCLENCHEURS DE LA DÉCISION</div>'
                f'{"".join(xai_items_html)}'
                f'</div>',
                unsafe_allow_html=True
            )

            # Affichage des graphiques et métriques lexicales uniquement si l'analyse lexicale a été exécutée
            if feats is not None:
                col_g1, col_g2 = st.columns(2)
                with col_g1:
                    st.plotly_chart(create_risk_gauge(round(proba_malicious, 1)), use_container_width=True)
                with col_g2:
                    st.plotly_chart(create_features_radar(feats), use_container_width=True)

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.markdown(f'<div class="metric-box"><div class="metric-label">Entropie SLD</div><div class="metric-val">{round(entropy_val, 3)}</div></div>', unsafe_allow_html=True)
                with m2:
                    st.markdown(f'<div class="metric-box"><div class="metric-label">Longueur Totale</div><div class="metric-val">{int(feats[0])} car.</div></div>', unsafe_allow_html=True)
                with m3:
                    st.markdown(f'<div class="metric-box"><div class="metric-label">Ratio Chiffres</div><div class="metric-val">{round(feats[4]*100, 1)}%</div></div>', unsafe_allow_html=True)
                with m4:
                    st.markdown(f'<div class="metric-box"><div class="metric-label">Consonnes Max</div><div class="metric-val">{int(feats[7])}</div></div>', unsafe_allow_html=True)

# ==============================================================================
# ONGLET 2 : ANALYSE PAR LOT (BATCH CSV / TXT)
# ==============================================================================
with tab_batch:
    st.caption("Importez un fichier `.csv` (colonne `domain` ou `url`) ou `.txt` (un domaine par ligne) pour un audit reproductible en masse.")

    c_up, c_opts = st.columns([3, 1.4])
    with c_up:
        uploaded_file = st.file_uploader(
            "Fichier de domaines à auditer",
            type=["csv", "txt"],
            label_visibility="collapsed"
        )
    with c_opts:
        use_ti_batch = st.checkbox("Activer Threat Intel (OSINT)", value=True, help="Vérifie URLhaus, Phishark et TweetFeed avant XGBoost")
        save_batch_db = st.checkbox("Enregistrer dans l'historique", value=True)

    if uploaded_file is not None:
        raw_candidates = []
        try:
            if uploaded_file.name.lower().endswith(".txt"):
                content = uploaded_file.read().decode("utf-8", errors="ignore")
                raw_candidates = [line.strip() for line in content.splitlines() if line.strip()]
            else:
                df_in = pd.read_csv(uploaded_file)
                target_col = next(
                    (c for c in df_in.columns if c.strip().lower() in {"domain", "domaine", "url", "host", "hostname"}),
                    df_in.columns[0]
                )
                raw_candidates = df_in[target_col].dropna().astype(str).tolist()
        except Exception as e:
            st.error(f"Erreur de lecture du fichier : {e}")

        unique_targets = list(dict.fromkeys(raw_candidates))

        if unique_targets:
            st.info(f"**{len(unique_targets)}** entrée(s) unique(s) détectée(s) dans `{uploaded_file.name}`.", icon=":material/list_alt:")

            start_batch = st.button("Lancer l'audit par lot", icon=":material/play_arrow:", type="primary", use_container_width=True)

            if start_batch:
                batch_ui_placeholder = st.empty()
                with batch_ui_placeholder.container():
                    col_b_prog, col_b_stop = st.columns([5, 1])
                    with col_b_prog:
                        batch_progress = st.progress(0, text="Démarrage de l'analyse par lot...")
                    with col_b_stop:
                        if st.button("Arrêter", icon=":material/stop_circle:", key="stop_batch_btn", use_container_width=True):
                            st.stop()

                extractor = LexicalFeatureExtractor()
                batch_results = []
                total = len(unique_targets)

                for idx, raw_item in enumerate(unique_targets, start=1):
                    clean_dom = validate_and_extract_domain(raw_item)
                    if clean_dom is None:
                        batch_results.append({
                            "Entrée": raw_item,
                            "Domaine": "-",
                            "Statut": "Invalide",
                            "Score Risque (%)": 0.0,
                            "Source Détection": "Validation syntaxique",
                            "Entropie SLD": "-",
                            "Facteur XAI Principal": "Syntaxe d'URL ou de domaine invalide"
                        })
                    else:
                        ti_res = check_threat_intelligence(clean_dom) if use_ti_batch else {"is_reported": False}

                        if ti_res.get("is_reported"):
                            # COURT-CIRCUIT OSINT : pas d'extraction lexicale ni XGBoost
                            score = 100.0
                            statut = "Malveillant"
                            source_det = f"Threat Intel ({ti_res.get('source')})"
                            entropy_db = 0.0
                            entropy_disp = "-"
                            top_factor = f"Signalement OSINT actif ({ti_res.get('source')})"
                        else:
                            feats = extractor.transform([clean_dom])[0]
                            entropy_val = float(feats[2])
                            entropy_db = entropy_val
                            entropy_disp = f"{entropy_val:.3f}"

                            score = float(model.predict_proba([clean_dom])[0][1]) * 100
                            source_det = "Modèle XGBoost IA"
                            if score < 35:
                                statut = "Légitime"
                            elif score < 70:
                                statut = "Suspect"
                            else:
                                statut = "Malveillant"

                            xai_list = explain_prediction(clean_dom, feats, score, ti_res)
                            top_factor = xai_list[0]["title"] if xai_list else "-"

                        if save_batch_db:
                            database.save_analysis(clean_dom, score, statut, entropy_db)

                        batch_results.append({
                            "Entrée": raw_item,
                            "Domaine": clean_dom,
                            "Statut": statut,
                            "Score Risque (%)": round(score, 1),
                            "Source Détection": source_det,
                            "Entropie SLD": entropy_disp,
                            "Facteur XAI Principal": top_factor
                        })

                    batch_progress.progress(int((idx / total) * 100), text=f"Analyse en cours : {idx}/{total} ({raw_item})...")

                batch_ui_placeholder.empty()

                if batch_results:
                    df_batch = pd.DataFrame(batch_results)

                    nb_leg = int((df_batch["Statut"] == "Légitime").sum())
                    nb_sus = int((df_batch["Statut"] == "Suspect").sum())
                    nb_mal = int((df_batch["Statut"] == "Malveillant").sum())
                    nb_inv = int((df_batch["Statut"] == "Invalide").sum())

                    b1, b2, b3, b4 = st.columns(4)
                    with b1:
                        st.markdown(f'<div class="metric-box"><div class="metric-label">Légitimes</div><div class="metric-val" style="color:#10B981;">{nb_leg}</div></div>', unsafe_allow_html=True)
                    with b2:
                        st.markdown(f'<div class="metric-box"><div class="metric-label">Suspects</div><div class="metric-val" style="color:#F59E0B;">{nb_sus}</div></div>', unsafe_allow_html=True)
                    with b3:
                        st.markdown(f'<div class="metric-box"><div class="metric-label">Malveillants</div><div class="metric-val" style="color:#EF4444;">{nb_mal}</div></div>', unsafe_allow_html=True)
                    with b4:
                        st.markdown(f'<div class="metric-box"><div class="metric-label">Invalides</div><div class="metric-val" style="color:#F97316;">{nb_inv}</div></div>', unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)

                    batch_rows_html = []
                    for _, r in df_batch.iterrows():
                        statut = r["Statut"]
                        if statut == "Légitime":
                            row_color = "#2DD4BF"
                        elif statut == "Suspect":
                            row_color = "#FBBF24"
                        elif statut == "Malveillant":
                            row_color = "#FB7185"
                        else:
                            row_color = "#FB923C"

                        batch_rows_html.append(
                            f'<tr style="color:{row_color}; font-weight:600;">'
                            f'<td>{r["Entrée"]}</td>'
                            f'<td>{r["Domaine"]}</td>'
                            f'<td>{statut}</td>'
                            f'<td style="text-align:right;">{r["Score Risque (%)"]:.1f} %</td>'
                            f'<td>{r["Source Détection"]}</td>'
                            f'<td style="text-align:right;">{r["Entropie SLD"]}</td>'
                            f'<td>{r["Facteur XAI Principal"]}</td>'
                            f'</tr>'
                        )

                    batch_table_html = f"""
                    <div style="width:100%; max-height:360px; overflow-y:auto; border:1px solid rgba(0,229,255,0.32); border-radius:12px; background:rgba(7,19,41,0.84); backdrop-filter:blur(10px); box-shadow:0 4px 20px rgba(0,229,255,0.08); margin-bottom:1rem;">
                        <table class="cyber-batch-table" style="width:100%; border-collapse:collapse; font-family:sans-serif; font-size:0.86rem; margin:0;">
                            <thead>
                                <tr style="background:linear-gradient(90deg, #0B2145 0%, #0F2D5C 100%); color:#7DD3FC; text-align:left; position:sticky; top:0; z-index:2;">
                                    <th style="padding:12px 12px; border-bottom:1px solid rgba(0,229,255,0.35);">Entrée</th>
                                    <th style="padding:12px 12px; border-bottom:1px solid rgba(0,229,255,0.35);">Domaine</th>
                                    <th style="padding:12px 12px; border-bottom:1px solid rgba(0,229,255,0.35); white-space:nowrap;">Statut</th>
                                    <th style="padding:12px 12px; border-bottom:1px solid rgba(0,229,255,0.35); text-align:right; white-space:nowrap;">Score Risque (%)</th>
                                    <th style="padding:12px 12px; border-bottom:1px solid rgba(0,229,255,0.35); white-space:nowrap;">Source Détection</th>
                                    <th style="padding:12px 12px; border-bottom:1px solid rgba(0,229,255,0.35); text-align:right; white-space:nowrap;">Entropie SLD</th>
                                    <th style="padding:12px 12px; border-bottom:1px solid rgba(0,229,255,0.35);">Facteur XAI Principal</th>
                                </tr>
                            </thead>
                            <tbody>
                                {''.join(batch_rows_html)}
                            </tbody>
                        </table>
                    </div>
                    <style>
                        .cyber-batch-table tbody tr td {{
                            padding: 10px 12px;
                            border-bottom: 1px solid rgba(0, 229, 255, 0.12);
                        }}
                        .cyber-batch-table tbody tr:hover {{
                            background-color: rgba(0, 229, 255, 0.08);
                        }}
                    </style>
                    """
                    st.markdown(batch_table_html, unsafe_allow_html=True)

                    st.download_button(
                        label="Télécharger le rapport d'audit (CSV)",
                        icon=":material/download:",
                        data=df_batch.to_csv(index=False).encode("utf-8"),
                        file_name="domainscan_ml_batch_audit.csv",
                        mime="text/csv",
                        type="primary"
                    )

# --- SECTION HISTORIQUE, DIAGRAMME & ÉDITION ---
st.markdown("---")
st.subheader(":material/monitoring: Tableau de Bord & Historique des Scans", anchor=False)

rows = database.get_history(limit=50)
if rows:
    df_hist = pd.DataFrame(rows, columns=["ID", "Domaine", "Score Risque (%)", "Statut", "Entropie SLD", "Date"])

    def normalize_status(val):
        s = str(val).upper()
        if "LÉGITIME" in s or "SÛR" in s:
            return "Légitime"
        elif "SUSPECT" in s:
            return "Suspect"
        elif "MALVEILLANT" in s or "CRITIQUE" in s:
            return "Malveillant"
        return val

    df_hist["Statut"] = df_hist["Statut"].apply(normalize_status)

    c_chart, c_table = st.columns([1, 2])

    with c_chart:
        counts = df_hist["Statut"].value_counts().reset_index()
        counts.columns = ["Statut", "Nombre"]
        color_map = {
            "Légitime": "#10B981",
            "Suspect": "#F59E0B",
            "Malveillant": "#EF4444"
        }
        fig_pie = px.pie(
            counts, names="Statut", values="Nombre", hole=0.55,
            color="Statut", color_discrete_map=color_map,
            title="Répartition des Menaces Détectées"
        )
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F9FAFB"), height=300, margin=dict(l=10, r=10, t=40, b=10)
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with c_table:
        st.markdown('<div id="history-table-zone"></div>', unsafe_allow_html=True)

        if st.session_state.delete_msg:
            st.toast(st.session_state.delete_msg, icon=":material/check_circle:")
            st.session_state.delete_msg = ""

        h_left, h_csv, h_right = st.columns([8.3, 1.5, 1])
        with h_left:
            st.caption("Journal des analyses récentes")
        with h_csv:
            if not st.session_state.edit_history:
                df_export = df_hist[["Date", "Domaine", "Statut", "Score Risque (%)", "Entropie SLD"]]
                st.download_button(
                    label="CSV",
                    icon=":material/download:",
                    data=df_export.to_csv(index=False).encode("utf-8"),
                    file_name="domainscan_ml_historique.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        with h_right:
            icon_btn = ":material/close:" if st.session_state.edit_history else ":material/edit:"
            tip_btn = "Quitter le mode sélection" if st.session_state.edit_history else "Sélectionner / Supprimer des lignes"
            if st.button("", icon=icon_btn, key="toggle_edit_btn", help=tip_btn):
                st.session_state.edit_history = not st.session_state.edit_history
                st.session_state.select_all_rows = False
                st.rerun()

        if st.session_state.edit_history:
            col_sel_all, col_del_sel = st.columns([2, 2])
            with col_sel_all:
                select_all = st.checkbox(
                    "Tout sélectionner",
                    value=st.session_state.select_all_rows,
                    key="chk_select_all"
                )
                if select_all != st.session_state.select_all_rows:
                    st.session_state.select_all_rows = select_all
                    for row_id in df_hist["ID"]:
                        st.session_state[f"del_chk_{row_id}"] = select_all
                    st.rerun()

            st.markdown(
                """
                <div style="width:100%; border:1px solid rgba(0,229,255,0.32); border-bottom:none; border-radius:12px 12px 0 0; background:linear-gradient(90deg, #0B2145 0%, #0F2D5C 100%); padding:11px 14px; display:flex; align-items:center; color:#7DD3FC; font-family:sans-serif; font-size:0.88rem; font-weight:700;">
                    <div style="width:6%; text-align:center;">✓</div>
                    <div style="width:20%;">Date</div>
                    <div style="width:36%;">Domaine</div>
                    <div style="width:13%;">Statut</div>
                    <div style="width:14%; text-align:right;">Score Risque (%)</div>
                    <div style="width:11%; text-align:right;">Entropie SLD</div>
                </div>
                <style>
                div[data-testid="stVerticalBlockBorderWrapper"]:has(#edit-rows-container) {
                    background: rgba(7, 19, 41, 0.85) !important;
                    border: 1px solid rgba(0, 229, 255, 0.32) !important;
                    border-top: none !important;
                    border-radius: 0 0 12px 12px !important;
                    padding: 6px 12px !important;
                    backdrop-filter: blur(10px);
                }
                </style>
                """,
                unsafe_allow_html=True
            )

            selected_ids = []
            with st.container(height=265, border=True):
                st.markdown('<div id="edit-rows-container"></div>', unsafe_allow_html=True)
                for _, r in df_hist.iterrows():
                    row_id = int(r["ID"])
                    statut = r["Statut"]
                    color = "#2DD4BF" if statut == "Légitime" else ("#FBBF24" if statut == "Suspect" else ("#FB7185" if statut == "Malveillant" else "#E2E8F0"))

                    c_chk, c_row = st.columns([0.55, 9.45])
                    with c_chk:
                        checked = st.checkbox(
                            "Sélectionner",
                            value=st.session_state.get(f"del_chk_{row_id}", st.session_state.select_all_rows),
                            key=f"del_chk_{row_id}",
                            label_visibility="collapsed"
                        )
                        if checked:
                            selected_ids.append(row_id)
                    with c_row:
                        st.markdown(
                            f'<div style="display:flex; align-items:center; color:{color}; font-family:sans-serif; font-size:0.88rem; font-weight:600; padding:4px 0; border-bottom:1px solid rgba(0,229,255,0.12);">'
                            f'<div style="width:21%; white-space:nowrap;">{r["Date"]}</div>'
                            f'<div style="width:38%; word-break:break-all; padding-right:8px;">{r["Domaine"]}</div>'
                            f'<div style="width:14%; white-space:nowrap;">{statut}</div>'
                            f'<div style="width:15%; text-align:right; white-space:nowrap;">{r["Score Risque (%)"]:.1f} %</div>'
                            f'<div style="width:12%; text-align:right; white-space:nowrap;">{r["Entropie SLD"]:.3f}</div>'
                            f'</div>',
                            unsafe_allow_html=True
                        )

            with col_del_sel:
                if st.button(
                    f"Supprimer ({len(selected_ids)})",
                    icon=":material/delete:",
                    disabled=(len(selected_ids) == 0),
                    type="primary",
                    use_container_width=True
                ):
                    nb = len(selected_ids)
                    database.delete_multiple_analyses(selected_ids)
                    for row_id in selected_ids:
                        st.session_state.pop(f"del_chk_{row_id}", None)
                    st.session_state.select_all_rows = False
                    st.session_state.edit_history = False
                    st.session_state.delete_msg = (
                        f"{nb} analyse supprimée avec succès." if nb == 1
                        else f"{nb} analyses supprimées avec succès."
                    )
                    st.rerun()

        else:
            df_display = df_hist[["Date", "Domaine", "Statut", "Score Risque (%)", "Entropie SLD"]].copy()

            rows_html = []
            for _, r in df_display.iterrows():
                statut = r["Statut"]
                color = "#2DD4BF" if statut == "Légitime" else ("#FBBF24" if statut == "Suspect" else ("#FB7185" if statut == "Malveillant" else "#E2E8F0"))
                ent_str = "-" if float(r["Entropie SLD"]) == 0.0 and statut == "Malveillant" else f'{r["Entropie SLD"]:.3f}'

                rows_html.append(
                    f'<tr style="color:{color}; font-weight:600;">'
                    f'<td>{r["Date"]}</td>'
                    f'<td>{r["Domaine"]}</td>'
                    f'<td>{statut}</td>'
                    f'<td style="text-align:right;">{r["Score Risque (%)"]:.1f} %</td>'
                    f'<td style="text-align:right;">{ent_str}</td>'
                    f'</tr>'
                )

            table_html = f"""
            <div style="width:100%; max-height:300px; overflow-y:auto; border:1px solid rgba(0,229,255,0.32); border-radius:12px; background:rgba(7,19,41,0.82); backdrop-filter:blur(10px); box-shadow:0 4px 20px rgba(0,229,255,0.08);">
                <table class="cyber-history-table" style="width:100%; border-collapse:collapse; font-family:sans-serif; font-size:0.88rem; margin:0;">
                    <thead>
                        <tr style="background:linear-gradient(90deg, #0B2145 0%, #0F2D5C 100%); color:#7DD3FC; text-align:left; position:sticky; top:0; z-index:2;">
                            <th style="width:19%; padding:12px 14px; border-bottom:1px solid rgba(0,229,255,0.35); white-space:nowrap;">Date</th>
                            <th style="width:39%; padding:12px 14px; border-bottom:1px solid rgba(0,229,255,0.35);">Domaine</th>
                            <th style="width:14%; padding:12px 14px; border-bottom:1px solid rgba(0,229,255,0.35); white-space:nowrap;">Statut</th>
                            <th style="width:15%; padding:12px 14px; border-bottom:1px solid rgba(0,229,255,0.35); text-align:right; white-space:nowrap;">Score Risque (%)</th>
                            <th style="width:13%; padding:12px 14px; border-bottom:1px solid rgba(0,229,255,0.35); text-align:right; white-space:nowrap;">Entropie SLD</th>
                        </tr>
                    </thead>
                    <tbody>
                        {''.join(rows_html)}
                    </tbody>
                </table>
            </div>
            <style>
                .cyber-history-table tbody tr td {{
                    padding: 10px 14px;
                    border-bottom: 1px solid rgba(0, 229, 255, 0.12);
                    white-space: nowrap;
                }}
                .cyber-history-table tbody tr td:nth-child(2) {{
                    white-space: normal;
                    word-break: break-all;
                }}
                .cyber-history-table tbody tr:hover {{
                    background-color: rgba(0, 229, 255, 0.08);
                }}
                div[data-testid="stDownloadButton"] button {{
                    background-color: #0B2145 !important;
                    color: #F9FAFB !important;
                    border: 1px solid rgba(0, 229, 255, 0.35) !important;
                    border-radius: 8px !important;
                    padding: 0.2rem 0.5rem !important;
                    min-height: 2rem !important;
                }}
                div[data-testid="stDownloadButton"] button:hover {{
                    border-color: #00E5FF !important;
                }}
            </style>
            """
            st.markdown(table_html, unsafe_allow_html=True)
else:
    st.info("Aucune analyse enregistrée pour le moment. Lancez un premier scan ci-dessus.")