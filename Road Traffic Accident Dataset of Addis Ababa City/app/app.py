"""Streamlit interface for exploring injury severity in recorded crashes."""

import joblib
import pandas as pd
import streamlit as st

from train_model import APP_DIR, CATEGORIES, FEATURES, TARGET

# ---- Palette -------------------------------------------------------------
ACCENT = "#bd573f"
CRIMSON = "#9f4736"
BLOOD = "#365e4e"
GREEN = "#50765f"
AMBER = "#b77a30"
RED = "#a9493b"
BG = "#f3f1eb"
CARD = "#ffffff"
BORDER = "rgba(42, 56, 47, 0.14)"
MUTED = "#69766d"

CSS = f"""
<style>
.stApp {{
    background: {BG};
    color: #28352d;
}}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.2rem; max-width: 1120px; }}
.stMarkdown, .stText, label {{ color: #28352d; }}

.brand {{ display: flex; align-items: center; gap: .7rem; margin: .15rem 0 1.5rem; }}
.brand svg {{ width: 42px; height: 42px; flex: none; }}
.brand-name {{ font-size: 1.15rem; font-weight: 800; letter-spacing: -.4px; color: #26382d; }}
.brand-tag {{ color: {MUTED}; font-size: .73rem; letter-spacing: .08em; text-transform: uppercase; }}
.hero {{ padding: 2.2rem 2.4rem; border-radius: 20px; border: 1px solid {BORDER}; background: #fff; margin-bottom: 1.25rem; box-shadow: 0 8px 30px rgba(36,48,40,.045); }}
.eyebrow {{ color: {BLOOD}; font-size: .76rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; }}
.hero h1 {{ margin: .55rem 0 .4rem; font-size: clamp(2rem, 4vw, 3rem); line-height: 1.05; font-weight: 800; letter-spacing: -.06em; color: #26382d; }}
.hero p {{ max-width: 650px; margin: .5rem 0 1rem; color: #536258; font-size: 1.06rem; line-height: 1.55; }}
.hero-note {{ border-left: 3px solid {ACCENT}; padding-left: .8rem; color: {MUTED}; font-size: .86rem; }}
.feature-card {{ min-height: 116px; padding: 1rem 1.1rem; background: #fff; border: 1px solid {BORDER}; border-radius: 15px; box-shadow: 0 5px 20px rgba(36,48,40,.035); }}
.feature-icon {{ font-size: 1.15rem; }}
.feature-title {{ margin: .35rem 0 .15rem; font-weight: 750; color: #283a30; }}
.feature-copy {{ color: {MUTED}; font-size: .84rem; line-height: 1.4; }}

/* Metric cards */
[data-testid="stMetric"] {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 15px;
    padding: 1rem 1.2rem; box-shadow: 0 5px 18px rgba(36,48,40,.035);
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-weight: 600; }}
[data-testid="stMetricValue"] {{
    font-weight: 800;
    color: {BLOOD};
}}

/* Form */
[data-testid="stForm"] {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 18px; padding: 1.35rem;
    box-shadow: 0 7px 24px rgba(36,48,40,.04);
}}
.stButton > button, [data-testid="stFormSubmitButton"] > button {{
    width: 100%; border: 0; border-radius: 11px; padding: 0.7rem 1rem; font-weight: 700;
    color: #fff; background: {BLOOD};
    transition: transform .15s ease, box-shadow .15s ease;
}}
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {{
    transform: translateY(-1px); box-shadow: 0 7px 18px rgba(54,94,78,.22); color: #fff; background: #294b3d;
}}

/* Result card */
.result {{
    border: 1px solid {BORDER}; border-radius: 20px; padding: 1.5rem;
    background: {CARD}; box-shadow: 0 7px 24px rgba(36,48,40,.04);
}}
.result .label {{ color: {MUTED}; font-size: 0.85rem; font-weight: 600; letter-spacing: .5px; text-transform: uppercase; }}
.result .big {{ font-size: 3.6rem; font-weight: 800; line-height: 1.1; margin: 0.2rem 0 0.6rem; }}
.badge {{
    display: inline-block; padding: 0.2rem 0.8rem; border-radius: 999px; font-weight: 700; font-size: 0.85rem;
}}
.track {{
    position: relative; height: 12px; border-radius: 999px; margin: 1.2rem 0 0.4rem;
    background: linear-gradient(90deg, {GREEN}, {AMBER} 55%, {RED});
}}
.marker {{
    position: absolute; top: -5px; width: 6px; height: 22px; border-radius: 4px;
    background: #fff; box-shadow: 0 0 10px rgba(255,255,255,.8);
}}
.scale {{ display: flex; justify-content: space-between; color: {MUTED}; font-size: 0.75rem; }}
.note {{ color: #536258; margin-top: 1rem; font-size: 0.92rem; }}
.empty {{
    border: 1px dashed #bac3bb; border-radius: 18px; padding: 2.5rem 1.5rem; text-align: center; color: {MUTED}; background: rgba(255,255,255,.55);
}}

h2, h3 {{ color: #283a30; }}
[data-testid="stForm"] h3 {{ color: #000; }}
[data-testid="stForm"] [data-testid="stWidgetLabel"],
[data-testid="stForm"] [data-testid="stWidgetLabel"] p {{ color: #000 !important; }}
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 14px; overflow: hidden; }}
.footer {{ text-align: center; color: {MUTED}; font-size: 0.82rem; margin-top: 2rem; padding-top: 1rem; border-top: 1px solid {BORDER}; }}
.helper {{ color: {MUTED}; font-size: 0.92rem; margin-top: -0.5rem; margin-bottom: 1rem; }}
div[data-baseweb="select"] > div {{ border-radius: 10px; border-color: #cbd3cc; background: #fff; }}
[data-testid="stDownloadButton"] > button {{ border-radius: 10px; border: 1px solid {BORDER}; background: #fff; color: {BLOOD}; font-weight: 650; }}
</style>
"""


@st.cache_resource
def load_model():
    return joblib.load(APP_DIR / "risk_model.joblib")


@st.cache_data
def load_crashes():
    return pd.read_csv(APP_DIR / "crashes_clean.csv")


def risk_level(probability, baseline):
    """Describe the score relative to the dataset-wide serious or fatal share."""
    ratio = probability / baseline if baseline else 1.0
    if ratio < 0.8:
        return "Below average", GREEN
    if ratio < 1.25:
        return "Near average", AMBER
    if ratio < 2:
        return "Above average", "#fb923c"
    return "Well above average", RED


def render_result(probability, baseline, match_count):
    label, color = risk_level(probability, baseline)
    scale_max = max(0.5, min(1.0, probability * 1.6, baseline * 4))
    position = min(probability / scale_max, 1.0) * 100
    ratio = probability / baseline if baseline else 0
    st.markdown(
        f"""
        <div class="result">
            <div class="label">Estimated serious or fatal injury share</div>
            <div class="big" style="color:{color}">{probability:.1%}</div>
            <span class="badge" style="color:{color}; background:{color}22; border:1px solid {color}66">{label}</span>
            <div class="track"><div class="marker" style="left:calc({position:.1f}% - 3px)"></div></div>
            <div class="scale"><span>0%</span><span>{scale_max:.0%}</span></div>
            <div class="note">
                Compared with the overall recorded-crash rate of {baseline:.1%}, this estimate is <b>{ratio:.1f}×</b> as high.<br>
                <b>{match_count:,}</b> past crashes matched these exact conditions.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="Brake-Through", page_icon="🚦", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="brand">
            <svg viewBox="0 0 48 48" role="img" aria-label="Brake-Through road mark">
                <rect x="1" y="1" width="46" height="46" rx="15" fill="#365e4e"/>
                <path d="M17 40c0-8 2-13 8-18 4-4 6-8 6-14" fill="none" stroke="#f5f1e8" stroke-width="5" stroke-linecap="round"/>
                <path d="M28 32l-2.5 3M31 23l-2 3M34 13l-1 3" fill="none" stroke="#dca273" stroke-width="2.5" stroke-linecap="round"/>
            </svg>
            <div><div class="brand-name">Brake-Through</div><div class="brand-tag">Road safety, made clearer</div></div>
        </div>
        <div class="hero">
            <div class="eyebrow">A road safety explorer</div>
            <h1>See the story behind the conditions.</h1>
            <p>Explore how lighting, weather, road surface and junction type showed up in historical crash reports. Start with a familiar scenario or build your own.</p>
            <div class="hero-note">Historical patterns from police-reported crashes in Addis Ababa · For learning and exploration</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    feature_cols = st.columns(3, gap="medium")
    feature_content = [
        ("✦", "Start in one click", "Try a ready-made driving scenario, then personalize it."),
        ("◉", "See the estimate in context", "Compare the result with the overall historical rate."),
        ("↓", "Keep a copy", "Download your selected conditions and estimate as a CSV."),
    ]
    for col, (icon, title, copy) in zip(feature_cols, feature_content):
        with col:
            st.markdown(
                f'<div class="feature-card"><div class="feature-icon">{icon}</div>'
                f'<div class="feature-title">{title}</div><div class="feature-copy">{copy}</div></div>',
                unsafe_allow_html=True,
            )
    st.write("")
    crashes = load_crashes()
    baseline_rate = crashes[TARGET].mean()
    artifact = load_model()
    presets = {
        "Everyday commute": {
            "Light_conditions": "Daylight",
            "Weather_conditions": "Normal",
            "Road_surface_conditions": "Dry",
            "Types_of_Junction": "No junction",
            "hour": 8,
        },
        "Rainy evening": {
            "Light_conditions": "Darkness - lights lit",
            "Weather_conditions": "Raining",
            "Road_surface_conditions": "Wet or damp",
            "Types_of_Junction": "T Shape",
            "hour": 18,
        },
        "Night drive": {
            "Light_conditions": "Darkness - lights lit",
            "Weather_conditions": "Normal",
            "Road_surface_conditions": "Dry",
            "Types_of_Junction": "Crossing",
            "hour": 22,
        },
    }
    st.markdown("### Start with a scenario")
    st.markdown('<p class="helper">Choose a starting point, then adjust any condition below.</p>', unsafe_allow_html=True)
    scenario_name = st.selectbox("Quick start", ["Choose your own"] + list(presets), label_visibility="collapsed")
    preset = presets.get(scenario_name, {})
    form_col, result_col = st.columns([1.1, 1], gap="large")
    with form_col:
        with st.form("driving_situation"):
            st.subheader("Describe the conditions")
            st.markdown('<p class="helper">Choose the conditions you want to explore, then select the hour.</p>', unsafe_allow_html=True)
            selected = {}
            fields = list(CATEGORIES.items())
            left, right = st.columns(2)
            for index, (field, label) in enumerate(fields):
                options = crashes[field].dropna().value_counts().index.tolist()
                with (left if index % 2 == 0 else right):
                    default = preset.get(field)
                    selected[field] = st.selectbox(
                        label, options, index=options.index(default) if default in options else 0,
                        help=f"Select the {label.lower()} condition.",
                    )
            with left:
                preset_hour = preset.get("hour", 12)
                selected["hour"] = st.selectbox(
                    "Time of day", range(24), index=preset_hour,
                    format_func=lambda hour: f"{hour:02d}:00",
                    help="Times use the local hour recorded in the dataset.",
                )
            submitted = st.form_submit_button("Show my estimate", type="primary")
    with result_col:
        if submitted:
            row = pd.DataFrame([selected], columns=FEATURES)
            probability = artifact["model"].predict_proba(row)[0, 1]
            matches = crashes[FEATURES].eq(row.iloc[0]).all(axis=1)
            render_result(probability, baseline_rate, int(matches.sum()))
            if matches.sum() < 20:
                st.info("There are relatively few historical crashes with this exact combination. Treat the estimate as especially uncertain.")
            summary = pd.DataFrame([{
                "Scenario": scenario_name,
                **{CATEGORIES.get(key, "Time of day"): f"{value:02d}:00" if key == "hour" else value
                   for key, value in selected.items()},
                "Estimated serious or fatal injury share": probability,
                "Overall recorded-crash rate": baseline_rate,
                "Matching historical crashes": int(matches.sum()),
            }])
            st.download_button(
                "Download this estimate",
                summary.to_csv(index=False).encode("utf-8"),
                file_name="brake-through-estimate.csv",
                mime="text/csv",
                help="Save the selected conditions and estimate as a CSV file.",
            )
        else:
            st.markdown(
                '<div class="empty">🚦<br><br><b>Your estimate will appear here.</b><br>'
                "Choose a quick start or set your own conditions, then select <i>Show my estimate</i>.</div>",
                unsafe_allow_html=True,
            )
    with st.expander("How to read this estimate"):
        st.write(
            "The percentage estimates the share of recorded crashes with serious or fatal injuries "
            "under the selected conditions. It is based on historical police reports from Addis Ababa, "
            "does not predict whether a crash will happen, and is not a personal safety forecast. "
            "The matching-crash count shows how much similar historical data is available."
        )

    st.markdown(
        '<div class="footer">Brake-Through · Police-reported crashes involving human drivers in Addis Ababa</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
