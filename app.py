"""CrashNet Streamlit dashboard for image-based accident risk screening."""

from __future__ import annotations

import html
import io
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow import keras


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "accident_model.joblib"
METADATA_PATH = ROOT / "accident_metadata.joblib"
COMPARISON_PATH = ROOT / "model_comparison.joblib"
DEMO_IMAGE_PATH = ROOT / "data" / "test" / "Accident" / "acc1 (7).jpg"

st.set_page_config(
    page_title="CrashNet · Road risk made visible",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_theme() -> None:
    """Apply the dark, blue-glass visual system from the reference dashboard."""

    st.markdown(
        """
        <style>
        :root {
            --ink: #f6f8ff;
            --muted: #aab8d7;
            --muted-2: #8494b8;
            --panel: rgba(28, 46, 91, .76);
            --panel-strong: rgba(22, 38, 79, .94);
            --border: rgba(133, 176, 255, .34);
            --cyan: #29e4ed;
            --cyan-soft: #87f5f7;
            --blue: #6196ff;
            --amber: #ffb53e;
            --red: #ff6c87;
            color-scheme: dark;
        }

        html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
        .stApp {
            background:
                radial-gradient(950px 620px at 79% -8%, rgba(42, 88, 207, .58), transparent 62%),
                radial-gradient(760px 520px at 6% 92%, rgba(70, 92, 239, .42), transparent 65%),
                linear-gradient(135deg, #091128 0%, #0b1738 44%, #111d45 100%);
            color: var(--ink);
        }
        .stApp::before {
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            opacity: .36;
            background-image:
                linear-gradient(rgba(119, 170, 255, .08) 1px, transparent 1px),
                linear-gradient(90deg, rgba(119, 170, 255, .08) 1px, transparent 1px);
            background-size: 30px 30px;
            mask-image: linear-gradient(145deg, #000 0%, transparent 62%);
        }
        .stApp::after {
            content: "";
            position: fixed;
            width: 72vw;
            height: 15vw;
            right: -15vw;
            top: 4vw;
            transform: rotate(-27deg);
            pointer-events: none;
            background: linear-gradient(90deg, transparent, rgba(88, 151, 255, .25), transparent);
            filter: blur(18px);
            opacity: .8;
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stToolbar"] { visibility: hidden; height: 0; }
        [data-testid="stDecoration"] { display: none; }
        [data-testid="stAppViewContainer"],
        [data-testid="stAppViewContainer"] > .main,
        [data-testid="stMain"] { background: transparent; }
        .block-container { max-width: 1540px; padding: 30px 34px 54px; position: relative; z-index: 1; }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(11, 19, 48, .96), rgba(13, 28, 64, .9));
            border-right: 1px solid rgba(111, 158, 255, .24);
            box-shadow: 10px 0 50px rgba(1, 7, 28, .28);
        }
        [data-testid="stSidebar"] > div:first-child { padding: 24px 14px 18px; }
        [data-testid="stSidebar"] .block-container { padding: 0; }
        [data-testid="stSidebar"] hr { border-color: rgba(130, 164, 230, .18); margin: 18px 8px; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--muted); }

        .brand { display: flex; align-items: center; gap: 12px; padding: 8px 10px 22px; }
        .brand-mark { width: 39px; height: 45px; filter: drop-shadow(0 0 12px rgba(41, 228, 237, .33)); }
        .brand-name { font-size: 22px; font-weight: 800; letter-spacing: -.5px; color: #f7f9ff; }
        .brand-name span { color: var(--cyan-soft); }
        .side-label { padding: 0 11px 8px; font-size: 10px; letter-spacing: 1.8px; color: #7f91bd; font-weight: 800; }
        [data-testid="stSidebar"] [data-testid="stRadio"] > div { gap: 7px; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            min-height: 42px;
            padding: 9px 12px;
            border-radius: 12px;
            color: #aebcdc;
            font-size: 14px;
            transition: all .2s ease;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(77, 121, 230, .16); color: white; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
            color: white;
            background: linear-gradient(105deg, rgba(65, 141, 255, .66), rgba(66, 94, 190, .54));
            box-shadow: inset 0 0 0 1px rgba(137, 204, 255, .42), 0 10px 25px rgba(22, 88, 214, .2);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label p { color: inherit !important; }
        [data-testid="stSidebar"] [data-testid="stRadio"] input { display: none; }

        .side-status {
            margin: 14px 8px 10px;
            padding: 13px 12px;
            border: 1px solid rgba(93, 155, 255, .23);
            border-radius: 14px;
            background: rgba(20, 38, 82, .66);
        }
        .status-line { display: flex; align-items: center; gap: 8px; font-size: 12px; color: #dfe8ff; font-weight: 700; }
        .status-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--cyan); box-shadow: 0 0 12px var(--cyan); }
        .side-status small { display: block; margin-top: 7px; color: #8193bb; line-height: 1.45; }
        .side-footer { position: fixed; bottom: 16px; color: #7082aa; font-size: 10px; padding-left: 11px; letter-spacing: .7px; }

        .topbar { display: flex; align-items: flex-end; justify-content: space-between; gap: 20px; margin: 2px 0 28px; }
        .eyebrow { font-size: 10px; letter-spacing: 2px; color: var(--cyan-soft); font-weight: 800; margin-bottom: 9px; }
        h1.page-title { margin: 0; font-size: clamp(34px, 4vw, 52px); line-height: 1.04; letter-spacing: -2px; color: #f4f7ff; font-weight: 800; }
        .page-subtitle { color: var(--muted); margin: 10px 0 0; font-size: 14px; }
        .model-ready { white-space: nowrap; display: inline-flex; align-items: center; gap: 9px; padding: 10px 16px; border-radius: 14px; color: #dceaff; font-size: 12px; font-weight: 700; letter-spacing: .5px; border: 1px solid rgba(64, 217, 240, .46); background: rgba(31, 76, 130, .48); box-shadow: 0 0 24px rgba(42, 151, 255, .12); }
        .model-ready .status-dot { width: 9px; height: 9px; }

        .stButton > button {
            border-radius: 11px;
            border: 1px solid rgba(102, 189, 255, .45);
            color: #f7fbff;
            background: linear-gradient(135deg, rgba(38, 135, 226, .92), rgba(70, 87, 190, .92));
            font-weight: 700;
            min-height: 42px;
            box-shadow: 0 8px 22px rgba(24, 97, 214, .18);
        }
        .stButton > button:hover { border-color: var(--cyan); color: white; transform: translateY(-1px); }
        [data-testid="stFileUploader"] section {
            background: rgba(18, 34, 73, .68);
            border: 1px dashed rgba(112, 191, 255, .48);
            border-radius: 12px;
            padding: 10px;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] { color: #d2def2 !important; }
        [data-testid="stFileUploaderDropzoneInstructions"] svg { fill: var(--cyan); }
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] span {
            color: #c2d3ed !important;
        }
        [data-testid="stFileUploader"] button {
            color: #f2f7ff !important;
            background: rgba(49, 101, 181, .6) !important;
            border-color: rgba(125, 194, 255, .36) !important;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(145deg, rgba(31, 53, 104, .83), rgba(20, 38, 82, .66));
            border: 1px solid var(--border);
            border-radius: 16px;
            box-shadow: inset 0 1px 0 rgba(180, 211, 255, .1), 0 16px 38px rgba(3, 12, 41, .16);
        }
        .upload-heading, .card-heading { display: flex; align-items: center; gap: 10px; color: #eff4ff; font-weight: 800; font-size: 17px; }
        .heading-icon { display: inline-flex; width: 35px; height: 35px; align-items: center; justify-content: center; border-radius: 11px; color: var(--cyan-soft); font-size: 21px; background: rgba(77, 138, 224, .24); border: 1px solid rgba(122, 190, 255, .16); }
        .helper { color: #8e9fc2; font-size: 12px; margin: 3px 0 14px 45px; }
        .helper strong { color: var(--cyan-soft); }
        .preview-frame { border: 1px solid rgba(101, 174, 255, .42); border-radius: 14px; padding: 6px; background: rgba(5, 14, 38, .48); box-shadow: 0 0 0 1px rgba(49, 230, 255, .05), 0 12px 28px rgba(0, 4, 19, .24); }
        .preview-frame img { border-radius: 9px; }
        .preview-caption { color: #7f91b6; font-size: 11px; margin-top: 8px; display: flex; justify-content: space-between; }

        .risk-panel { min-height: 394px; position: relative; overflow: hidden; }
        .risk-panel::after { content: ""; position: absolute; width: 330px; height: 260px; right: -100px; top: -120px; background: radial-gradient(circle, rgba(255, 184, 76, .3), transparent 70%); pointer-events: none; }
        .risk-panel.safe::after { background: radial-gradient(circle, rgba(41, 228, 237, .2), transparent 70%); }
        .risk-badge { display: inline-flex; align-items: center; gap: 8px; padding: 9px 13px; border-radius: 11px; color: #ffd677; font-size: 12px; font-weight: 800; letter-spacing: .5px; border: 1px solid rgba(255, 185, 60, .5); background: rgba(122, 71, 20, .43); }
        .risk-badge.safe { color: var(--cyan-soft); border-color: rgba(41, 228, 237, .4); background: rgba(14, 94, 111, .33); }
        .risk-title { margin: 20px 0 4px; font-weight: 800; font-size: 30px; line-height: 1.12; letter-spacing: -.8px; color: #f5f8ff; }
        .risk-subtitle { color: #b5c0dc; font-size: 15px; margin-bottom: 22px; }
        .chip-row { display: flex; gap: 8px; flex-wrap: wrap; }
        .chip { display: inline-flex; align-items: center; gap: 6px; color: #d5dff3; background: rgba(99, 122, 179, .2); border: 1px solid rgba(166, 194, 245, .16); border-radius: 9px; padding: 8px 10px; font-size: 11px; }
        .chip b { color: var(--amber); }
        .risk-divider { height: 1px; background: rgba(165, 193, 248, .16); margin: 20px 0 14px; }
        .info-note { display: flex; align-items: flex-start; gap: 10px; color: #97a8ca; font-size: 12px; line-height: 1.5; }
        .info-note span { color: #bcd8ff; font-size: 16px; }
        .risk-score { display: flex; align-items: center; gap: 10px; margin-top: 18px; }
        .score-track { flex: 1; height: 8px; border-radius: 9px; background: rgba(122, 147, 201, .19); overflow: hidden; }
        .score-fill { height: 100%; border-radius: inherit; background: linear-gradient(90deg, var(--cyan), var(--amber)); }
        .score-fill.safe { background: linear-gradient(90deg, #24dce8, #6aa6ff); }
        .score-text { font-size: 12px; color: #dbe7ff; font-weight: 700; min-width: 41px; text-align: right; }

        .metric-card { min-height: 92px; display: flex; align-items: center; gap: 14px; padding: 16px 18px; border: 1px solid var(--border); border-radius: 15px; background: linear-gradient(145deg, rgba(30, 54, 108, .83), rgba(19, 47, 83, .7)); box-shadow: inset 0 1px 0 rgba(178, 214, 255, .08); overflow: hidden; position: relative; }
        .metric-card::after { content: ""; position: absolute; width: 180px; height: 90px; right: -64px; bottom: -56px; background: radial-gradient(ellipse, rgba(25, 222, 255, .35), transparent 68%); transform: rotate(-25deg); }
        .metric-icon { width: 39px; height: 39px; flex: 0 0 39px; display: grid; place-items: center; border-radius: 12px; color: #9deaff; font-size: 22px; background: rgba(68, 119, 193, .25); border: 1px solid rgba(125, 194, 255, .14); }
        .metric-label { color: #b6c3df; font-size: 12px; }
        .metric-value { color: #f8faff; font-size: 28px; font-weight: 800; line-height: 1.08; letter-spacing: -.7px; }
        .metric-sub { color: #8196c1; font-size: 10px; margin-top: 3px; }

        .chart-title { color: #f1f6ff; font-size: 16px; font-weight: 800; }
        .chart-subtitle { color: #b4c6e5; font-size: 11px; margin-top: 3px; }
        .section-title { color: #f0f4ff; font-size: 24px; font-weight: 800; letter-spacing: -.6px; margin: 8px 0 4px; }
        .section-subtitle { color: var(--muted); font-size: 13px; margin-bottom: 18px; }
        .data-pill { display: inline-flex; align-items: center; gap: 7px; color: #bdd0f3; font-size: 11px; padding: 6px 10px; background: rgba(73, 106, 170, .18); border: 1px solid rgba(137, 177, 245, .16); border-radius: 999px; }
        .data-pill b { color: var(--cyan-soft); }
        .empty-state { padding: 18px; color: #91a2c6; border: 1px dashed rgba(132, 178, 255, .3); border-radius: 12px; background: rgba(16, 32, 70, .34); font-size: 12px; }
        .footnote { color: #7587ad; font-size: 11px; line-height: 1.5; margin-top: 8px; }

        [data-testid="stMetric"] { background: rgba(27, 48, 98, .68); padding: 14px 16px; border-radius: 14px; border: 1px solid rgba(125, 177, 255, .23); }
        [data-testid="stMetricLabel"] { color: #aab9d7; }
        [data-testid="stMetricValue"] { color: white; }
        [data-testid="stDataFrame"] {
            background: linear-gradient(145deg, rgba(18, 43, 88, .92), rgba(10, 28, 64, .94));
            border: 1px solid rgba(124, 172, 246, .42);
            border-radius: 12px;
            overflow: hidden;
        }
        [data-testid="stDataFrame"] > div { background: transparent !important; }
        .stDownloadButton > button { background: rgba(55, 91, 162, .45); border: 1px solid rgba(116, 176, 255, .35); }
        </style>
        """,
        unsafe_allow_html=True,
    )


def logo_html() -> str:
    return """
    <div class="brand">
      <svg class="brand-mark" viewBox="0 0 48 54" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="CrashNet logo">
        <path d="M24 2.5 44 8.8v16.7c0 12.4-8.2 21.8-20 25.6C12.2 47.3 4 37.9 4 25.5V8.8L24 2.5Z" stroke="#70E9FF" stroke-width="3"/>
        <path d="M24 8.4 38.5 13v12.2c0 8.9-5.8 15.7-14.5 18.7-8.7-3-14.5-9.8-14.5-18.7V13L24 8.4Z" stroke="#416EC8" stroke-width="1.4"/>
        <path d="M25.6 14.6 17.3 29.2h6.2l-1.1 10.3 8.3-14.7h-6.1l1-10.2Z" fill="#7DF6FF"/>
      </svg>
      <div class="brand-name">Crash<span>Net</span></div>
    </div>
    """


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> tuple[keras.Model, dict[str, Any]]:
    """Load joblib weights and rebuild the exact CNN without downloading weights."""

    payload = joblib.load(MODEL_PATH)
    input_size = tuple(payload["input_size"])
    base = keras.applications.MobileNetV2(
        include_top=False,
        weights=None,
        input_shape=(*input_size, 3),
    )
    base.trainable = False
    inputs = keras.Input(shape=(*input_size, 3), name="road_image")
    features = base(inputs, training=False)
    features = keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(features)
    features = keras.layers.Dense(128, activation="relu", name="projection")(features)
    features = keras.layers.Dropout(0.3, name="dropout")(features)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="non_accident_probability")(features)
    model = keras.Model(inputs, outputs, name="crashnet_mobilenet_v2")
    model.set_weights(payload["weights"])
    return model, payload


@st.cache_data(show_spinner=False)
def load_metadata() -> dict[str, Any]:
    return joblib.load(METADATA_PATH)


@st.cache_data(show_spinner=False)
def load_comparison() -> dict[str, Any]:
    return joblib.load(COMPARISON_PATH)


def rgba_to_hex(value: float) -> str:
    return f"{max(0, min(255, int(value * 255))):02x}"


def classify_risk(accident_probability: float, threshold: float) -> tuple[str, str, bool]:
    if accident_probability >= max(threshold + 0.20, 0.85):
        return "CRITICAL RISK", "critical", True
    if accident_probability >= threshold:
        return "ELEVATED RISK", "elevated", True
    if accident_probability >= max(threshold - 0.20, 0.30):
        return "WATCH CLOSELY", "watch", False
    return "LOW RISK", "safe", False


def predict_image(
    image: Image.Image,
    model: keras.Model,
    payload: dict[str, Any],
    threshold: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    target_size = tuple(payload["input_size"])
    rgb = image.convert("RGB")
    resized = rgb.resize(target_size, Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32)
    batch = np.expand_dims(pixels, axis=0)
    batch = keras.applications.mobilenet_v2.preprocess_input(batch)
    non_accident_probability = float(model.predict(batch, verbose=0).reshape(-1)[0])
    accident_probability = float(1.0 - non_accident_probability)
    confidence = max(accident_probability, non_accident_probability)
    level, tone, is_alert = classify_risk(accident_probability, threshold)
    brightness = float(pixels.mean() / 255.0)
    contrast = float(pixels.std() / 255.0)
    inference_ms = (time.perf_counter() - started) * 1000.0
    return {
        "accident_probability": accident_probability,
        "non_accident_probability": non_accident_probability,
        "confidence": confidence,
        "confidence_percent": confidence * 100.0,
        "label": "Accident" if is_alert else "Non Accident",
        "decision": "Alert" if is_alert else "Safe",
        "level": level,
        "tone": tone,
        "is_alert": is_alert,
        "threshold": threshold,
        "brightness": brightness,
        "contrast": contrast,
        "inference_ms": inference_ms,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def page_header(title: str = "Road risk, made visible.", subtitle: str | None = None) -> None:
    subtitle = subtitle or "Image intelligence for safer roads, faster reviews, and clearer decisions."
    st.markdown(
        f"""
        <div class="topbar">
          <div>
            <div class="eyebrow">CRASHNET / ROAD SAFETY INTELLIGENCE</div>
            <h1 class="page-title">{html.escape(title)}</h1>
            <p class="page-subtitle">{html.escape(subtitle)}</p>
          </div>
          <div class="model-ready"><span class="status-dot"></span> CNN MODEL · READY</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_nav() -> str:
    with st.sidebar:
        st.markdown(logo_html(), unsafe_allow_html=True)
        st.markdown('<div class="side-label">NAVIGATION</div>', unsafe_allow_html=True)
        labels = {
            "Overview": "⌂  Overview",
            "Analyze": "⌁  Analyze",
            "Analytics": "▥  Analytics",
            "History": "◷  History",
            "Model": "▱  Model",
        }
        selected = st.radio(
            "Navigation",
            list(labels.values()),
            index=1,
            label_visibility="collapsed",
        )
        page = next(name for name, label in labels.items() if label == selected)
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="side-status">
              <div class="status-line"><span class="status-dot"></span>Inference service online</div>
              <small>MobileNetV2 transfer model loaded from local joblib artifacts.</small>
            </div>
            <div class="side-footer">CRASHNET · v1.0 · OFFLINE READY</div>
            """,
            unsafe_allow_html=True,
        )
    return page


def metric_card(icon: str, label: str, value: str, sub: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-icon">{icon}</div>
          <div><div class="metric-label">{html.escape(label)}</div>
          <div class="metric-value">{html.escape(value)}</div>
          <div class="metric-sub">{html.escape(sub)}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_panel(result: dict[str, Any], is_demo: bool = False) -> None:
    panel_tone = "safe" if not result["is_alert"] else ""
    badge_tone = "safe" if not result["is_alert"] else ""
    icon = "⚠" if result["is_alert"] else "✓"
    title = "Potential accident risk" if result["is_alert"] else "No accident signal detected"
    source = "Demo prediction" if is_demo else "Live prediction"
    note = (
        "Review this frame and confirm with operational context before taking action."
        if result["is_alert"]
        else "The model does not see a strong accident signal in this frame. Keep monitoring for changing conditions."
    )
    chips = [
        ("◉", "Accident signal", f"{result['accident_probability'] * 100:.1f}%"),
        ("◌", "Decision threshold", f"{result['threshold']:.2f}"),
        ("ϟ", "Image contrast", f"{result['contrast'] * 100:.0f}%"),
    ]
    chip_html = "".join(
        f'<span class="chip">{icon} {html.escape(label)} <b>{html.escape(value)}</b></span>'
        for icon, label, value in chips
    )
    st.markdown(
        f"""
        <div class="risk-panel {panel_tone}">
          <div class="risk-badge {badge_tone}">{icon}&nbsp; {html.escape(result['level'])}</div>
          <div class="risk-title">{html.escape(title)}</div>
          <div class="risk-subtitle">{html.escape(source)} &nbsp;·&nbsp; {result['confidence_percent']:.1f}% confidence</div>
          <div class="chip-row">{chip_html}</div>
          <div class="risk-score"><div class="score-track"><div class="score-fill {'safe' if not result['is_alert'] else ''}" style="width:{result['accident_probability'] * 100:.1f}%"></div></div><div class="score-text">{result['accident_probability'] * 100:.1f}% risk</div></div>
          <div class="risk-divider"></div>
          <div class="info-note"><span>ⓘ</span><div>{html.escape(note)}<br><span style="font-size:11px;color:#7184aa">CNN image classification · not a live traffic camera or emergency dispatch system.</span></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def chart_frame(title: str, subtitle: str, chart: alt.Chart) -> None:
    with st.container(border=True):
        st.markdown(
            f'<div class="chart-title">{html.escape(title)}</div><div class="chart-subtitle">{html.escape(subtitle)}</div>',
            unsafe_allow_html=True,
        )
        st.altair_chart(
            chart,
            width="stretch",
            height=220,
            alt=f"{title}. {subtitle}",
        )


def chart_config(chart: alt.Chart) -> alt.Chart:
    """Keep every Altair surface transparent and readable on the blue theme."""

    return (
        chart.configure(
            background="transparent",
            font="Inter, Segoe UI, sans-serif",
            padding=6,
        )
        .configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(
            labelColor="#d9e6ff",
            titleColor="#d9e6ff",
            domainColor="#6e91cc",
            tickColor="#6e91cc",
            gridColor="#49689d",
            gridDash=[3, 4],
            labelFont="Inter, Segoe UI, sans-serif",
            titleFont="Inter, Segoe UI, sans-serif",
            labelFontSize=12,
            titleFontSize=12,
            labelFontWeight=500,
            titleFontWeight=700,
        )
        .configure_legend(
            labelColor="#e2ecff",
            titleColor="#e2ecff",
            labelFont="Inter, Segoe UI, sans-serif",
            titleFont="Inter, Segoe UI, sans-serif",
            labelFontSize=12,
            titleFontSize=12,
        )
    )


def blue_table(frame: pd.DataFrame) -> Any:
    """Apply blue-glass cell colors while preserving Streamlit's table controls."""

    return (
        frame.style.set_properties(
            **{
                "background-color": "#102653",
                "color": "#eef4ff",
                "border-color": "#2e568f",
            }
        )
        .set_table_styles(
            [
                {
                    "selector": "th",
                    "props": [
                        ("background-color", "#1b4b8b"),
                        ("color", "#f4f8ff"),
                        ("font-weight", "700"),
                        ("border-color", "#3965a0"),
                    ],
                },
                {
                    "selector": "tbody tr:nth-child(even) td",
                    "props": [("background-color", "#0d2149")],
                },
            ]
        )
    )


def trend_data(history: list[dict[str, Any]]) -> tuple[pd.DataFrame, str]:
    if history:
        frame = pd.DataFrame(history)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        frame["day"] = frame["timestamp"].dt.strftime("%a")
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        grouped = frame.groupby("day", as_index=False)["accident_probability"].mean()
        grouped["risk_percent"] = grouped["accident_probability"] * 100
        grouped["order"] = grouped["day"].map({day: index for index, day in enumerate(days)})
        return grouped.sort_values("order"), "Session history"
    baseline = pd.DataFrame(
        {"day": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], "risk_percent": [13.4, 16.8, 14.6, 20.3, 28.4, 24.7, 32.1]}
    )
    return baseline, "Demo monitoring baseline"


def risk_trend_chart(history: list[dict[str, Any]]) -> tuple[alt.Chart, str]:
    data, source = trend_data(history)
    base = alt.Chart(data).encode(
        x=alt.X("day:N", sort=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], axis=alt.Axis(title=None)),
        y=alt.Y("risk_percent:Q", scale=alt.Scale(domain=[0, 40]), axis=alt.Axis(title=None, format=".0f")),
        tooltip=[alt.Tooltip("day:N", title="Day"), alt.Tooltip("risk_percent:Q", title="Risk", format=".1f")],
    )
    chart = base.mark_area(color="#31dce9", opacity=.15) + base.mark_line(color="#2be4ee", strokeWidth=3) + base.mark_point(color="#b7fbff", filled=True, size=65)
    return chart_config(chart), source


def safe_alert_chart(history: list[dict[str, Any]]) -> alt.Chart:
    if history:
        frame = pd.DataFrame(history)
        counts = frame["decision"].value_counts().rename_axis("status").reset_index(name="count")
    else:
        counts = pd.DataFrame({"status": ["Safe", "Alert"], "count": [678, 322]})
    return chart_config(
        alt.Chart(counts)
        .mark_arc(innerRadius=62, outerRadius=94)
        .encode(
            theta=alt.Theta("count:Q"),
            color=alt.Color("status:N", scale=alt.Scale(domain=["Safe", "Alert"], range=["#27e0e9", "#ffb33d"]), legend=alt.Legend(title=None)),
            tooltip=["status:N", "count:Q"],
        )
    )


def model_comparison_chart(comparison: dict[str, Any]) -> alt.Chart:
    rows = []
    for model in comparison["models"]:
        rows.extend(
            [
                {"model": model["name"], "split": "Training", "accuracy": model["train_accuracy"] * 100},
                {"model": model["name"], "split": "Validation", "accuracy": model["validation_accuracy"] * 100},
            ]
        )
    frame = pd.DataFrame(rows)
    return chart_config(
        alt.Chart(frame)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("model:N", axis=alt.Axis(title=None, labelAngle=-15)),
            xOffset="split:N",
            y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(title="Accuracy %")),
            color=alt.Color("split:N", scale=alt.Scale(domain=["Training", "Validation"], range=["#5b8dff", "#27e0e9"]), legend=alt.Legend(title=None)),
            tooltip=["model:N", "split:N", alt.Tooltip("accuracy:Q", format=".1f")],
        )
    )


def confusion_chart(metrics: dict[str, Any], class_names: list[str]) -> alt.Chart:
    matrix = metrics.get("confusion_matrix", [[0, 0], [0, 0]])
    rows = []
    for actual_index, actual in enumerate(class_names):
        for predicted_index, predicted in enumerate(class_names):
            rows.append({"actual": actual, "predicted": predicted, "count": matrix[actual_index][predicted_index]})
    frame = pd.DataFrame(rows)
    rect = alt.Chart(frame).mark_rect(cornerRadius=5).encode(
        x=alt.X("predicted:N", title="Predicted"),
        y=alt.Y("actual:N", title="Actual"),
        color=alt.Color("count:Q", scale=alt.Scale(scheme="blues"), legend=None),
        tooltip=["actual:N", "predicted:N", "count:Q"],
    )
    text = alt.Chart(frame).mark_text(color="white", fontWeight="bold").encode(x="predicted:N", y="actual:N", text="count:Q")
    return chart_config(rect + text)


def render_analyze(model: keras.Model, payload: dict[str, Any], metadata: dict[str, Any]) -> None:
    page_header()
    history: list[dict[str, Any]] = st.session_state.setdefault("history", [])
    if "demo_result" not in st.session_state:
        if DEMO_IMAGE_PATH.exists():
            with Image.open(DEMO_IMAGE_PATH) as demo:
                st.session_state["demo_result"] = predict_image(demo, model, payload, 0.5)
        else:
            st.session_state["demo_result"] = {
                "accident_probability": 0.5,
                "non_accident_probability": 0.5,
                "confidence": 0.5,
                "confidence_percent": 50.0,
                "label": "Unknown",
                "decision": "Review",
                "level": "REVIEW IMAGE",
                "tone": "watch",
                "is_alert": False,
                "threshold": 0.5,
                "brightness": 0.5,
                "contrast": 0.5,
                "inference_ms": 0.0,
            }

    with st.sidebar:
        st.markdown('<div class="side-label">ANALYSIS SETTINGS</div>', unsafe_allow_html=True)
        threshold = st.slider("Accident alert threshold", 0.20, 0.80, 0.50, 0.05, help="Lower values flag more frames for human review.")
        st.caption("Use a lower threshold for triage; use a higher threshold when false alarms are costly.")

    left, right = st.columns([1.25, 1.0], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="upload-heading"><span class="heading-icon">▧</span> Upload road image</div>', unsafe_allow_html=True)
            st.markdown('<div class="helper">Drop an image here or <strong>browse files</strong> · JPG, PNG, WEBP</div>', unsafe_allow_html=True)
            uploaded_files = st.file_uploader(
                "Road scene image",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                label_visibility="collapsed",
                key="road_upload",
            )
            analyze_clicked = st.button(
                f"Analyze {len(uploaded_files) if uploaded_files else 'image'}",
                type="primary",
                width="stretch",
            )
            if analyze_clicked:
                if not uploaded_files:
                    st.warning("Upload at least one road image first.")
                else:
                    results: list[dict[str, Any]] = []
                    for uploaded in uploaded_files:
                        image_bytes = uploaded.getvalue()
                        with Image.open(io.BytesIO(image_bytes)) as uploaded_image:
                            result = predict_image(uploaded_image, model, payload, threshold)
                        result["filename"] = uploaded.name
                        result["image_bytes"] = image_bytes
                        results.append(result)
                    st.session_state["batch_results"] = results
                    st.session_state["active_result"] = results[0]
                    st.session_state["active_image_bytes"] = results[0]["image_bytes"]
                    history.extend(
                        {
                            key: value
                            for key, value in result.items()
                            if key not in {"image_bytes"}
                        }
                        for result in results
                    )
                    st.success(f"Analyzed {len(results)} image{'s' if len(results) != 1 else ''}.")

            result = st.session_state.get("active_result", st.session_state["demo_result"])
            if "active_image_bytes" in st.session_state:
                image = Image.open(io.BytesIO(st.session_state["active_image_bytes"])).convert("RGB")
                image_label = result.get("filename", "Uploaded road image")
            else:
                image = Image.open(DEMO_IMAGE_PATH).convert("RGB") if DEMO_IMAGE_PATH.exists() else None
                image_label = "Demo road image · upload a frame to replace"
            if image is not None:
                st.markdown('<div class="preview-frame">', unsafe_allow_html=True)
                st.image(image, width="stretch", alt=image_label)
                st.markdown(f'<div class="preview-caption"><span>{html.escape(image_label)}</span><span>{image.width} × {image.height}px</span></div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
    with right:
        result = st.session_state.get("active_result", st.session_state["demo_result"])
        result["threshold"] = threshold
        result["level"], result["tone"], result["is_alert"] = classify_risk(result["accident_probability"], threshold)
        result["decision"] = "Alert" if result["is_alert"] else "Safe"
        risk_panel(result, is_demo="active_result" not in st.session_state)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    total_reference_images = sum(1 for _ in ROOT.glob("data/*/*/*.jpg")) + sum(1 for _ in ROOT.glob("data/*/*/*.jpeg"))
    model_accuracy = metadata["metrics"]["validation"]["accuracy"] * 100
    average_inference = np.mean([row["inference_ms"] for row in history]) if history else result.get("inference_ms", 0.0)
    metric_columns = st.columns(3, gap="medium")
    with metric_columns[0]:
        metric_card("▧", "Images analyzed", f"{len(history):,}", f"{total_reference_images:,} labeled reference frames")
    with metric_columns[1]:
        metric_card("◎", "Model accuracy", f"{model_accuracy:.1f}%", "validation split · exported artifact")
    with metric_columns[2]:
        metric_card("ϟ", "Avg. inference", f"{average_inference:.0f} ms", "local CPU · current session")

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    trend, trend_source = risk_trend_chart(history)
    chart_left, chart_right = st.columns([1.55, .75], gap="medium")
    with chart_left:
        chart_frame("Risk detections · 7 days", trend_source, trend)
    with chart_right:
        chart_frame("Safe vs alert", "Decision split · current session", safe_alert_chart(history))

    batch_results = st.session_state.get("batch_results", [])
    if len(batch_results) > 1:
        st.markdown('<div class="section-title">Batch review</div>', unsafe_allow_html=True)
        batch_frame = pd.DataFrame(
            [
                {
                    "File": row["filename"],
                    "Decision": row["decision"],
                    "Risk probability": f"{row['accident_probability'] * 100:.1f}%",
                    "Confidence": f"{row['confidence_percent']:.1f}%",
                    "Inference": f"{row['inference_ms']:.0f} ms",
                }
                for row in batch_results
            ]
        )
        st.dataframe(
            blue_table(batch_frame),
            width="stretch",
            hide_index=True,
            alt="Batch assessment decisions and inference times",
        )
        st.download_button(
            "Download batch assessment CSV",
            batch_frame.to_csv(index=False).encode("utf-8"),
            file_name="crashnet_batch_assessment.csv",
            mime="text/csv",
        )


def render_overview(metadata: dict[str, Any], comparison: dict[str, Any]) -> None:
    page_header("Safety intelligence at a glance", "A compact command center for reviewing road-scene risk with an auditable CNN workflow.")
    history: list[dict[str, Any]] = st.session_state.setdefault("history", [])
    metrics = metadata["metrics"]["validation"]
    metric_columns = st.columns(4, gap="medium")
    cards = [
        ("◎", "Validation accuracy", f"{metrics['accuracy'] * 100:.1f}%", "holdout split"),
        ("⌁", "ROC AUC", f"{metrics['roc_auc'] * 100:.1f}%", "validation split"),
        ("⚠", "Alerts this session", f"{sum(row['is_alert'] for row in history):,}", "human review queue"),
        ("▧", "Images analyzed", f"{len(history):,}", "session history"),
    ]
    for column, card in zip(metric_columns, cards):
        with column:
            metric_card(*card)

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    trend, source = risk_trend_chart(history)
    chart_left, chart_right = st.columns([1.35, .85], gap="medium")
    with chart_left:
        chart_frame("Risk detections · rolling view", source, trend)
    with chart_right:
        chart_frame("Model comparison", "Notebook validation results", model_comparison_chart(comparison))

    st.markdown('<div class="section-title">Operating workflow</div><div class="section-subtitle">Use Analyze for live frames, Analytics for performance details, and History for exportable decisions.</div>', unsafe_allow_html=True)
    workflow_columns = st.columns(3, gap="medium")
    steps = [
        ("01", "Upload a road scene", "Use one frame for a fast decision or batch upload for triage."),
        ("02", "Review the risk score", "Tune the alert threshold in the sidebar to match your operating context."),
        ("03", "Export the evidence", "Download session history or batch results for a human review log."),
    ]
    for column, (number, title, description) in zip(workflow_columns, steps):
        with column:
            with st.container(border=True):
                st.markdown(f'<div class="data-pill"><b>{number}</b> CRASHNET WORKFLOW</div><div class="section-title" style="font-size:18px;margin-top:15px">{title}</div><div class="footnote">{description}</div>', unsafe_allow_html=True)


def render_analytics(metadata: dict[str, Any], comparison: dict[str, Any]) -> None:
    page_header("Analytics, not guesswork", "Understand model quality, alert behavior, and the trade-off between missed events and review volume.")
    history: list[dict[str, Any]] = st.session_state.setdefault("history", [])
    validation_metrics = metadata["metrics"]["validation"]
    metric_columns = st.columns(4, gap="medium")
    analytics_cards = [
        ("◎", "Accuracy", f"{validation_metrics['accuracy'] * 100:.1f}%", "validation"),
        ("⌁", "Precision", f"{validation_metrics['precision'] * 100:.1f}%", "alert class"),
        ("◈", "Recall", f"{validation_metrics['recall'] * 100:.1f}%", "alert class"),
        ("ϟ", "F1 score", f"{validation_metrics['f1'] * 100:.1f}%", "balanced metric"),
    ]
    for column, card in zip(metric_columns, analytics_cards):
        with column:
            metric_card(*card)

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.1, .9], gap="medium")
    with left:
        chart_frame("Training vs validation", "Notebook model comparison", model_comparison_chart(comparison))
    with right:
        chart_frame("Validation confusion matrix", "Rows are actual · columns are predicted", confusion_chart(validation_metrics, metadata["class_names"]))

    trend, source = risk_trend_chart(history)
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    chart_frame("Risk trend", source, trend)
    st.markdown('<div class="footnote">Validation figures are generated from the exported artifact. Session charts become operationally meaningful after you analyze your own road frames.</div>', unsafe_allow_html=True)


def render_history(metadata: dict[str, Any]) -> None:
    page_header("History that stays useful", "Review every analyzed frame, see the threshold used, and export a lightweight decision log.")
    history: list[dict[str, Any]] = st.session_state.setdefault("history", [])
    if not history:
        st.markdown('<div class="empty-state">No images have been analyzed in this session yet. Go to <b>Analyze</b> to create the first review record.</div>', unsafe_allow_html=True)
        return
    frame = pd.DataFrame(history)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.strftime("%Y-%m-%d %H:%M UTC")
    frame["Risk probability"] = (frame["accident_probability"] * 100).round(1).astype(str) + "%"
    frame["Confidence"] = frame["confidence_percent"].round(1).astype(str) + "%"
    frame["Threshold"] = frame["threshold"].round(2)
    frame["Inference"] = frame["inference_ms"].round(0).astype(int).astype(str) + " ms"
    display_frame = frame.rename(columns={"filename": "File", "decision": "Decision", "label": "Model class", "timestamp": "Analyzed at"})[
        ["File", "Decision", "Model class", "Risk probability", "Confidence", "Threshold", "Inference", "Analyzed at"]
    ]
    st.dataframe(
        blue_table(display_frame),
        width="stretch",
        hide_index=True,
        alt="Analyzed image history with decisions, probabilities, thresholds, and timings",
    )
    st.download_button(
        "Download history CSV",
        display_frame.to_csv(index=False).encode("utf-8"),
        file_name="crashnet_history.csv",
        mime="text/csv",
    )
    with st.expander("Session summary"):
        st.json(
            {
                "images_analyzed": len(history),
                "alerts": int(sum(row["is_alert"] for row in history)),
                "mean_risk_probability": float(np.mean([row["accident_probability"] for row in history])),
                "mean_inference_ms": float(np.mean([row["inference_ms"] for row in history])),
                "model": metadata["model_name"],
            }
        )


def render_model(metadata: dict[str, Any], comparison: dict[str, Any]) -> None:
    page_header("Model transparency", "The dashboard uses the best-performing CNN variant from your notebook and keeps its assumptions visible.")
    metrics = metadata["metrics"]["validation"]
    with st.container(border=True):
        st.markdown('<div class="card-heading"><span class="heading-icon">▱</span> Pretrained MobileNetV2 · selected model</div>', unsafe_allow_html=True)
        st.markdown('<div class="helper">Frozen ImageNet feature extractor with a compact binary classifier head.</div>', unsafe_allow_html=True)
        detail_columns = st.columns(4)
        details = [
            ("Input", f"{metadata['input_size'][0]} × {metadata['input_size'][1]} RGB"),
            ("Preprocessing", "MobileNetV2 [-1, 1]"),
            ("Classes", "Accident / Non Accident"),
            ("Validation set", f"{metrics['sample_count']} images"),
        ]
        for column, (label, value) in zip(detail_columns, details):
            with column:
                st.markdown(f'<div class="data-pill">{html.escape(label)} <b>{html.escape(value)}</b></div>', unsafe_allow_html=True)
        st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
        st.code(
            "MobileNetV2(include_top=False, weights='imagenet')\n"
            "→ GlobalAveragePooling2D\n"
            "→ Dense(128, activation='relu')\n"
            "→ Dropout(0.3)\n"
            "→ Dense(1, activation='sigmoid')",
            language="text",
        )

    left, right = st.columns([1.0, 1.0], gap="medium")
    with left:
        chart_frame("Validation confusion matrix", "Class-level error pattern", confusion_chart(metrics, metadata["class_names"]))
    with right:
        chart_frame("Model selection", "Validation accuracy reported in the notebook", model_comparison_chart(comparison))

    st.markdown('<div class="section-title">Runtime contract</div><div class="section-subtitle">The model artifact is local and the app never needs to re-download ImageNet weights for prediction.</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="info-note"><span>ⓘ</span><div>
            <b style="color:#eaf1ff">Artifact:</b> accident_model.joblib · {html.escape(metadata['model_name'])}<br>
            <b style="color:#eaf1ff">Output:</b> sigmoid output is the probability of <b>{html.escape(metadata['class_names'][1])}</b>; accident probability is its complement.<br>
            <b style="color:#eaf1ff">Source:</b> {html.escape(metadata['source_notebook'])} · exported with {metadata['epochs_requested']} requested epochs and seed {metadata['seed']}.
            </div></div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    inject_theme()
    try:
        model, payload = load_model_bundle()
        metadata = load_metadata()
        comparison = load_comparison()
    except Exception as error:  # pragma: no cover - shown only when artifacts are missing/corrupt
        st.error(f"CrashNet could not load its local joblib artifacts: {error}")
        st.info("Run `accident_env/bin/python build_artifacts.py` once from the project folder to regenerate them.")
        st.stop()

    page = sidebar_nav()
    if page == "Analyze":
        render_analyze(model, payload, metadata)
    elif page == "Overview":
        render_overview(metadata, comparison)
    elif page == "Analytics":
        render_analytics(metadata, comparison)
    elif page == "History":
        render_history(metadata)
    else:
        render_model(metadata, comparison)


if __name__ == "__main__":
    main()
