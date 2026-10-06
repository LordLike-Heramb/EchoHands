import os
import io
import json
import time
import datetime
import urllib.request
import urllib.error
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from isl_engine import ISLEngine, LABELS, LABEL_NAMES

# ------------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------------
st.set_page_config(
    page_title="ISL Vision | Indian Sign Language Recognition",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Design system
# ------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0b1120;
    --surface: #111a2e;
    --surface-2: #162038;
    --border: #243049;
    --text: #e6ebf5;
    --muted: #8a97b1;
    --accent: #3b82f6;
    --accent-soft: rgba(59,130,246,0.14);
    --ok: #22c55e;
    --warn: #f59e0b;
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: var(--bg); color: var(--text); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }

section[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

/* Top bar */
.topbar {
    display: flex; justify-content: space-between; align-items: center;
    padding: 18px 26px; margin-bottom: 18px;
    background: linear-gradient(120deg, #111a2e 0%, #0f2347 100%);
    border: 1px solid var(--border); border-radius: 14px;
}
.brand { display: flex; align-items: center; gap: 14px; }
.brand-mark {
    width: 42px; height: 42px; border-radius: 10px;
    background: var(--accent); color: #fff; font-weight: 800; font-size: 1.05rem;
    display: flex; align-items: center; justify-content: center; letter-spacing: 0.02em;
}
.brand-title { font-size: 1.35rem; font-weight: 700; color: var(--text); line-height: 1.2; }
.brand-sub { font-size: 0.85rem; color: var(--muted); margin-top: 2px; }
.tag {
    display: inline-block; padding: 4px 11px; margin-left: 6px;
    border-radius: 6px; font-size: 0.72rem; font-weight: 600;
    letter-spacing: 0.06em; text-transform: uppercase;
    background: var(--accent-soft); color: #7fb0ff; border: 1px solid rgba(59,130,246,0.35);
}
.tag-ok { background: rgba(34,197,94,0.12); color: #4ade80; border-color: rgba(34,197,94,0.35); }

/* Workflow stepper */
.stepper { display: flex; gap: 10px; margin: 6px 0 22px 0; }
.step {
    flex: 1; background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px 16px;
}
.step-num { font-size: 0.7rem; font-weight: 700; color: var(--accent); letter-spacing: 0.1em; }
.step-title { font-size: 0.95rem; font-weight: 600; color: var(--text); margin-top: 4px; }
.step-desc { font-size: 0.78rem; color: var(--muted); margin-top: 3px; line-height: 1.4; }

/* KPI */
.kpi {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px 18px;
}
.kpi-value { font-size: 1.8rem; font-weight: 800; color: var(--text); line-height: 1.1; }
.kpi-label { font-size: 0.74rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; margin-top: 6px; }

/* Section heading */
.section-title { font-size: 1.05rem; font-weight: 700; color: var(--text); margin: 4px 0 2px 0; }
.section-sub { font-size: 0.85rem; color: var(--muted); margin-bottom: 14px; }

/* Panels */
.panel {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 18px 20px; margin-bottom: 14px;
}
.panel-label {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.1em;
    text-transform: uppercase; color: var(--muted); margin-bottom: 8px;
}

/* Result card */
.result-card {
    background: linear-gradient(135deg, #12244a 0%, #0e1a36 100%);
    border: 1px solid rgba(59,130,246,0.35); border-radius: 14px;
    padding: 24px; text-align: center;
}
.result-eyebrow { font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase; color: #7fb0ff; font-weight: 600; }
.result-sign { font-size: 4.2rem; font-weight: 800; color: #fff; line-height: 1.05; margin: 8px 0 2px 0; }
.result-name { font-size: 1rem; color: #b6c4e0; font-weight: 500; }
.result-meta { display: flex; justify-content: center; gap: 12px; margin-top: 18px; flex-wrap: wrap; }
.meta-chip {
    background: rgba(255,255,255,0.05); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 16px; font-size: 0.82rem; color: var(--text);
}
.meta-chip b { color: #fff; font-weight: 700; }

/* Pipeline */
.stage-head {
    background: var(--surface-2); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; margin-bottom: 8px; text-align: left;
}
.stage-idx { font-size: 0.66rem; font-weight: 700; color: var(--accent); letter-spacing: 0.1em; }
.stage-name { font-size: 0.82rem; font-weight: 600; color: var(--text); }

/* Empty state */
.empty {
    border: 1px dashed var(--border); border-radius: 12px; padding: 48px 24px;
    text-align: center; color: var(--muted); background: rgba(17,26,46,0.5);
}
.empty b { color: var(--text); display: block; font-size: 1rem; margin-bottom: 6px; }

/* Method list */
.method-row { display: flex; gap: 16px; padding: 14px 0; border-bottom: 1px solid var(--border); }
.method-row:last-child { border-bottom: none; }
.method-idx {
    min-width: 34px; height: 34px; border-radius: 8px; background: var(--accent-soft);
    color: #7fb0ff; font-weight: 700; display: flex; align-items: center; justify-content: center; font-size: 0.85rem;
}
.method-title { font-weight: 600; color: var(--text); font-size: 0.95rem; }
.method-desc { color: var(--muted); font-size: 0.85rem; margin-top: 2px; line-height: 1.5; }

/* Sidebar */
.side-title { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: var(--muted); margin: 18px 0 8px 0; }
.side-item { display: flex; justify-content: space-between; font-size: 0.84rem; padding: 6px 0; border-bottom: 1px solid var(--border); color: var(--text); }
.side-item span:first-child { color: var(--muted); }

/* Streamlit widget polish */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { height: 44px; padding: 0 18px; color: var(--muted); font-weight: 600; }
.stTabs [aria-selected="true"] { color: #fff; }
.stButton > button {
    border-radius: 8px; border: 1px solid var(--border); background: var(--surface-2);
    color: var(--text); font-weight: 600; width: 100%;
}
.stButton > button:hover { border-color: var(--accent); color: #fff; }
div[role="radiogroup"] label { font-weight: 500; }

/* Word Builder Styles */
.wb-container {
    background: linear-gradient(135deg, #101c36 0%, #0d162b 100%);
    border: 1px solid rgba(59, 130, 246, 0.4);
    border-radius: 14px;
    padding: 22px 24px;
    margin: 18px 0 24px 0;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.05);
}
.wb-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
    flex-wrap: wrap;
    gap: 10px;
}
.wb-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #f1f5f9;
    display: flex;
    align-items: center;
    gap: 10px;
}
.wb-chips {
    display: flex;
    gap: 8px;
    align-items: center;
    flex-wrap: wrap;
}
.wb-chip {
    font-size: 0.74rem;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid var(--border);
    color: var(--muted);
}
.wb-chip b {
    color: #60a5fa;
    font-weight: 700;
}
.wb-display {
    background: #070d18;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 16px 20px;
    min-height: 70px;
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 14px;
}
.wb-letter-tile {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 42px;
    height: 46px;
    padding: 0 12px;
    background: linear-gradient(180deg, #1e3a8a 0%, #172554 100%);
    border: 1px solid #3b82f6;
    border-radius: 8px;
    font-size: 1.45rem;
    font-weight: 800;
    color: #93c5fd;
    box-shadow: 0 2px 10px rgba(59, 130, 246, 0.35);
    letter-spacing: 0.02em;
    animation: popIn 0.2s cubic-bezier(0.175, 0.885, 0.32, 1.275);
}
.wb-space-tile {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 22px;
    height: 46px;
    background: rgba(255, 255, 255, 0.04);
    border-bottom: 2px dashed #3b82f6;
    margin: 0 3px;
    border-radius: 4px;
}
.wb-cursor {
    display: inline-block;
    width: 3px;
    height: 32px;
    background: #3b82f6;
    margin-left: 4px;
    animation: wb-blink 1s infinite;
}
@keyframes wb-blink {
    0%, 50% { opacity: 1; }
    51%, 100% { opacity: 0; }
}
@keyframes popIn {
    0% { transform: scale(0.6); opacity: 0; }
    100% { transform: scale(1); opacity: 1; }
}
.wb-empty-msg {
    color: #64748b;
    font-size: 0.92rem;
    font-style: italic;
}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Engine
# ------------------------------------------------------------------
@st.cache_resource
def get_engine():
    return ISLEngine()


engine = get_engine()

MODE_CAMERA = "Camera Snapshot"
MODE_UPLOAD = "Upload Image"
MODE_GALLERY = "Sample Gallery"


def select_sample(label: str):
    """Callback: choose a sample sign and switch the studio to gallery mode."""
    st.session_state["selected_quick"] = label
    st.session_state["input_mode"] = MODE_GALLERY


def log_prediction(source: str, label: str, confidence: float, keypoints: int):
    """Append a prediction to the session history."""
    st.session_state.setdefault("history", []).append(
        {
            "Time": datetime.datetime.now().strftime("%H:%M:%S"),
            "Source": source,
            "Prediction": label,
            "Confidence (%)": round(float(confidence) * 100, 2),
            "Keypoints": int(keypoints),
        }
    )


# ------------------------------------------------------------------
# Sign-to-Text Word Builder & Speech Synthesis
# ------------------------------------------------------------------
def generate_speech_audio(text: str, spell_out: bool = False):
    """Generate audio WAV bytes for the given text using pyttsx3."""
    import tempfile
    try:
        import pyttsx3
        tts = pyttsx3.init()
        tts.setProperty("rate", 125 if spell_out else 160)
        clean = text.strip()
        if not clean:
            return None
        if spell_out:
            speech_str = ", ".join(list(clean.replace(" ", "")))
        else:
            speech_str = clean

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_path = tf.name
        tts.save_to_file(speech_str, tmp_path)
        tts.runAndWait()

        with open(tmp_path, "rb") as f:
            audio_bytes = f.read()
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        return audio_bytes
    except Exception as e:
        print(f"TTS Error: {e}")
        return None


# Initialize session state for Word Builder
if "formed_text" not in st.session_state:
    st.session_state["formed_text"] = ""
if "formed_text_input_studio" not in st.session_state:
    st.session_state["formed_text_input_studio"] = ""
if "formed_text_input_batch" not in st.session_state:
    st.session_state["formed_text_input_batch"] = ""
if "auto_append" not in st.session_state:
    st.session_state["auto_append"] = True
if "last_added_sign" not in st.session_state:
    st.session_state["last_added_sign"] = ""
if "tts_audio" not in st.session_state:
    st.session_state["tts_audio"] = None
if "tts_msg" not in st.session_state:
    st.session_state["tts_msg"] = ""
if "tts_js_text" not in st.session_state:
    st.session_state["tts_js_text"] = None


def sync_formed_text(new_val: str, last_char: str = ""):
    """Synchronize the master formed text across all input widgets."""
    st.session_state["formed_text"] = new_val
    st.session_state["formed_text_input_studio"] = new_val
    st.session_state["formed_text_input_batch"] = new_val
    if last_char:
        st.session_state["last_added_sign"] = last_char


def append_to_formed_text(chars: str):
    """Append one or more characters to the formed text."""
    if not chars:
        return
    cur = st.session_state.get("formed_text", "")
    sync_formed_text(cur + str(chars), last_char=str(chars))


def clear_formed_text():
    """Clear out the text box so new recognitions can start fresh."""
    sync_formed_text("", last_char="")
    st.session_state["tts_audio"] = None
    st.session_state["tts_msg"] = ""
    st.session_state["tts_js_text"] = None
    st.session_state["tts_active_tab"] = None


def backspace_formed_text():
    """Remove the last character from the formed text."""
    cur = st.session_state.get("formed_text", "")
    if cur:
        sync_formed_text(cur[:-1], last_char="⌫")


def add_space_formed_text():
    """Add a space character to separate words."""
    cur = st.session_state.get("formed_text", "")
    sync_formed_text(cur + " ", last_char="␣")


def trigger_speech(spell_out: bool = False, context: str = "studio"):
    """Generate audio and trigger speech readout in the active tab context."""
    st.session_state["tts_active_tab"] = context
    text = st.session_state.get("formed_text", "").strip()
    if not text:
        st.session_state["tts_msg"] = "The text box is empty! Recognize or type letters first."
        st.session_state["tts_audio"] = None
        st.session_state["tts_js_text"] = None
        return

    audio = generate_speech_audio(text, spell_out=spell_out)
    st.session_state["tts_audio"] = audio
    mode_lbl = "Letter-by-letter" if spell_out else "Word"
    st.session_state["tts_msg"] = f'Reading loud ({mode_lbl}): "{text}"'
    st.session_state["tts_js_text"] = ", ".join(list(text.replace(" ", ""))) if spell_out else text


def render_word_builder(tab_context="studio", current_pred=None):
    """Render the Sign-to-Text Word Builder panel with live tiles, text box, TTS and controls."""
    text = st.session_state.get("formed_text", "")
    last_added = st.session_state.get("last_added_sign", "")
    char_count = len(text)
    word_count = len(text.strip().split()) if text.strip() else 0

    st.markdown(
        f"""
        <div class="wb-container">
            <div class="wb-header">
                <div class="wb-title">
                    <span>🔤 Sign-to-Text Word Builder</span>
                    <span class="tag">Live Typing</span>
                </div>
                <div class="wb-chips">
                    <div class="wb-chip">Letters: <b>{char_count}</b></div>
                    <div class="wb-chip">Words: <b>{word_count}</b></div>
                    {f'<div class="wb-chip">Last: <b>{last_added}</b></div>' if last_added else ''}
                </div>
            </div>
        """,
        unsafe_allow_html=True,
    )

    # Build letter tiles HTML
    if text:
        tiles_html = ""
        for ch in text:
            if ch == " ":
                tiles_html += '<span class="wb-space-tile" title="Space"></span>'
            else:
                tiles_html += f'<span class="wb-letter-tile">{ch}</span>'
        tiles_html += '<span class="wb-cursor"></span>'
    else:
        tiles_html = '<div class="wb-empty-msg">No signs typed yet. Capture a photo, upload an image, or run batch analysis to start typing...</div><span class="wb-cursor"></span>'

    st.markdown(
        f'<div class="wb-display">{tiles_html}</div></div>',
        unsafe_allow_html=True,
    )

    # Auto-append toggle
    c_top1, c_top2 = st.columns([2, 1])
    with c_top1:
        auto_toggle = st.checkbox(
            "Auto-append recognized signs to text box (e.g. A ➔ AB ➔ ABC)",
            value=st.session_state.get("auto_append", True),
            key=f"chk_auto_append_{tab_context}",
        )
        st.session_state["auto_append"] = auto_toggle
    with c_top2:
        if last_added:
            st.caption(f"Last action: **{last_added}**")

    # Editable Text Input Box
    widget_key = f"formed_text_input_{tab_context}"
    if widget_key not in st.session_state or st.session_state[widget_key] != text:
        st.session_state[widget_key] = text

    def _on_input_change():
        sync_formed_text(st.session_state[widget_key])

    st.text_input(
        "Formed Text Box (Editable)",
        key=widget_key,
        on_change=_on_input_change,
        placeholder="Recognized signs will appear here (e.g. 'ABC')...",
        help="Letters appear here automatically as they are recognized. You can also edit directly or paste words.",
    )

    # Action Buttons Bar
    btn_cols = st.columns([1.5, 1.5, 1.4, 1.1, 1.1, 1.2], gap="small")
    with btn_cols[0]:
        st.button(
            "🔊 Read Out Loud",
            key=f"btn_speak_{tab_context}",
            on_click=trigger_speech,
            args=(False, tab_context),
            help="Read out the formed word or sentence loud via Speech Synthesis.",
        )
    with btn_cols[1]:
        st.button(
            "🔤 Spell Letters",
            key=f"btn_spell_{tab_context}",
            on_click=trigger_speech,
            args=(True, tab_context),
            help="Read each letter individually (e.g. A - B - C).",
        )
    with btn_cols[2]:
        if current_pred:
            st.button(
                f"➕ Add '{current_pred}'",
                key=f"btn_add_pred_{tab_context}",
                on_click=append_to_formed_text,
                args=(current_pred,),
                help=f"Manually append the recognized sign '{current_pred}' to the text box.",
            )
        else:
            st.button(
                "➕ Add Space",
                key=f"btn_space_alt_{tab_context}",
                on_click=add_space_formed_text,
                help="Add a space between words.",
            )
    with btn_cols[3]:
        st.button(
            "␣ Space",
            key=f"btn_space_{tab_context}",
            on_click=add_space_formed_text,
            help="Insert space between words.",
        )
    with btn_cols[4]:
        st.button(
            "⌫ Backspace",
            key=f"btn_back_{tab_context}",
            on_click=backspace_formed_text,
            help="Delete the last character.",
        )
    with btn_cols[5]:
        st.button(
            "🗑️ Clear Box",
            key=f"btn_clear_{tab_context}",
            on_click=clear_formed_text,
            help="Clear out the entire text box so the next recognition starts fresh.",
        )

    # Audio playback display (only in the active context to prevent duplicate element error)
    if (
        st.session_state.get("tts_audio") is not None
        and st.session_state.get("tts_active_tab") == tab_context
    ):
        st.write("")
        col_audio, col_audio_info = st.columns([2, 1])
        with col_audio:
            st.audio(st.session_state["tts_audio"], format="audio/wav", autoplay=True)
        with col_audio_info:
            if st.session_state.get("tts_msg"):
                st.caption(f"🔊 {st.session_state['tts_msg']}")

    # Web Speech API in browser
    if (
        st.session_state.get("tts_js_text")
        and st.session_state.get("tts_active_tab") == tab_context
    ):
        js_utter = json.dumps(st.session_state["tts_js_text"])
        st.components.v1.html(
            f"""
            <script>
            try {{
                if ('speechSynthesis' in window) {{
                    window.speechSynthesis.cancel();
                    const u = new SpeechSynthesisUtterance({js_utter});
                    u.rate = 0.95;
                    window.speechSynthesis.speak(u);
                }}
            }} catch(err) {{
                console.log('Web Speech error:', err);
            }}
            </script>
            """,
            height=0,
        )
        st.session_state["tts_js_text"] = None


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">ISL</div>
            <div>
                <div class="brand-title" style="font-size:1.1rem;">ISL Vision</div>
                <div class="brand-sub">Gesture Recognition Platform</div>
            </div>
        </div>
        <div class="side-title">Live Word Buffer</div>
        """,
        unsafe_allow_html=True,
    )
    sw = st.session_state.get("formed_text", "")
    if sw:
        st.markdown(
            f'<div class="meta-chip" style="display:block; text-align:center; font-size:1.15rem; font-weight:800; color:#60a5fa; margin-bottom:8px; letter-spacing:0.05em;">{sw}</div>',
            unsafe_allow_html=True,
        )
        sc1, sc2 = st.columns(2)
        with sc1:
            st.button("🔊 Speak", key="side_speak", on_click=trigger_speech, args=(False, "sidebar"))
        with sc2:
            st.button("🗑️ Clear", key="side_clear", on_click=clear_formed_text)
    else:
        st.markdown('<div style="font-size:0.82rem; color:#8a97b1; padding:4px 0 8px 0;">No signs typed yet.</div>', unsafe_allow_html=True)

    if st.session_state.get("tts_audio") is not None and st.session_state.get("tts_active_tab") == "sidebar":
        st.audio(st.session_state["tts_audio"], format="audio/wav", autoplay=True)

    st.markdown(
        """
        <div class="side-title">Platform</div>
        <div class="side-item"><span>Status</span><span style="color:#4ade80;">Operational</span></div>
        <div class="side-item"><span>Engine</span><span>Classical CV</span></div>
        <div class="side-item"><span>Sign classes</span><span>35</span></div>
        <div class="side-item"><span>Reference tiles</span><span>{tiles}</span></div>
        <div class="side-title">Recognition Workflow</div>
        <div class="side-item"><span>1</span><span>Capture input</span></div>
        <div class="side-item"><span>2</span><span>Skin segmentation</span></div>
        <div class="side-item"><span>3</span><span>Edge extraction</span></div>
        <div class="side-item"><span>4</span><span>Feature matching</span></div>
        <div class="side-item"><span>5</span><span>Sign classification</span></div>
        <div class="side-title">Capture Guidelines</div>
        <div style="font-size:0.82rem; color:#8a97b1; line-height:1.6;">
            Use a plain, evenly lit background.<br>
            Keep both hands fully inside the frame.<br>
            Hold the gesture steady before capture.
        </div>
        """.format(tiles=len(engine.reference_data)),
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------
# Top bar and KPIs
# ------------------------------------------------------------------
st.markdown(
    """
<div class="topbar">
    <div class="brand">
        <div class="brand-mark">ISL</div>
        <div>
            <div class="brand-title">Indian Sign Language Recognition</div>
            <div class="brand-sub">Computer vision studio for alphabet and numeral gesture classification</div>
        </div>
    </div>
    <div>
        <span class="tag">35 Classes</span>
        <span class="tag tag-ok">System Online</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
for col, value, label in [
    (k1, "35", "Sign classes (A-Z, 1-9)"),
    (k2, "42,000", "Dataset images"),
    (k3, "8,400", "Benchmark test images"),
    (k4, "5", "Pipeline stages"),
]:
    with col:
        st.markdown(
            f'<div class="kpi"><div class="kpi-value">{value}</div>'
            f'<div class="kpi-label">{label}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")

# ------------------------------------------------------------------
# Workflow stepper
# ------------------------------------------------------------------
st.markdown(
    """
<div class="stepper">
    <div class="step"><div class="step-num">STEP 01</div><div class="step-title">Provide Input</div><div class="step-desc">Take a snapshot, upload an image, or pick a sample.</div></div>
    <div class="step"><div class="step-num">STEP 02</div><div class="step-title">Segment</div><div class="step-desc">HSV skin mask isolates the hands from the background.</div></div>
    <div class="step"><div class="step-num">STEP 03</div><div class="step-title">Extract</div><div class="step-desc">Canny edges and keypoints describe the gesture shape.</div></div>
    <div class="step"><div class="step-num">STEP 04</div><div class="step-title">Match</div><div class="step-desc">Features are compared against 35 reference signs.</div></div>
    <div class="step"><div class="step-num">STEP 05</div><div class="step-title">Review Result</div><div class="step-desc">Inspect the predicted sign, confidence and top candidates.</div></div>
</div>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Tabs
# ------------------------------------------------------------------
(
    tab_overview,
    tab_live,
    tab_batch,
    tab_eval,
    tab_history,
    tab_api,
    tab_lexicon,
    tab_method,
) = st.tabs(
    [
        "Overview",
        "Recognition Studio",
        "Batch Analysis",
        "Evaluation",
        "History",
        "API Explorer",
        "Gesture Lexicon",
        "Methodology",
    ]
)

# ==================================================================
# TAB 1: RECOGNITION STUDIO
# ==================================================================
with tab_live:
    st.markdown('<div class="section-title">Input Source</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Choose how to supply the gesture image for analysis.</div>',
        unsafe_allow_html=True,
    )

    input_mode = st.radio(
        "Input mode",
        [MODE_CAMERA, MODE_UPLOAD, MODE_GALLERY],
        horizontal=True,
        label_visibility="collapsed",
        key="input_mode",
    )

    col_input, col_result = st.columns([1, 1], gap="large")
    input_image_bgr = None

    with col_input:
        st.markdown('<div class="panel-label">Step 1 - Input</div>', unsafe_allow_html=True)

        if input_mode == MODE_CAMERA:
            st.caption("Position your hands in front of the camera and capture a frame.")
            camera_img = st.camera_input("Capture ISL gesture", label_visibility="collapsed")
            if camera_img is not None:
                file_bytes = np.asarray(bytearray(camera_img.read()), dtype=np.uint8)
                input_image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        elif input_mode == MODE_UPLOAD:
            st.caption("Upload a clear hand gesture image in JPG or PNG format.")
            uploaded_file = st.file_uploader(
                "Upload gesture image", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
            )
            if uploaded_file is not None:
                file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                input_image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        else:
            st.caption("Select a sample gesture to test the recognition pipeline instantly.")
            quick_cols = st.columns(7)
            sample_choices = ["A", "B", "C", "1", "5", "9", "Z"]
            for idx, sc in enumerate(sample_choices):
                with quick_cols[idx]:
                    tile_path = os.path.join(engine.tiles_dir, f"{sc}.png")
                    if os.path.exists(tile_path):
                        thumb = cv2.cvtColor(cv2.imread(tile_path), cv2.COLOR_BGR2RGB)
                        st.image(thumb, use_container_width=True)
                        if st.button(sc, key=f"btn_quick_{sc}"):
                            st.session_state["selected_quick"] = sc

            sel = st.session_state.get("selected_quick", "A")
            tile_path = os.path.join(engine.tiles_dir, f"{sel}.png")
            if os.path.exists(tile_path):
                input_image_bgr = cv2.imread(tile_path)
                st.caption(f"Selected sample: {sel}")

        if input_image_bgr is not None:
            st.markdown('<div class="panel-label" style="margin-top:14px;">Input Preview</div>', unsafe_allow_html=True)
            st.image(cv2.cvtColor(input_image_bgr, cv2.COLOR_BGR2RGB), width=320)

    with col_result:
        st.markdown('<div class="panel-label">Step 2 - Recognition Result</div>', unsafe_allow_html=True)

        if input_image_bgr is not None:
            with st.spinner("Running recognition pipeline"):
                res = engine.predict(input_image_bgr)
                sig = hash(input_image_bgr.tobytes())
                if st.session_state.get("last_sig") != sig:
                    st.session_state["last_sig"] = sig
                    log_prediction(input_mode, res["prediction"], res["confidence"], res["num_keypoints"])
                    if st.session_state.get("auto_append", True):
                        append_to_formed_text(res["prediction"])
                        st.toast(f"Typed sign '{res['prediction']}' into Word Builder!", icon="✍️")

            pred_char = res["prediction"]
            pred_name = res["prediction_name"]
            conf_pct = res["confidence"] * 100.0

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-eyebrow">Recognized Sign</div>
                    <div class="result-sign">{pred_char}</div>
                    <div class="result-name">{pred_name}</div>
                    <div class="result-meta">
                        <div class="meta-chip">Confidence <b>{conf_pct:.1f}%</b></div>
                        <div class="meta-chip">Keypoints <b>{res['num_keypoints']}</b></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.write("")
            st.markdown('<div class="panel-label">Top Candidates</div>', unsafe_allow_html=True)
            top_df = pd.DataFrame(res["top_candidates"])
            top_df["confidence_pct"] = top_df["confidence"] * 100

            fig_bar = px.bar(
                top_df,
                x="confidence_pct",
                y="label",
                orientation="h",
                text=top_df["confidence_pct"].apply(lambda x: f"{x:.1f}%"),
                labels={"confidence_pct": "Confidence (%)", "label": "Sign"},
                color="confidence_pct",
                color_continuous_scale=["#1e3a8a", "#3b82f6", "#93c5fd"],
                height=230,
            )
            fig_bar.update_traces(textposition="outside", textfont_color="#e6ebf5")
            fig_bar.update_layout(
                margin=dict(l=0, r=30, t=6, b=0),
                yaxis=dict(autorange="reversed", color="#8a97b1"),
                xaxis=dict(color="#8a97b1", gridcolor="#243049"),
                coloraxis_showscale=False,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter"),
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.markdown(
                """
                <div class="empty">
                    <b>No input provided</b>
                    Capture a frame, upload an image or choose a sample from the left panel to begin.
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Sign-to-Text Word Builder (Typed box, Audio TTS, and Controls)
    current_prediction = res["prediction"] if (input_image_bgr is not None and "res" in locals()) else None
    render_word_builder(tab_context="studio", current_pred=current_prediction)

    # Pipeline inspection (full width)
    if input_image_bgr is not None:
        st.write("")
        st.markdown('<div class="section-title">Pipeline Inspection</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-sub">Intermediate output of each processing stage for the current input.</div>',
            unsafe_allow_html=True,
        )
        stages = res["stages"]
        p1, p2, p3, p4, p5 = st.columns(5)
        stage_cols = [
            (p1, "01", "Input ROI", cv2.cvtColor(stages["original"], cv2.COLOR_BGR2RGB)),
            (p2, "02", "HSV Skin Mask", stages["skin_mask"]),
            (p3, "03", "Canny Edges", stages["canny"]),
            (p4, "04", "Keypoints", cv2.cvtColor(stages["keypoints"], cv2.COLOR_BGR2RGB)),
            (p5, "05", "Matched Sign", cv2.cvtColor(stages["reference_tile"], cv2.COLOR_BGR2RGB)),
        ]
        for col, idx, name, img in stage_cols:
            with col:
                st.markdown(
                    f'<div class="stage-head"><div class="stage-idx">STAGE {idx}</div>'
                    f'<div class="stage-name">{name}</div></div>',
                    unsafe_allow_html=True,
                )
                st.image(img, use_container_width=True)

# ==================================================================
# TAB 2: GESTURE LEXICON
# ==================================================================
with tab_lexicon:
    st.markdown('<div class="section-title">Gesture Lexicon</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Reference set of all 35 supported signs. '
        'Select Test on any sign to load it into the Recognition Studio.</div>',
        unsafe_allow_html=True,
    )

    filter_choice = st.radio(
        "Filter",
        ["All Signs (35)", "Alphabets (A - Z)", "Numerics (1 - 9)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    filtered_labels = LABELS
    if filter_choice == "Alphabets (A - Z)":
        filtered_labels = [l for l in LABELS if l.isalpha()]
    elif filter_choice == "Numerics (1 - 9)":
        filtered_labels = [l for l in LABELS if l.isdigit()]

    st.write("")
    num_cols = 5
    for row_start in range(0, len(filtered_labels), num_cols):
        cols = st.columns(num_cols)
        for col_idx, label in enumerate(filtered_labels[row_start:row_start + num_cols]):
            with cols[col_idx]:
                tile_path = os.path.join(engine.tiles_dir, f"{label}.png")
                if os.path.exists(tile_path):
                    tile_rgb = cv2.cvtColor(cv2.imread(tile_path), cv2.COLOR_BGR2RGB)
                    st.image(
                        tile_rgb,
                        caption=f"{label} - {LABEL_NAMES.get(label, label)}",
                        use_container_width=True,
                    )
                    st.button(
                        f"Test {label}",
                        key=f"lex_{label}",
                        on_click=select_sample,
                        args=(label,),
                    )

    if st.session_state.get("selected_quick") and st.session_state.get("input_mode") == MODE_GALLERY:
        st.success(
            f"Sign {st.session_state['selected_quick']} loaded. "
            "Open the Recognition Studio tab to view the result."
        )

# ==================================================================
# TAB 3: METHODOLOGY
# ==================================================================
with tab_method:
    m_left, m_right = st.columns([3, 2], gap="large")

    with m_left:
        st.markdown('<div class="section-title">Recognition Methodology</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-sub">How an input image is converted into a predicted sign.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """
<div class="panel">
    <div class="method-row"><div class="method-idx">01</div><div>
        <div class="method-title">Skin Segmentation</div>
        <div class="method-desc">The image is converted to HSV and thresholded to isolate skin-coloured regions, then cleaned with a median blur and applied as a mask over the grayscale image.</div></div></div>
    <div class="method-row"><div class="method-idx">02</div><div>
        <div class="method-title">Edge Detection</div>
        <div class="method-desc">Canny edge detection is run on the masked image to capture the outline of the hands and fingers.</div></div></div>
    <div class="method-row"><div class="method-idx">03</div><div>
        <div class="method-title">Keypoint Extraction</div>
        <div class="method-desc">SIFT keypoints and descriptors are computed on the edge map, with an ORB fallback when too few features are found.</div></div></div>
    <div class="method-row"><div class="method-idx">04</div><div>
        <div class="method-title">Reference Matching</div>
        <div class="method-desc">Each of the 35 reference signs is scored using edge correlation, template cross-correlation and descriptor matching.</div></div></div>
    <div class="method-row"><div class="method-idx">05</div><div>
        <div class="method-title">Confidence Scoring</div>
        <div class="method-desc">Scores are normalised with a temperature-scaled softmax to produce a ranked list of candidates and a confidence value.</div></div></div>
</div>
""",
            unsafe_allow_html=True,
        )

    with m_right:
        st.markdown('<div class="section-title">Project Details</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-sub">Dataset and system overview.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
<div class="panel">
    <div class="side-item"><span>Dataset</span><span>Custom ISL images</span></div>
    <div class="side-item"><span>Classes</span><span>35</span></div>
    <div class="side-item"><span>Images per class</span><span>1,200</span></div>
    <div class="side-item"><span>Total images</span><span>42,000</span></div>
    <div class="side-item"><span>Benchmark test set</span><span>8,400</span></div>
    <div class="side-item"><span>Reference accuracy</span><span>{engine.accuracy * 100:.2f}%</span></div>
    <div class="side-item"><span>Feature detectors</span><span>SIFT, ORB</span></div>
    <div class="side-item"><span>Interface</span><span>Streamlit</span></div>
    <div class="side-item"><span>API</span><span>FastAPI</span></div>
</div>
""",
            unsafe_allow_html=True,
        )

# ==================================================================
# TAB: OVERVIEW
# ==================================================================
with tab_overview:
    st.markdown('<div class="section-title">Project Overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">An end-to-end computer vision system that recognises Indian Sign Language '
        'alphabets and numerals from images.</div>',
        unsafe_allow_html=True,
    )

    o1, o2 = st.columns(2, gap="large")
    with o1:
        st.markdown(
            """
<div class="panel">
<div class="panel-label">Problem</div>
<div style="color:#e6ebf5; font-size:0.92rem; line-height:1.65;">
Indian Sign Language involves two-handed gestures and has very little standardised public data, which makes
automatic recognition harder than for many other sign languages. The communication gap between signers and
non-signers remains largely unaddressed by accessible software.
</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with o2:
        st.markdown(
            """
<div class="panel">
<div class="panel-label">Solution</div>
<div style="color:#e6ebf5; font-size:0.92rem; line-height:1.65;">
A custom 42,000-image dataset covering 35 signs, a segmentation and feature extraction pipeline, a trained
bag-of-visual-words SVM classifier, and an interactive studio with a REST API for live recognition,
batch processing and evaluation.
</div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title" style="margin-top:8px;">System Architecture</div>', unsafe_allow_html=True)

    def arch_row(title, boxes):
        cells = ""
        for i, (name, desc) in enumerate(boxes):
            cells += (
                '<div style="flex:1; background:#162038; border:1px solid #243049; border-radius:10px; padding:12px 14px;">'
                f'<div style="font-size:0.85rem; font-weight:600; color:#e6ebf5;">{name}</div>'
                f'<div style="font-size:0.74rem; color:#8a97b1; margin-top:3px;">{desc}</div></div>'
            )
            if i < len(boxes) - 1:
                cells += '<div style="color:#3b82f6; font-weight:700; align-self:center;">&rarr;</div>'
        return (
            '<div class="panel"><div class="panel-label">' + title + '</div>'
            '<div style="display:flex; gap:10px; align-items:stretch;">' + cells + '</div></div>'
        )

    st.markdown(
        arch_row(
            "Inference path",
            [
                ("Client", "Streamlit studio or any REST client"),
                ("API layer", "FastAPI: /api/predict, /api/health"),
                ("Preprocessing", "HSV skin mask, median blur, Canny"),
                ("Feature matching", "SIFT / ORB, correlation scoring"),
                ("Classifier output", "Softmax confidence, top candidates"),
            ],
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        arch_row(
            "Training path",
            [
                ("Data capture", "Webcam ROI capture, 1,200 images per class"),
                ("Segmentation", "Skin mask and Canny edges"),
                ("Features", "SURF descriptors"),
                ("Codebook", "MiniBatch K-Means visual words"),
                ("Classifier", "Linear SVM on BoVW histograms"),
            ],
        ),
        unsafe_allow_html=True,
    )

    f1, f2, f3 = st.columns(3, gap="large")
    feats = [
        (f1, "Recognition Studio", "Single-image recognition from camera, upload or samples, with full pipeline inspection."),
        (f2, "Batch Analysis", "Process many images at once, review summary statistics and export results."),
        (f3, "Evaluation Suite", "Accuracy, precision, recall, F1 and a confusion matrix for any results file."),
    ]
    for col, name, desc in feats:
        with col:
            st.markdown(
                f'<div class="panel"><div class="method-title">{name}</div>'
                f'<div class="method-desc">{desc}</div></div>',
                unsafe_allow_html=True,
            )
    f4, f5, f6 = st.columns(3, gap="large")
    feats2 = [
        (f4, "Session History", "Every prediction is logged with confidence and can be exported as CSV."),
        (f5, "API Explorer", "Check service health, send test requests and copy ready-made client snippets."),
        (f6, "Gesture Lexicon", "Browse all 35 reference signs and send any of them to the studio."),
    ]
    for col, name, desc in feats2:
        with col:
            st.markdown(
                f'<div class="panel"><div class="method-title">{name}</div>'
                f'<div class="method-desc">{desc}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-title">Technology Stack</div>', unsafe_allow_html=True)
    st.markdown(
        "".join(
            f'<span class="tag" style="margin:0 8px 8px 0;">{t}</span>'
            for t in [
                "Python", "OpenCV", "NumPy", "scikit-learn", "SIFT / SURF / ORB",
                "SVM", "FastAPI", "Streamlit", "Plotly", "pandas",
            ]
        ),
        unsafe_allow_html=True,
    )

# ==================================================================
# TAB: BATCH ANALYSIS
# ==================================================================
with tab_batch:
    st.markdown('<div class="section-title">Batch Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Upload multiple gesture images, run recognition on all of them and export the results.</div>',
        unsafe_allow_html=True,
    )

    batch_files = st.file_uploader(
        "Upload gesture images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_files",
        label_visibility="collapsed",
    )

    if batch_files and st.button("Run batch analysis", key="run_batch"):
        rows = []
        progress = st.progress(0.0, text="Processing images")
        for i, f in enumerate(batch_files):
            arr = np.frombuffer(f.read(), np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                rows.append({"File": f.name, "Prediction": "Error", "Confidence (%)": 0.0, "Keypoints": 0})
            else:
                r = engine.predict(img)
                rows.append(
                    {
                        "File": f.name,
                        "Prediction": r["prediction"],
                        "Confidence (%)": round(r["confidence"] * 100, 2),
                        "Keypoints": r["num_keypoints"],
                    }
                )
                log_prediction("Batch", r["prediction"], r["confidence"], r["num_keypoints"])
            progress.progress((i + 1) / len(batch_files), text=f"Processed {i + 1} of {len(batch_files)}")
        progress.empty()
        st.session_state["batch_results"] = pd.DataFrame(rows)

        # Batch sequence typing into Word Builder
        batch_seq = "".join([r["Prediction"] for r in rows if r["Prediction"] != "Error"])
        if batch_seq:
            if st.session_state.get("auto_append", True):
                append_to_formed_text(batch_seq)
                st.toast(f"Batch typed sequence '{batch_seq}' into Word Builder!", icon="✍️")

    # Sign-to-Text Word Builder in Batch tab
    render_word_builder(tab_context="batch")

    batch_df = st.session_state.get("batch_results")
    if batch_df is not None and len(batch_df) > 0:
        ok_df = batch_df[batch_df["Prediction"] != "Error"]
        b1, b2, b3, b4 = st.columns(4)
        summary = [
            (b1, str(len(batch_df)), "Images processed"),
            (b2, f"{ok_df['Confidence (%)'].mean():.1f}%" if len(ok_df) else "-", "Mean confidence"),
            (b3, str(ok_df["Prediction"].nunique()), "Distinct signs"),
            (b4, str(int((ok_df["Confidence (%)"] < 50).sum())), "Low confidence (<50%)"),
        ]
        for col, v, l in summary:
            with col:
                st.markdown(
                    f'<div class="kpi"><div class="kpi-value">{v}</div><div class="kpi-label">{l}</div></div>',
                    unsafe_allow_html=True,
                )
        st.write("")
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.markdown('<div class="panel-label">Results</div>', unsafe_allow_html=True)
            st.dataframe(batch_df, use_container_width=True, hide_index=True, height=340)
            st.download_button(
                "Download results (CSV)",
                batch_df.to_csv(index=False).encode("utf-8"),
                file_name="isl_batch_results.csv",
                mime="text/csv",
            )
        with right:
            st.markdown('<div class="panel-label">Prediction Distribution</div>', unsafe_allow_html=True)
            dist = ok_df["Prediction"].value_counts().reset_index()
            dist.columns = ["Sign", "Count"]
            fig = px.bar(dist, x="Sign", y="Count", color_discrete_sequence=["#3b82f6"], height=340)
            fig.update_layout(
                margin=dict(l=0, r=0, t=6, b=0),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(color="#8a97b1"),
                yaxis=dict(color="#8a97b1", gridcolor="#243049"),
                font=dict(family="Inter"),
            )
            st.plotly_chart(fig, use_container_width=True)
    elif not batch_files:
        st.markdown(
            '<div class="empty"><b>No images selected</b>Upload one or more images to begin a batch run.</div>',
            unsafe_allow_html=True,
        )

# ==================================================================
# TAB: EVALUATION
# ==================================================================
with tab_eval:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    @st.cache_data(show_spinner=False)
    def reference_self_test(_engine):
        out = []
        for label in LABELS:
            ref = _engine.reference_data.get(label)
            if ref is not None:
                out.append((label, _engine.predict(ref["image"])["prediction"]))
        return out

    st.markdown('<div class="section-title">Model Evaluation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Quantitative performance metrics computed from a results file '
        'with TrueLabel and PredictedLabel columns.</div>',
        unsafe_allow_html=True,
    )

    eval_src = st.radio(
        "Evaluation source",
        ["Project benchmark file", "Upload results CSV", "Reference set self-test"],
        horizontal=True,
        label_visibility="collapsed",
    )

    y_true, y_pred = None, None
    if eval_src == "Project benchmark file":
        if os.path.exists("submission_svm.csv"):
            d = pd.read_csv("submission_svm.csv")
            y_true = [LABELS[int(v)] for v in d["TrueLabel"]]
            y_pred = [LABELS[int(v)] for v in d["PredictedLabel"]]
            st.caption("Source: submission_svm.csv produced by the SVM training script.")
        else:
            st.info("submission_svm.csv was not found. Run imagePreprocessing.py, or use another source.")
    elif eval_src == "Upload results CSV":
        up = st.file_uploader("Results CSV (class indices 0-34)", type=["csv"], key="eval_csv")
        if up is not None:
            d = pd.read_csv(up)
            try:
                y_true = [LABELS[int(v)] for v in d["TrueLabel"]]
                y_pred = [LABELS[int(v)] for v in d["PredictedLabel"]]
            except Exception:
                st.error("The file must contain integer TrueLabel and PredictedLabel columns in the range 0-34.")
    else:
        pairs = reference_self_test(engine)
        y_true = [p[0] for p in pairs]
        y_pred = [p[1] for p in pairs]
        st.caption(
            "Self-test: the live engine is run on its own 35 reference tiles. "
            "This is a sanity check, not a measure of real-world accuracy."
        )

    if y_true:
        acc = accuracy_score(y_true, y_pred)
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        )
        e1, e2, e3, e4, e5 = st.columns(5)
        for col, v, l in [
            (e1, f"{acc * 100:.2f}%", "Accuracy"),
            (e2, f"{p * 100:.2f}%", "Macro precision"),
            (e3, f"{r * 100:.2f}%", "Macro recall"),
            (e4, f"{f * 100:.2f}%", "Macro F1"),
            (e5, f"{len(y_true):,}", "Samples"),
        ]:
            with col:
                st.markdown(
                    f'<div class="kpi"><div class="kpi-value">{v}</div><div class="kpi-label">{l}</div></div>',
                    unsafe_allow_html=True,
                )

        st.write("")
        cm = confusion_matrix(y_true, y_pred, labels=LABELS)
        normalize = st.checkbox("Normalise rows", value=False)
        cm_show = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
        st.markdown('<div class="panel-label">Confusion Matrix</div>', unsafe_allow_html=True)
        fig_cm = px.imshow(
            cm_show,
            x=LABELS,
            y=LABELS,
            color_continuous_scale=["#0b1120", "#1e3a8a", "#3b82f6", "#bfdbfe"],
            labels=dict(x="Predicted", y="True", color="Value"),
            aspect="auto",
            height=620,
        )
        fig_cm.update_layout(
            margin=dict(l=0, r=0, t=6, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#8a97b1"),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        pc, rc, fc, sc = precision_recall_fscore_support(
            y_true, y_pred, labels=LABELS, zero_division=0
        )
        class_df = pd.DataFrame(
            {
                "Sign": LABELS,
                "Precision (%)": np.round(pc * 100, 2),
                "Recall (%)": np.round(rc * 100, 2),
                "F1 (%)": np.round(fc * 100, 2),
                "Support": sc,
            }
        )
        t_left, t_right = st.columns([3, 2], gap="large")
        with t_left:
            st.markdown('<div class="panel-label">Per-Class Metrics</div>', unsafe_allow_html=True)
            st.dataframe(class_df, use_container_width=True, hide_index=True, height=340)
        with t_right:
            st.markdown('<div class="panel-label">Most Confused Pairs</div>', unsafe_allow_html=True)
            off = [
                (LABELS[i], LABELS[j], int(cm[i, j]))
                for i in range(len(LABELS))
                for j in range(len(LABELS))
                if i != j and cm[i, j] > 0
            ]
            off.sort(key=lambda x: x[2], reverse=True)
            if off:
                st.dataframe(
                    pd.DataFrame(off[:8], columns=["True", "Predicted as", "Count"]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.caption("No misclassifications in this set.")

# ==================================================================
# TAB: HISTORY
# ==================================================================
with tab_history:
    st.markdown('<div class="section-title">Prediction History</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">All predictions made during this session, from the studio and batch runs.</div>',
        unsafe_allow_html=True,
    )
    hist = st.session_state.get("history", [])
    if hist:
        hdf = pd.DataFrame(hist)
        h1, h2, h3 = st.columns(3)
        for col, v, l in [
            (h1, str(len(hdf)), "Total predictions"),
            (h2, f"{hdf['Confidence (%)'].mean():.1f}%", "Mean confidence"),
            (h3, hdf["Prediction"].mode().iloc[0], "Most frequent sign"),
        ]:
            with col:
                st.markdown(
                    f'<div class="kpi"><div class="kpi-value">{v}</div><div class="kpi-label">{l}</div></div>',
                    unsafe_allow_html=True,
                )
        st.write("")
        hl, hr = st.columns([3, 2], gap="large")
        with hl:
            st.markdown('<div class="panel-label">Log</div>', unsafe_allow_html=True)
            st.dataframe(hdf.iloc[::-1], use_container_width=True, hide_index=True, height=340)
        with hr:
            st.markdown('<div class="panel-label">Confidence Over Time</div>', unsafe_allow_html=True)
            fig_h = px.line(
                hdf.reset_index(), x="index", y="Confidence (%)", markers=True,
                color_discrete_sequence=["#3b82f6"], height=340,
            )
            fig_h.update_layout(
                margin=dict(l=0, r=0, t=6, b=0),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="Prediction #", color="#8a97b1"),
                yaxis=dict(color="#8a97b1", gridcolor="#243049"),
                font=dict(family="Inter"),
            )
            st.plotly_chart(fig_h, use_container_width=True)

        d1, d2, _ = st.columns([1, 1, 3])
        with d1:
            st.download_button(
                "Export CSV", hdf.to_csv(index=False).encode("utf-8"),
                file_name="isl_prediction_history.csv", mime="text/csv",
            )
        with d2:
            if st.button("Clear history", key="clear_hist"):
                st.session_state["history"] = []
                st.session_state.pop("last_sig", None)
                st.rerun()
    else:
        st.markdown(
            '<div class="empty"><b>No predictions yet</b>Run a recognition in the studio or a batch to populate the log.</div>',
            unsafe_allow_html=True,
        )

# ==================================================================
# TAB: API EXPLORER
# ==================================================================
with tab_api:
    st.markdown('<div class="section-title">API Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Interact with the FastAPI inference service. '
        'Start it with: uvicorn api_server:app --port 8000</div>',
        unsafe_allow_html=True,
    )

    def call_api(url, payload=None, timeout=30):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"},
            method="POST" if payload is not None else "GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    base_url = st.text_input("API base URL", value="http://localhost:8000", key="api_base").rstrip("/")

    st.markdown(
        """
<div class="panel">
<div class="side-item"><span>GET /api/health</span><span>Service status and class count</span></div>
<div class="side-item"><span>POST /api/predict</span><span>Base64 image in, prediction and pipeline stages out</span></div>
</div>
""",
        unsafe_allow_html=True,
    )

    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.markdown('<div class="panel-label">Health Check</div>', unsafe_allow_html=True)
        if st.button("Check service health", key="api_health"):
            try:
                t0 = time.perf_counter()
                out = call_api(f"{base_url}/api/health", timeout=8)
                ms = (time.perf_counter() - t0) * 1000
                st.success(f"Service reachable. Response time {ms:.0f} ms")
                st.json(out)
            except Exception as e:
                st.error(f"Service unreachable: {e}")
    with a2:
        st.markdown('<div class="panel-label">Prediction Request</div>', unsafe_allow_html=True)
        api_img = st.file_uploader(
            "Test image", type=["jpg", "jpeg", "png"], key="api_img", label_visibility="collapsed"
        )
        if api_img is not None and st.button("Send request", key="api_send"):
            import base64

            b64 = base64.b64encode(api_img.getvalue()).decode("utf-8")
            try:
                t0 = time.perf_counter()
                out = call_api(f"{base_url}/api/predict", {"image": b64})
                ms = (time.perf_counter() - t0) * 1000
                st.success(f"Response received in {ms:.0f} ms")
                out.pop("stages", None)
                st.json(out)
            except Exception as e:
                st.error(f"Request failed: {e}")

    st.markdown('<div class="section-title" style="margin-top:12px;">Client Snippets</div>', unsafe_allow_html=True)
    s1, s2 = st.tabs(["Python", "curl"])
    with s1:
        st.code(
            f'''import base64, requests

with open("gesture.jpg", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

resp = requests.post("{base_url}/api/predict", json={{"image": image_b64}})
data = resp.json()
print(data["prediction"], data["confidence"])''',
            language="python",
        )
    with s2:
        st.code(
            f'''curl -X POST {base_url}/api/predict \\
  -H "Content-Type: application/json" \\
  -d '{{"image": "<base64-encoded-image>"}}'

curl {base_url}/api/health''',
            language="bash",
        )