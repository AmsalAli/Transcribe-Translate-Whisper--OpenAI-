# file: app.py
"""Streamlit app for local Whisper transcription + translation.
Why: Single‑file deployable app with cached model loading and optional TTS.
"""
from __future__ import annotations
import os
import io
import sys
import tempfile
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

import streamlit as st

# Whisper (local) + Torch
import torch
import whisper  # installs the original OpenAI Whisper (PyTorch)

# Optional TTS (cloud)
from gtts import gTTS

# -----------------------------
# Configuration
# -----------------------------
SUPPORTED_UPLOAD_TYPES = ["mp3", "wav", "m4a", "ogg", "flac"]
MODEL_CHOICES = ["tiny", "base", "small", "medium", "large-v2"]  # wide host support
LANG_CODE = {
    "Auto": None,
    "English": "en", "French": "fr", "Spanish": "es", "German": "de", "Italian": "it",
    "Portuguese": "pt", "Russian": "ru", "Arabic": "ar", "Turkish": "tr", "Hindi": "hi",
    "Chinese": "zh", "Japanese": "ja", "Korean": "ko",
}

# -----------------------------
# Utilities
# -----------------------------
@dataclass
class TranscriptionResult:
    text: str
    segments: Optional[List[Dict[str, Any]]] = None
    language: Optional[str] = None


def _device() -> str:
    # Why: fp16 is only supported on CUDA
    return "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource(show_spinner=False)
def load_model(name: str):
    dev = _device()
    return whisper.load_model(name, device=dev)


def save_uploaded_temp(uploaded) -> str:
    # Why: Whisper expects a real file path
    suffix = os.path.splitext(uploaded.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        return tmp.name


def to_srt(segments: List[Dict[str, Any]]) -> str:
    # Why: Simple export for subtitles
    def fmt(t: float) -> str:
        h = int(t // 3600); m = int((t % 3600) // 60); s = int(t % 60); ms = int((t - int(t)) * 1000)
        return f"{h:02}:{m:02}:{s:02},{ms:03}"

    lines = []
    for i, seg in enumerate(segments, 1):
        start = fmt(float(seg.get("start", 0.0)))
        end = fmt(float(seg.get("end", 0.0)))
        text = seg.get("text", "").strip()
        lines.append(f"{i}\n{start} --> {end}\n{text}\n")
    return "\n".join(lines)


# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Whisper Transcribe & Translate", page_icon="🎤", layout="centered")
st.title("🎤 Whisper Transcribe & Translate")
st.caption("Local Whisper (no API), deployable anywhere. Optional TTS via gTTS.")

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", MODEL_CHOICES, index=2, help="Larger models are more accurate but slower.")
    task = st.radio("Task", ["transcribe", "translate"], horizontal=True)
    src_lang_label = st.selectbox("Source language", list(LANG_CODE.keys()), index=0, help="Use Auto unless you know the source.")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1, help="Higher can improve tricky audio at cost of consistency.")
    enable_tts = st.checkbox("Synthesize speech (gTTS)", value=False, help="Requires internet to reach Google TTS.")
    tts_lang_label = st.selectbox("TTS language", list(LANG_CODE.keys())[1:], index=0, disabled=not enable_tts)

    dev = _device()
    st.write(f"**Device:** `{dev}`")
    if dev == "cpu":
        st.info("GPU not detected; transcription may be slower.")

uploaded = st.file_uploader("Upload audio", type=SUPPORTED_UPLOAD_TYPES)
run = st.button("Run")

# -----------------------------
# Inference
# -----------------------------
if run:
    if not uploaded:
        st.error("Please upload an audio file.")
        st.stop()

    # Persist upload
    wav_path = save_uploaded_temp(uploaded)

    # Prepare kwargs
    kwargs = {
        "task": task,
        "temperature": temperature,
    }
    if LANG_CODE[src_lang_label]:
        kwargs["language"] = LANG_CODE[src_lang_label]

    # Load model lazily
    with st.spinner("Loading model..."):
        model = load_model(model_name)

    # Transcribe
    with st.spinner("Transcribing..."):
        result = model.transcribe(wav_path, **kwargs)
        text = result.get("text", "").strip()
        segments = result.get("segments")
        lang = result.get("language")

    st.success("Done!")
    st.subheader("Text")
    st.text_area("", value=text, height=200)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button("Download .txt", data=text, file_name="transcript.txt")
    with col2:
        if segments:
            srt = to_srt(segments)
            st.download_button("Download .srt", data=srt, file_name="transcript.srt")
    with col3:
        st.write("")

    # Optional TTS
    if enable_tts and text:
        out_lang = LANG_CODE[tts_lang_label] or "en"
        try:
            tts = gTTS(text, lang=out_lang)
            buf = io.BytesIO()
            tts.write_to_fp(buf)
            buf.seek(0)
            st.audio(buf.read(), format="audio/mp3")
        except Exception as e:
            st.warning(f"TTS failed: {e}")

    # Cleanup temp file
    try:
        os.remove(wav_path)
    except OSError:
        pass