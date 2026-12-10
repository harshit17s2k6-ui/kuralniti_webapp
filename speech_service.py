"""
Browser-compatible speech-to-text (STT) and text-to-speech (TTS) service.

Adapted from kuralniti_backup.py.py for web browsers (Android and Windows):
- No PyAudio or server microphone access (transcribes browser WAV bytes).
- No pygame or temp audio files (generates in-memory MP3 bytes for st.audio).
- Preserves Edge TTS primary, gTTS fallback (and Punjabi gTTS), and speech cleanup.
Compatible with Python 3.11.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import io
import logging
import re

from config import PROJECT_NAME, SPEECH_RATE, Language

# Voice features remain optional so text chat continues even if an audio
# dependency is temporarily unavailable.
try:
    import edge_tts
except ImportError:
    edge_tts = None

try:
    from gtts import gTTS
except ImportError:
    gTTS = None

try:
    import speech_recognition as sr
except ImportError:
    sr = None

log = logging.getLogger(PROJECT_NAME)

_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF"
    "\U0001F000-\U0001F2FF\uFE0F]+"
)


def is_stt_available() -> bool:
    """Return True when SpeechRecognition is installed."""
    return sr is not None


def is_tts_available() -> bool:
    """Return True when at least one TTS backend (edge-tts or gTTS) is installed."""
    return edge_tts is not None or gTTS is not None


def clean_for_speech(text: str) -> str:
    """Remove Markdown symbols, links and emoji before speech synthesis."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = _EMOJI_RE.sub(" ", text)
    text = re.sub(r"[*_#`~>•]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Text-to-speech (in-memory MP3 bytes)
# ---------------------------------------------------------------------------

async def _edge_tts_stream_bytes(text: str, voice: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice, rate=SPEECH_RATE)
    audio_buffer = bytearray()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            audio_buffer.extend(chunk["data"])
    return bytes(audio_buffer)


def _run_edge_tts(text: str, voice: str) -> bytes:
    """Run Edge TTS in an isolated thread/event loop so it is safe inside Streamlit."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(asyncio.run, _edge_tts_stream_bytes(text, voice))
        return future.result()


def synthesize_speech_bytes(text: str, language: Language) -> bytes | None:
    """
    Generate MP3 audio bytes in memory.
    Tries Edge TTS first (when language.edge_voice is set), then falls back to gTTS.
    Punjabi (edge_voice=None) uses gTTS directly.
    """
    clean_text = clean_for_speech(text)
    if not clean_text:
        return None

    if edge_tts is not None and language.edge_voice:
        try:
            audio_bytes = _run_edge_tts(clean_text, language.edge_voice)
            if audio_bytes:
                return audio_bytes
        except Exception as exc:
            log.warning("Edge TTS failed; trying gTTS fallback: %s", exc)

    if gTTS is not None:
        try:
            buffer = io.BytesIO()
            gTTS(text=clean_text, lang=language.gtts_code).write_to_fp(buffer)
            audio_bytes = buffer.getvalue()
            if audio_bytes:
                return audio_bytes
        except Exception as exc:
            log.warning("gTTS failed: %s", exc)

    return None


# ---------------------------------------------------------------------------
# Speech-to-text (browser WAV audio bytes)
# ---------------------------------------------------------------------------

def make_recognizer():
    """Create a SpeechRecognition Recognizer with the original KuralNiti settings."""
    if sr is None:
        return None

    recognizer = sr.Recognizer()
    recognizer.dynamic_energy_threshold = True
    recognizer.pause_threshold = 0.9
    return recognizer


def transcribe_wav_bytes(
    audio_bytes: bytes,
    stt_code: str,
) -> tuple[str | None, str | None]:
    """
    Transcribe recorded WAV audio bytes from the browser microphone.
    Returns (transcript, error_message).
    """
    if sr is None:
        return None, "Speech recognition library is unavailable. Please type your question."

    if not audio_bytes:
        return None, "No audio was captured. Please record again or type your question."

    recognizer = make_recognizer()
    if recognizer is None:
        return None, "Speech recognizer could not be initialized."

    try:
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio = recognizer.record(source)

        result = recognizer.recognize_google(audio, language=stt_code)
        cleaned = result.strip()
        if cleaned:
            return cleaned, None
        return None, "Could not hear any clear speech. Please try again."

    except sr.UnknownValueError:
        return None, "Could not understand the audio. Please speak clearly and try again."
    except sr.RequestError as exc:
        return None, f"Speech recognition service error: {exc}"
    except Exception as exc:
        log.warning("Audio transcription error: %s", exc)
        return (
            None,
            "Could not process the recorded audio format. "
            "Please try recording again or type your question.",
        )

