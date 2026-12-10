"""
KuralNiti - Single-file desktop prototype
An Explainable Vernacular AI Assistant for Indian Government welfare
and women's empowerment schemes.

This version keeps the original language, prompt, Gemini chat, speech
recognition and TTS features. Google Search grounding is OFF by default
so the first API test is a plain text request.

Install:
    py -3.11 -m pip install --upgrade google-genai edge-tts gTTS pygame SpeechRecognition

Optional microphone support on Windows:
    Install a compatible PyAudio wheel separately. If PyAudio is unavailable,
    KuralNiti automatically uses typed input.

Set your API key in PowerShell (do not paste it into this source file):
    $env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"

Run:
    py -3.11 kuralniti.py

Optional Google Search grounding (only after plain text works and your
Google AI Studio project/tier supports it):
    $env:KURALNITI_ENABLE_SEARCH = "true"
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any

from google import genai
from google.genai import types

# Voice features are optional. The chatbot still works with typed input
# if one or more audio packages are missing.
try:
    import edge_tts
except ImportError:
    edge_tts = None

try:
    from gtts import gTTS
except ImportError:
    gTTS = None

try:
    import pygame
except ImportError:
    pygame = None

try:
    import speech_recognition as sr
except ImportError:
    sr = None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_NAME = "KuralNiti"
PROJECT_SUBTITLE = (
    "An Explainable Vernacular AI Assistant for Navigating "
    "Indian Government's People and Women's Empowerment Schemes"
)

# Gemini 2.5 Flash was retired on 20 October 2026.
# This is the current replacement model selected for this project.
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

# Keep False for the first test. Search grounding can have separate
# availability and billing/quota requirements.
ENABLE_GOOGLE_SEARCH = (
    os.getenv("KURALNITI_ENABLE_SEARCH", "false").strip().lower()
    in {"1", "true", "yes", "on"}
)

LISTEN_TIMEOUT = 8
PHRASE_TIME_LIMIT = 15
SPEECH_RATE = "-5%"
MAX_TRANSIENT_RETRIES = 2

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s: %(message)s",
)
log = logging.getLogger(PROJECT_NAME)


# ---------------------------------------------------------------------------
# Languages
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Language:
    name: str
    stt_code: str
    edge_voice: str | None
    gtts_code: str
    aliases: tuple[str, ...] = field(default_factory=tuple)


LANGUAGES: dict[str, Language] = {
    "1": Language("Hindi (हिन्दी)", "hi-IN", "hi-IN-SwaraNeural", "hi",
                  ("hindi", "हिन्दी")),
    "2": Language("Tamil (தமிழ்)", "ta-IN", "ta-IN-PallaviNeural", "ta",
                  ("tamil", "தமிழ்")),
    "3": Language("Telugu (తెలుగు)", "te-IN", "te-IN-ShrutiNeural", "te",
                  ("telugu", "తెలుగు")),
    "4": Language("Bengali (বাংলা)", "bn-IN", "bn-IN-TanishaaNeural", "bn",
                  ("bengali", "bangla", "বাংলা")),
    "5": Language("Marathi (मराठी)", "mr-IN", "mr-IN-AarohiNeural", "mr",
                  ("marathi", "मराठी")),
    "6": Language("Gujarati (ગુજરાતી)", "gu-IN", "gu-IN-DhwaniNeural", "gu",
                  ("gujarati", "ગુજરાતી")),
    "7": Language("Kannada (ಕನ್ನಡ)", "kn-IN", "kn-IN-SapnaNeural", "kn",
                  ("kannada", "ಕನ್ನಡ")),
    "8": Language("Malayalam (മലയാളം)", "ml-IN", "ml-IN-SobhanaNeural", "ml",
                  ("malayalam", "മലയാളം")),
    "9": Language("Urdu (اردو)", "ur-IN", "ur-IN-GulNeural", "ur",
                  ("urdu", "اردو")),
    "10": Language("Punjabi (ਪੰਜਾਬੀ)", "pa-IN", None, "pa",
                   ("punjabi", "ਪੰਜਾਬੀ")),
    "11": Language("English (India)", "en-IN", "en-IN-NeerjaNeural", "en",
                   ("english", "indian english")),
}

DEFAULT_ENGLISH = LANGUAGES["11"]

EXIT_WORDS = (
    "exit", "quit", "goodbye", "bye bye",
    "बंद करो", "நிறுத்து", "बाहर निकलो",
)
LANGUAGE_PHRASES = (
    "change language", "switch language", "change the language",
    "भाषा बदलो", "भाषा बदलें", "மொழியை மாற்று", "மொழி மாற்று",
)

_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF"
    "\U0001F000-\U0001F2FF\uFE0F]+"
)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def clean_for_speech(text: str) -> str:
    """Remove Markdown symbols, links and emoji before speech synthesis."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = _EMOJI_RE.sub(" ", text)
    text = re.sub(r"[*_#`~>•]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_command(text: str, phrases: tuple[str, ...]) -> bool:
    text = text.lower().strip()
    for phrase in phrases:
        if phrase.isascii():
            if re.search(rf"\b{re.escape(phrase)}\b", text):
                return True
        elif phrase in text:
            return True
    return False


def match_language(user_input: str) -> Language | None:
    cleaned = user_input.strip().lower()

    if cleaned in LANGUAGES:
        return LANGUAGES[cleaned]

    for language in LANGUAGES.values():
        if any(alias in cleaned for alias in language.aliases):
            return language

    return None


# ---------------------------------------------------------------------------
# Voice output (optional)
# ---------------------------------------------------------------------------

def init_audio() -> bool:
    if pygame is None:
        print("ℹ️ pygame is not installed. Voice playback is disabled.")
        return False

    try:
        if not pygame.mixer.get_init():
            pygame.mixer.init()
        return True
    except Exception as exc:
        log.warning("Audio playback unavailable: %s", exc)
        return False


async def edge_tts_save(text: str, voice: str, path: str) -> None:
    await edge_tts.Communicate(
        text,
        voice,
        rate=SPEECH_RATE,
    ).save(path)


def synthesize_speech(text: str, language: Language, path: str) -> bool:
    """Try Edge TTS first, then gTTS. Return True when an audio file is made."""
    if edge_tts is not None and language.edge_voice:
        try:
            asyncio.run(edge_tts_save(text, language.edge_voice, path))
            if os.path.getsize(path) > 0:
                return True
        except Exception as exc:
            log.warning("Edge TTS failed; trying gTTS fallback: %s", exc)

    if gTTS is not None:
        try:
            gTTS(text=text, lang=language.gtts_code).save(path)
            return os.path.getsize(path) > 0
        except Exception as exc:
            log.warning("gTTS failed: %s", exc)

    return False


def speak(text: str, language: Language, audio_ready: bool) -> None:
    if not audio_ready or pygame is None:
        return

    clean_text = clean_for_speech(text)
    if not clean_text:
        return

    file_descriptor, audio_path = tempfile.mkstemp(suffix=".mp3")
    os.close(file_descriptor)

    try:
        if not synthesize_speech(clean_text, language, audio_path):
            print("ℹ️ Speech generation unavailable; continuing with text.")
            return

        pygame.mixer.music.load(audio_path)
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            time.sleep(0.1)

    except KeyboardInterrupt:
        pygame.mixer.music.stop()
        print("⏭️ Speech skipped.")
    except Exception as exc:
        log.warning("Could not play audio: %s", exc)
    finally:
        try:
            pygame.mixer.music.unload()
        except Exception:
            pass
        try:
            os.remove(audio_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Speech input (optional)
# ---------------------------------------------------------------------------

def make_recognizer():
    if sr is None:
        return None

    recognizer = sr.Recognizer()
    recognizer.dynamic_energy_threshold = True
    recognizer.pause_threshold = 0.9
    return recognizer


def calibrate_microphone(recognizer) -> bool:
    if sr is None or recognizer is None:
        print("ℹ️ SpeechRecognition is unavailable. Use typed input.")
        return False

    try:
        with sr.Microphone() as source:
            print("🎚️ Calibrating microphone for background noise...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
        return True
    except (OSError, AttributeError) as exc:
        print(f"ℹ️ Microphone/PyAudio unavailable. Use typed input. ({exc})")
        return False


def listen(
    recognizer,
    stt_code: str,
    use_microphone: bool,
    prompt_label: str = "speak now",
) -> str | None:
    if not use_microphone or sr is None or recognizer is None:
        typed = input("\n⌨️ Type your input: ").strip()
        return typed or None

    try:
        with sr.Microphone() as source:
            print(f"\n🎙️ Listening... ({prompt_label})")
            audio = recognizer.listen(
                source,
                timeout=LISTEN_TIMEOUT,
                phrase_time_limit=PHRASE_TIME_LIMIT,
            )

        print("⏳ Recognizing speech...")
        result = recognizer.recognize_google(audio, language=stt_code)
        return result.strip() or None

    except sr.WaitTimeoutError:
        print("⌛ No speech detected.")
    except sr.UnknownValueError:
        print("❓ Could not understand audio. Please try again.")
    except sr.RequestError as exc:
        print(f"⚠️ Speech recognition service error: {exc}")
    except (OSError, AttributeError) as exc:
        print(f"⚠️ Microphone unavailable; switching to typed input. ({exc})")
        typed = input("\n⌨️ Type your input: ").strip()
        return typed or None

    return None


# ---------------------------------------------------------------------------
# Language selection
# ---------------------------------------------------------------------------

def select_language(recognizer, use_microphone: bool,
                    is_startup: bool = True,
                    audio_ready: bool = False) -> Language:
    print(f"\n=== {PROJECT_NAME}: Choose Your Language ===")
    for number, language in LANGUAGES.items():
        print(f"{number:>3}. {language.name}")

    if is_startup:
        speak(
            f"Welcome to {PROJECT_NAME}. Please select your preferred language, "
            "such as Hindi, Tamil, Telugu, Bengali, Marathi, or English.",
            DEFAULT_ENGLISH,
            audio_ready,
        )

    while True:
        hint = "(or press Enter to choose by voice)" if use_microphone else ""
        choice = input(f"\nEnter language number/name {hint}: ").strip()

        if not choice and use_microphone:
            spoken = listen(
                recognizer,
                "en-IN",
                use_microphone,
                "say your language, e.g., Tamil, Hindi, Telugu",
            )
            if not spoken:
                print("❌ Could not hear a language. Please type it.")
                continue
            print(f"🗣️ You said: {spoken}")
            choice = spoken

        language = match_language(choice)
        if language:
            print(f"\n✅ Selected Language: {language.name}")
            return language

        print(
            f"❌ Language not recognized. Enter a number "
            f"(1-{len(LANGUAGES)}) or a language name."
        )


# ---------------------------------------------------------------------------
# Gemini AI
# ---------------------------------------------------------------------------

def build_system_prompt(language_name: str) -> str:
    """Original KuralNiti system prompt, preserved from the supplied source."""
    return (
        f"You are {PROJECT_NAME}, {PROJECT_SUBTITLE}. "
        "You help citizens understand Indian Central Government people welfare and "
        "women's empowerment schemes (such as PM-KISAN, Ayushman Bharat, PM Awas Yojana, "
        "Mudra Yojana, Sukanya Samriddhi Yojana, Lakhpati Didi, PM Matru Vandana Yojana, "
        "Beti Bachao Beti Padhao, Ujjwala Yojana, and PM Vishwakarma). "
        f"Always reply strictly in {language_name}. "
        "Keep answers short (3 to 5 simple sentences), jargon-free, and natural for spoken audio. "
        "Do NOT use markdown, bullet points, asterisks, links, or emojis. "
        "Be explainable: state the key benefits, why a person qualifies (basic eligibility "
        "criteria), and the required documents when asked. "
        "If you are unsure about a figure or rule, say so instead of guessing. "
        "Stay on topic: politely decline questions unrelated to government schemes. "
        "Always remind the user to verify final eligibility and apply on the official "
        "portal myscheme.gov.in."
    )


def create_chat_session(client: genai.Client, language: Language):
    """Create a chat. Search grounding is optional and OFF for the first test."""
    config_args: dict[str, Any] = {
        "system_instruction": build_system_prompt(language.name),
        "temperature": 0.3,
    }

    if ENABLE_GOOGLE_SEARCH:
        config_args["tools"] = [
            types.Tool(google_search=types.GoogleSearch())
        ]

    generation_config = types.GenerateContentConfig(**config_args)

    return client.chats.create(
        model=MODEL_NAME,
        config=generation_config,
    )


def explain_api_error(exc: Exception) -> None:
    """Print practical guidance for common Gemini API errors."""
    message = str(exc)
    lower_message = message.lower()

    print(f"\n⚠️ Gemini API error: {message}")

    if "429" in message or "resource_exhausted" in lower_message:
        print("\nPossible cause: Gemini quota or rate limit was exceeded.")
        print("Check Google AI Studio > Rate Limit, Usage and Logs.")
        print("Repeated retries will not fix a daily quota or billing restriction.")
        if ENABLE_GOOGLE_SEARCH:
            print(
                "Google Search grounding is currently enabled. "
                "For diagnosis, turn it off and test plain text first."
            )
    elif "404" in message or "not_found" in lower_message:
        print("\nThe model/resource was not found or is unavailable to this API key.")
        print(f"Current model setting: {MODEL_NAME}")
        print("Check the model ID in Google's current Gemini API model list.")
    elif "403" in message or "permission_denied" in lower_message:
        print("\nThe API key/project may not have permission to use this API or model.")
        print("Check that the key belongs to the intended Google AI Studio project.")
    elif "400" in message or "invalid_argument" in lower_message:
        print("\nThe request contains an unsupported or invalid parameter.")
        print("Check the model and generation configuration.")


def ask(chat, prompt: str) -> str | None:
    """
    Send a message.
    Retry only temporary server errors; do not retry 429 quota failures.
    """
    for attempt in range(1, MAX_TRANSIENT_RETRIES + 2):
        try:
            response = chat.send_message(prompt)
            answer = (response.text or "").strip()

            if answer:
                return answer

            print("⚠️ Gemini returned an empty response.")
            return None

        except Exception as exc:
            message = str(exc)
            is_rate_limit = "429" in message or "resource_exhausted" in message.lower()
            is_not_found = "404" in message or "not_found" in message.lower()
            is_transient = any(
                code in message for code in ("500", "502", "503", "504")
            )

            if is_rate_limit or is_not_found or not is_transient:
                explain_api_error(exc)
                return None

            if attempt <= MAX_TRANSIENT_RETRIES:
                wait_seconds = 2 ** attempt
                print(
                    f"⚠️ Temporary server error. "
                    f"Retrying in {wait_seconds} seconds "
                    f"({attempt}/{MAX_TRANSIENT_RETRIES})..."
                )
                time.sleep(wait_seconds)
            else:
                explain_api_error(exc)

    return None


def respond(chat, prompt: str, language: Language, audio_ready: bool) -> None:
    reply = ask(chat, prompt)

    if reply:
        print(f"\n🤖 {PROJECT_NAME}: {reply}")
        speak(reply, language, audio_ready)
    else:
        print("\n⚠️ Sorry, I couldn't get an answer. Please try again later.")


def greet_user(chat, language: Language, audio_ready: bool) -> None:
    respond(
        chat,
        f"Give a 1-sentence warm welcome introducing yourself as {PROJECT_NAME} "
        "and asking which Indian Government people or women's empowerment scheme "
        "they want to know about.",
        language,
        audio_ready,
    )


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 76)
    print(f"  {PROJECT_NAME}")
    print(f"  {PROJECT_SUBTITLE}")
    print("=" * 76)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        print("\n❌ GEMINI_API_KEY was not found.")
        print("In PowerShell, set it for this terminal session:")
        print('$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"')
        print("Then run: py -3.11 kuralniti.py")
        return

    print(f"\nAI model: {MODEL_NAME}")
    print(f"Google Search grounding: {'ON' if ENABLE_GOOGLE_SEARCH else 'OFF'}")

    try:
        client = genai.Client(api_key=api_key)
    except Exception as exc:
        print(f"\n❌ Could not initialize Gemini client: {exc}")
        return

    audio_ready = init_audio()
    recognizer = make_recognizer()
    use_microphone = calibrate_microphone(recognizer)

    try:
        language = select_language(
            recognizer,
            use_microphone,
            is_startup=True,
            audio_ready=audio_ready,
        )
        chat = create_chat_session(client, language)

        print(
            f"\n🚀 {PROJECT_NAME} is ready in {language.name}! "
            f"(model: {MODEL_NAME})"
        )
        print("Type 'change language' to switch languages.")
        print("Type 'exit' to quit.")
        greet_user(chat, language, audio_ready)

        while True:
            user_text = listen(
                recognizer,
                language.stt_code,
                use_microphone,
            )

            if not user_text:
                continue

            print(f"\n👤 You: {user_text}")

            if contains_command(user_text, EXIT_WORDS):
                print(f"\n👋 Thank you for using {PROJECT_NAME}. Goodbye!")
                break

            if contains_command(user_text, LANGUAGE_PHRASES):
                language = select_language(
                    recognizer,
                    use_microphone,
                    is_startup=False,
                    audio_ready=audio_ready,
                )
                # A fresh chat is created so the new language system prompt
                # applies to all subsequent responses.
                chat = create_chat_session(client, language)
                print(f"🔄 Language switched to {language.name}.")
                greet_user(chat, language, audio_ready)
                continue

            respond(chat, user_text, language, audio_ready)

    except KeyboardInterrupt:
        print(f"\n👋 Interrupted. Goodbye from {PROJECT_NAME}!")
    except Exception as exc:
        explain_api_error(exc)
    finally:
        if pygame is not None and audio_ready:
            try:
                pygame.mixer.quit()
            except Exception:
                pass


if __name__ == "__main__":
    main()
