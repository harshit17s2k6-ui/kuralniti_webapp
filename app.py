"""
KuralNiti Streamlit web application entry point.

Responsive, mobile-first web interface for Android and Windows browsers.
Compatible with Python 3.11.
"""

from __future__ import annotations

import hashlib
from typing import Any

import streamlit as st

from config import (
    ENABLE_GOOGLE_SEARCH,
    EXIT_WORDS,
    LANGUAGE_PHRASES,
    LANGUAGES,
    MODEL_NAME,
    PROJECT_NAME,
    PROJECT_SUBTITLE,
    Language,
    contains_command,
    match_language,
)
from gemini_service import (
    ask,
    create_chat_session,
    create_client,
    explain_api_error,
    get_api_key,
    greet_user,
)
from speech_service import (
    is_stt_available,
    is_tts_available,
    synthesize_speech_bytes,
    transcribe_wav_bytes,
)

# ---------------------------------------------------------------------------
# Page config (must be the first Streamlit command)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=f"{PROJECT_NAME} – Vernacular AI Welfare Assistant",
    page_icon="🪷",
    layout="centered",
    initial_sidebar_state="collapsed",
)

EXAMPLE_PROMPTS: tuple[tuple[str, str], ...] = (
    ("PM-KISAN", "Explain PM-KISAN benefits, basic eligibility, and required documents."),
    ("Lakhpati Didi", "Explain Lakhpati Didi scheme benefits, eligibility, and documents."),
    ("Sukanya Samriddhi", "Explain Sukanya Samriddhi Yojana benefits, eligibility, and documents."),
    ("Ayushman Bharat", "Explain Ayushman Bharat benefits, eligibility, and required documents."),
    ("Ujjwala Yojana", "Explain Ujjwala Yojana benefits, eligibility, and required documents."),
    ("PM Matru Vandana", "Explain PM Matru Vandana Yojana benefits, eligibility, and documents."),
)


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

def inject_custom_css() -> None:
    """Apply clean, mobile-first responsive styling."""
    st.markdown(
        """
        <style>
        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                         "Noto Sans", Arial, sans-serif;
        }
        .block-container {
            padding-top: 1.1rem;
            padding-bottom: 2.2rem;
            max-width: 820px;
        }
        .kural-hero {
            padding: 1.05rem 1.25rem;
            border-radius: 16px;
            border: 1px solid rgba(230, 81, 0, 0.22);
            border-left: 5px solid #E65100;
            background: linear-gradient(
                135deg,
                rgba(255, 153, 51, 0.10),
                rgba(19, 136, 8, 0.06)
            );
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
            margin-bottom: 0.9rem;
        }
        .kural-title {
            font-size: 1.6rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            margin: 0 0 0.25rem 0;
            line-height: 1.2;
        }
        .kural-subtitle {
            font-size: 0.93rem;
            opacity: 0.88;
            margin: 0;
            line-height: 1.45;
        }
        .kural-badges {
            margin-top: 0.65rem;
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .kural-badge {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 500;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            border: 1px solid rgba(128, 128, 128, 0.28);
            background: rgba(255, 255, 255, 0.75);
        }
        [data-testid="stChatMessage"] {
            border-radius: 14px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.5rem;
            border: 1px solid rgba(128, 128, 128, 0.14);
        }
        audio {
            width: 100%;
            max-width: 420px;
            margin-top: 0.35rem;
        }
        div.stButton > button {
            min-height: 44px;
            border-radius: 10px;
            font-weight: 500;
            transition: transform 0.08s ease;
        }
        div.stButton > button:active {
            transform: scale(0.99);
        }
        .kural-footer {
            text-align: center;
            font-size: 0.78rem;
            opacity: 0.75;
            margin-top: 0.6rem;
        }
        @media (max-width: 640px) {
            .block-container {
                padding-left: 0.75rem;
                padding-right: 0.75rem;
                padding-top: 0.8rem;
            }
            .kural-hero {
                padding: 0.9rem 1rem;
                border-radius: 14px;
            }
            .kural-title {
                font-size: 1.32rem;
            }
            .kural-subtitle {
                font-size: 0.85rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Session & AI helpers
# ---------------------------------------------------------------------------

def get_current_language() -> Language:
    key = st.session_state.get("language_key", "11")
    return LANGUAGES.get(key, LANGUAGES["11"])


def generate_tts_if_enabled(text: str, language: Language) -> bytes | None:
    if not st.session_state.get("voice_enabled", True):
        return None
    if not is_tts_available():
        return None
    with st.spinner("Preparing voice audio..."):
        return synthesize_speech_bytes(text, language)


def init_client() -> tuple[Any | None, str | None]:
    if st.session_state.get("gemini_client") is not None:
        return st.session_state["gemini_client"], None

    api_key = get_api_key()
    if not api_key:
        return (
            None,
            "GEMINI_API_KEY was not found. Configure it in `.streamlit/secrets.toml` "
            "(for Streamlit) or as the `GEMINI_API_KEY` environment variable.",
        )

    try:
        client = create_client(api_key)
        st.session_state["gemini_client"] = client
        return client, None
    except Exception as exc:
        return None, f"Could not initialize Gemini client: {exc}"


def start_fresh_chat(client: Any, language: Language, add_greeting: bool = True) -> None:
    """Create a fresh Gemini chat session for the given language."""
    try:
        chat = create_chat_session(client, language)
    except Exception as exc:
        st.session_state["chat"] = None
        st.session_state["startup_error"] = explain_api_error(exc)
        return

    st.session_state["chat"] = chat
    st.session_state["startup_error"] = None
    st.session_state["messages"] = []
    st.session_state["ended"] = False
    st.session_state["confirm_clear"] = False
    st.session_state["awaiting_language_choice"] = False

    if add_greeting:
        with st.spinner(f"Starting {PROJECT_NAME} in {language.name}..."):
            reply, error = greet_user(chat)
        if reply:
            audio_bytes = generate_tts_if_enabled(reply, language)
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": reply,
                    "audio": audio_bytes,
                    "is_new": True,
                }
            )
        elif error:
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": (
                        f"Welcome to {PROJECT_NAME}! I am ready in {language.name}, "
                        "though the initial greeting could not be fetched right now."
                    ),
                    "audio": None,
                    "error": error,
                    "is_new": False,
                }
            )


def switch_language(client: Any, new_key: str) -> None:
    """Switch active language and open a fresh Gemini session for its system prompt."""
    st.session_state["language_key"] = new_key
    st.session_state["lang_widget_version"] = (
        st.session_state.get("lang_widget_version", 0) + 1
    )
    new_language = get_current_language()
    start_fresh_chat(client, new_language, add_greeting=True)


def init_session_state(client: Any | None) -> None:
    defaults: dict[str, Any] = {
        "language_key": "11",
        "lang_widget_version": 0,
        "messages": [],
        "voice_enabled": is_tts_available(),
        "confirm_clear": False,
        "ended": False,
        "awaiting_language_choice": False,
        "pending_prompt": None,
        "pills_widget_version": 0,
        "last_audio_digest": None,
        "audio_widget_key": 0,
        "chat": None,
        "startup_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if client is not None and st.session_state["chat"] is None and not st.session_state["startup_error"]:
        start_fresh_chat(client, get_current_language(), add_greeting=True)


# ---------------------------------------------------------------------------
# Message processing
# ---------------------------------------------------------------------------

def append_assistant_message(
    text: str,
    language: Language,
    synthesize: bool = True,
    error: str | None = None,
) -> None:
    audio_bytes = generate_tts_if_enabled(text, language) if synthesize else None
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": text,
            "audio": audio_bytes,
            "error": error,
            "is_new": True,
        }
    )


def handle_user_message(client: Any, user_text: str) -> None:
    """Process typed or transcribed user text, preserving original command behavior."""
    cleaned = user_text.strip()
    if not cleaned:
        return

    language = get_current_language()
    st.session_state["messages"].append(
        {"role": "user", "content": cleaned, "audio": None, "is_new": False}
    )

    # 1. Exit command
    if contains_command(cleaned, EXIT_WORDS):
        goodbye = (
            f"Thank you for using {PROJECT_NAME}. Goodbye! "
            "Tap Start New Chat whenever you need help again."
        )
        append_assistant_message(goodbye, language, synthesize=True)
        st.session_state["ended"] = True
        st.session_state["awaiting_language_choice"] = False
        return

    # 2. If the previous turn asked the user which language they want
    if st.session_state.get("awaiting_language_choice"):
        st.session_state["awaiting_language_choice"] = False
        matched = match_language(cleaned)
        if matched:
            target_key = next(
                (k for k, lang in LANGUAGES.items() if lang == matched),
                st.session_state["language_key"],
            )
            switch_language(client, target_key)
            return

    # 3. Language-switch command (e.g., "change language" or "switch language to Tamil")
    if contains_command(cleaned, LANGUAGE_PHRASES):
        matched = match_language(cleaned)
        if matched:
            target_key = next(
                (k for k, lang in LANGUAGES.items() if lang == matched),
                st.session_state["language_key"],
            )
            switch_language(client, target_key)
            return

        available = ", ".join(lang.name for lang in LANGUAGES.values())
        st.session_state["awaiting_language_choice"] = True
        append_assistant_message(
            "Sure! Please select a language from the dropdown above, or type/say "
            f"one of the 11 supported languages: {available}.",
            language,
            synthesize=True,
        )
        return

    # 4. Normal Gemini welfare-scheme question
    chat = st.session_state.get("chat")
    if chat is None:
        start_fresh_chat(client, language, add_greeting=False)
        chat = st.session_state.get("chat")
        if chat is None:
            return

    with st.spinner(f"Thinking in {language.name}..."):
        reply, error = ask(chat, cleaned)

    if reply:
        append_assistant_message(reply, language, synthesize=True)
    else:
        append_assistant_message(
            "Sorry, I couldn't get an answer right now. Please try again in a moment.",
            language,
            synthesize=False,
            error=error,
        )


# ---------------------------------------------------------------------------
# UI Rendering
# ---------------------------------------------------------------------------

def render_header(language: Language) -> None:
    search_label = "Search Grounding: ON" if ENABLE_GOOGLE_SEARCH else "Plain Gemini Mode"
    st.markdown(
        f"""
        <div class="kural-hero">
            <div class="kural-title">🪷 {PROJECT_NAME}</div>
            <p class="kural-subtitle">{PROJECT_SUBTITLE}</p>
            <div class="kural-badges">
                <span class="kural-badge">🌐 {language.name}</span>
                <span class="kural-badge">🤖 {MODEL_NAME}</span>
                <span class="kural-badge">🔎 {search_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(language: Language) -> None:
    with st.sidebar:
        st.subheader(f"About {PROJECT_NAME}")
        st.write(
            "Explainable vernacular assistant for Indian Central Government "
            "people welfare and women's empowerment schemes."
        )
        st.markdown("**Official Portal:** [myscheme.gov.in](https://www.myscheme.gov.in)")
        st.divider()
        st.markdown("**Active Settings**")
        st.caption(f"Language: {language.name} (`{language.stt_code}`)")
        st.caption(f"Model: `{MODEL_NAME}`")
        st.caption(f"Google Search Grounding: `{'ON' if ENABLE_GOOGLE_SEARCH else 'OFF'}`")
        st.caption(
            f"Voice Input (STT): `{'Ready' if is_stt_available() else 'Unavailable'}`"
        )
        st.caption(
            f"Voice Output (TTS): `{'Ready' if is_tts_available() else 'Unavailable'}`"
        )
        st.divider()
        st.caption(
            "Note: Verify final scheme eligibility and submit applications only on "
            "official government portals such as myscheme.gov.in."
        )


def render_top_controls(client: Any | None) -> None:
    keys = list(LANGUAGES.keys())
    current_key = st.session_state["language_key"]
    current_index = keys.index(current_key) if current_key in keys else 10

    selected_key = st.selectbox(
        "🌐 Choose Your Language (11 Indian Languages)",
        options=keys,
        index=current_index,
        format_func=lambda k: f"{k}. {LANGUAGES[k].name}",
        key=f"lang_sel_{st.session_state['lang_widget_version']}",
    )

    if selected_key != current_key and client is not None:
        switch_language(client, selected_key)
        st.rerun()

    col1, col2, col3 = st.columns([1.4, 1, 1])

    with col1:
        tts_ready = is_tts_available()
        st.session_state["voice_enabled"] = st.toggle(
            "🔊 Voice Output",
            value=st.session_state["voice_enabled"] if tts_ready else False,
            disabled=not tts_ready,
            help="Read replies aloud using Edge TTS (or gTTS for Punjabi / fallback).",
        )

    with col2:
        if st.button(
            "🆕 New Chat",
            use_container_width=True,
            disabled=client is None,
            help="Start a fresh conversation in the selected language.",
        ):
            if client is not None:
                start_fresh_chat(client, get_current_language(), add_greeting=True)
                st.rerun()

    with col3:
        if st.button(
            "🗑️ Clear",
            use_container_width=True,
            disabled=len(st.session_state["messages"]) == 0,
            help="Clear the current chat messages (asks for confirmation).",
        ):
            st.session_state["confirm_clear"] = True

    if st.session_state.get("confirm_clear"):
        st.warning("Clear the current conversation and start fresh?")
        yes_col, no_col = st.columns(2)
        with yes_col:
            if st.button("Yes, clear conversation", type="primary", use_container_width=True):
                if client is not None:
                    start_fresh_chat(client, get_current_language(), add_greeting=True)
                else:
                    st.session_state["messages"] = []
                    st.session_state["confirm_clear"] = False
                st.rerun()
        with no_col:
            if st.button("Cancel", use_container_width=True):
                st.session_state["confirm_clear"] = False
                st.rerun()


def render_example_shortcuts(disabled: bool) -> None:
    prompt_map = dict(EXAMPLE_PROMPTS)
    with st.expander(
        "💡 Quick Scheme Examples (Tap to ask)",
        expanded=len(st.session_state["messages"]) <= 1,
    ):
        selected_label = st.pills(
            "Popular schemes",
            options=list(prompt_map.keys()),
            selection_mode="single",
            disabled=disabled,
            label_visibility="collapsed",
            key=f"example_pills_{st.session_state['pills_widget_version']}",
        )
        if selected_label is not None:
            st.session_state["pills_widget_version"] += 1
            st.session_state["pending_prompt"] = prompt_map[selected_label]
            st.rerun()


def render_chat_history() -> None:
    for idx, msg in enumerate(st.session_state["messages"]):
        avatar = "👤" if msg["role"] == "user" else "🪷"
        with st.chat_message(msg["role"], avatar=avatar):
            st.write(msg["content"])
            if msg.get("error"):
                st.error(msg["error"])
            if msg.get("audio"):
                is_latest = idx == len(st.session_state["messages"]) - 1 and msg.get("is_new", False)
                st.audio(msg["audio"], format="audio/mp3", autoplay=is_latest)
                msg["is_new"] = False


def render_voice_input(client: Any, language: Language) -> None:
    if not is_stt_available():
        st.caption("ℹ️ Voice input is unavailable (SpeechRecognition not installed). Use text input below.")
        return

    with st.expander("🎙️ Speak Your Question (Browser Microphone)", expanded=True):
        st.caption(
            f"Tap the microphone, speak in **{language.name}**, then stop recording. "
            "Browser mic works on `localhost` or `HTTPS`; text input below is always available."
        )
        audio_file = st.audio_input(
            "Record voice question",
            sample_rate=None,
            key=f"voice_recorder_{st.session_state['audio_widget_key']}",
            label_visibility="collapsed",
        )

        if audio_file is not None:
            audio_bytes = audio_file.getvalue()
            digest = hashlib.sha256(audio_bytes).hexdigest()

            if digest != st.session_state.get("last_audio_digest"):
                st.session_state["last_audio_digest"] = digest
                with st.spinner(f"Transcribing speech ({language.stt_code})..."):
                    transcript, stt_error = transcribe_wav_bytes(
                        audio_bytes, language.stt_code
                    )

                if transcript:
                    st.session_state["audio_widget_key"] += 1
                    handle_user_message(client, transcript)
                    st.rerun()
                elif stt_error:
                    st.warning(stt_error)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    inject_custom_css()
    client, key_error = init_client()
    init_session_state(client)

    language = get_current_language()
    render_header(language)
    render_sidebar(language)

    if key_error:
        st.error(key_error)
        st.info(
            "Tip: Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` "
            "and place your Gemini API key there locally (never commit `secrets.toml`)."
        )
        return

    if st.session_state.get("startup_error"):
        st.error(st.session_state["startup_error"])
        if st.button("Retry Connection"):
            st.session_state["startup_error"] = None
            start_fresh_chat(client, language, add_greeting=True)
            st.rerun()
        return

    render_top_controls(client)
    render_example_shortcuts(disabled=st.session_state.get("ended", False))
    render_chat_history()

    if st.session_state.get("ended"):
        st.info("Session ended. Tap below to begin a new conversation.")
        if st.button("🔄 Start New Chat", type="primary", use_container_width=True):
            start_fresh_chat(client, language, add_greeting=True)
            st.rerun()
        return

    # Process any queued example button click
    if st.session_state.get("pending_prompt"):
        prompt_to_send = st.session_state["pending_prompt"]
        st.session_state["pending_prompt"] = None
        handle_user_message(client, prompt_to_send)
        st.rerun()

    render_voice_input(client, language)

    st.markdown(
        '<div class="kural-footer">'
        'Official Government Schemes Portal: '
        '<a href="https://www.myscheme.gov.in" target="_blank" rel="noopener noreferrer">'
        'myscheme.gov.in</a> · Verify final eligibility before applying.'
        "</div>",
        unsafe_allow_html=True,
    )

    typed_input = st.chat_input(
        f"Ask about a scheme in {language.name} (or type 'change language')..."
    )
    if typed_input:
        handle_user_message(client, typed_input)
        st.rerun()


if __name__ == "__main__":
    main()

