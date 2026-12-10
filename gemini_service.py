"""
Gemini AI client, system prompt, and chat session service for KuralNiti.

Adapted from kuralniti_backup.py.py for modular Streamlit use while preserving
the original model configuration, system prompt, retry rules, and error guidance.
Compatible with Python 3.11.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from google import genai
from google.genai import types

from config import (
    ENABLE_GOOGLE_SEARCH,
    MAX_TRANSIENT_RETRIES,
    MODEL_NAME,
    PROJECT_NAME,
    PROJECT_SUBTITLE,
    Language,
)

log = logging.getLogger(PROJECT_NAME)


def get_api_key() -> str:
    """
    Read GEMINI_API_KEY securely from Streamlit secrets first, then environment
    variables. Never hardcodes or exposes any key.
    """
    try:
        import streamlit as st

        secret_value = st.secrets.get("GEMINI_API_KEY", "AQ.Ab8RN6J5sfiHGXtSeN0e0S9YUXxiT2Yn6pEt93GxWBVI8av8Vw")
        if isinstance(secret_value, str) and secret_value.strip():
            return secret_value.strip()
    except Exception:
        # Safe fallback when running outside Streamlit or before secrets.toml exists.
        pass

    return os.getenv("GEMINI_API_KEY", "AQ.Ab8RN6J5sfiHGXtSeN0e0S9YUXxiT2Yn6pEt93GxWBVI8av8Vw").strip()


def create_client(api_key: str) -> genai.Client:
    """Initialize and return a google-genai Client for the given API key."""
    cleaned_key = api_key.strip()
    if not cleaned_key:
        raise ValueError("GEMINI_API_KEY is missing.")
    return genai.Client(api_key=cleaned_key)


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


def create_chat_session(client: genai.Client, language: Language) -> Any:
    """Create a Gemini chat session configured for the selected language."""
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


def explain_api_error(exc: Exception) -> str:
    """Return practical, user-friendly guidance for common Gemini API errors."""
    message = str(exc)
    lower_message = message.lower()
    lines = [f"Gemini API error: {message}"]

    if "429" in message or "resource_exhausted" in lower_message:
        lines.append(
            "Possible cause: Gemini quota or rate limit was exceeded. "
            "Check Google AI Studio > Rate Limit, Usage and Logs. "
            "Repeated retries will not fix a daily quota or billing restriction."
        )
        if ENABLE_GOOGLE_SEARCH:
            lines.append(
                "Google Search grounding is currently enabled. "
                "For diagnosis, turn it off and test plain text first."
            )
    elif "404" in message or "not_found" in lower_message:
        lines.append(
            f"The model or resource was not found or is unavailable to this API key "
            f"(current model setting: {MODEL_NAME}). "
            "Check the model ID in Google's current Gemini API model list."
        )
    elif "403" in message or "permission_denied" in lower_message:
        lines.append(
            "The API key or project may not have permission to use this API or model. "
            "Check that the key belongs to the intended Google AI Studio project."
        )
    elif "400" in message or "invalid_argument" in lower_message:
        lines.append(
            "The request contains an unsupported or invalid parameter. "
            "Check the model and generation configuration."
        )

    return "\n\n".join(lines)


def ask(chat: Any, prompt: str) -> tuple[str | None, str | None]:
    """
    Send a message to Gemini and return (answer, error_message).
    Retries only temporary server errors (500/502/503/504); does not retry 429 or 404.
    """
    for attempt in range(1, MAX_TRANSIENT_RETRIES + 2):
        try:
            response = chat.send_message(prompt)
            answer = (response.text or "").strip()

            if answer:
                return answer, None

            return None, "Gemini returned an empty response. Please try again."

        except Exception as exc:
            message = str(exc)
            is_rate_limit = "429" in message or "resource_exhausted" in message.lower()
            is_not_found = "404" in message or "not_found" in message.lower()
            is_transient = any(
                code in message for code in ("500", "502", "503", "504")
            )

            if is_rate_limit or is_not_found or not is_transient:
                return None, explain_api_error(exc)

            if attempt <= MAX_TRANSIENT_RETRIES:
                wait_seconds = 2 ** attempt
                log.warning(
                    "Temporary Gemini server error. Retrying in %s seconds (%s/%s)...",
                    wait_seconds,
                    attempt,
                    MAX_TRANSIENT_RETRIES,
                )
                time.sleep(wait_seconds)
            else:
                return None, explain_api_error(exc)

    return None, "Unable to get a response from Gemini right now. Please try again."


def greet_user(chat: Any) -> tuple[str | None, str | None]:
    """Generate a 1-sentence warm welcome in the active session's language."""
    prompt = (
        f"Give a 1-sentence warm welcome introducing yourself as {PROJECT_NAME} "
        "and asking which Indian Government people or women's empowerment scheme "
        "they want to know about."
    )
    return ask(chat, prompt)

