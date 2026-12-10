"""
KuralNiti configuration and language definitions.

Extracted from kuralniti_backup.py.py with all original values preserved.
Compatible with Python 3.11.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field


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

SPEECH_RATE = "-5%"
MAX_TRANSIENT_RETRIES = 2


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


# ---------------------------------------------------------------------------
# Command and language matching helpers
# ---------------------------------------------------------------------------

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

