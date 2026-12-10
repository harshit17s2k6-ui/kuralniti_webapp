# KuralNiti

**Explainable Vernacular AI Assistant for Indian Government Welfare and Women's Empowerment Schemes**

KuralNiti is a responsive, multilingual Streamlit web application designed for both **Android mobile browsers** and **Windows/PC browsers**. It helps citizens understand Indian Central Government welfare and women's empowerment schemes (such as PM-KISAN, Ayushman Bharat, PM Awas Yojana, Mudra Yojana, Sukanya Samriddhi Yojana, Lakhpati Didi, PM Matru Vandana Yojana, Beti Bachao Beti Padhao, Ujjwala Yojana, and PM Vishwakarma) in simple, everyday language.

---

## Features

- **11 Indian Languages**: Hindi, Tamil, Telugu, Bengali, Marathi, Gujarati, Kannada, Malayalam, Urdu, Punjabi, and English (India)
- **Explainable Guidance**: Summarizes benefits, basic eligibility criteria, and required documents in 3–5 simple sentences, and directs citizens to verify and apply on [myscheme.gov.in](https://www.myscheme.gov.in)
- **Text & Browser Voice Input**: Type questions or record directly from your browser microphone (`SpeechRecognition` on WAV audio — no `PyAudio` required)
- **Spoken AI Responses**: In-memory MP3 playback using Edge TTS (`-5%` speech rate) with automatic gTTS fallback (and direct gTTS support for Punjabi), plus a Voice On/Off toggle
- **Mid-Chat Language Switching**: Switch languages anytime via the dropdown or by typing/saying `"change language"` / `"switch language to Tamil"`
- **Mobile-First Controls**: Quick scheme example buttons, New Chat, two-step Clear confirmation, and independent per-session chat memory

---

## Project Structure

```text
kuralniti_webapp/
├── .streamlit/
│   ├── config.toml              # Streamlit theme and server settings
│   └── secrets.toml.example     # Placeholder template for local secrets
├── .gitignore                   # Protects secrets.toml, .env, and caches
├── app.py                       # Responsive Streamlit UI entry point
├── config.py                    # Constants, model config, and 11 languages
├── gemini_service.py            # google-genai client, system prompt, retries
├── speech_service.py            # Browser WAV STT and in-memory MP3 TTS
├── requirements.txt             # Python 3.11 web dependencies
├── kuralniti_backup.py.py       # Original desktop prototype backup
└── README.md
```

---

## Local Setup (Windows / Python 3.11)

1. **Install dependencies**:
   ```powershell
   py -3.11 -m pip install -r requirements.txt
   ```

2. **Configure your Gemini API key securely** (choose one method; never commit keys to Git):
   - **Option A — Streamlit Secrets (Recommended)**:
     Copy `.streamlit\secrets.toml.example` to `.streamlit\secrets.toml` and replace `YOUR_GEMINI_API_KEY` with your Google AI Studio key:
     ```toml
     GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
     ```
   - **Option B — PowerShell Environment Variable**:
     ```powershell
     $env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
     ```

3. **Run the web app**:
   ```powershell
   py -3.11 -m streamlit run app.py
   ```
   Open `http://localhost:8501` in Chrome or Edge.

---

## Deploying to Streamlit Community Cloud

1. Push this repository to **GitHub** (verify `.streamlit/secrets.toml` is **not** committed — it is ignored by `.gitignore`).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and click **Create app**.
3. Select your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Open **Advanced settings**:
   - Set **Python version** to **3.11**.
   - Under **Secrets**, add:
     ```toml
     GEMINI_API_KEY = "YOUR_ACTUAL_GEMINI_API_KEY"
     ```
5. Click **Deploy**. Streamlit Community Cloud automatically serves the app over **HTTPS**, enabling browser microphone access on Android phones as well as Windows PCs.

---

## Disclaimer

KuralNiti provides AI-assisted informational guidance. Always verify final eligibility criteria, deadlines, and application procedures on the official portal [myscheme.gov.in](https://www.myscheme.gov.in).
