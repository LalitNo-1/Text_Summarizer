# TextSummarizer (Flask + Hugging Face Inference API)

Professional, API-first text summarization web app. Backend: Flask exposes `/api/summarize` and calls the Hugging Face Inference API. Frontend: clean HTML/CSS with a simple JS fetch.

## Prerequisites
- Python 3.10+
- A Hugging Face access token with Inference API access

## Setup
```bash
cd /Users/aayushsharda/Documents/TextSummarizer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set environment variables:
```bash
export HF_API_TOKEN=hf_XXXXXXXXXXXXXXXXXXXXXXXXXXXX   # your token
# Optional: change model endpoint
export HF_API_URL="https://api-inference.huggingface.co/models/facebook/bart-large-cnn"
```

## Run (Flask)
```bash
export FLASK_APP=flask_app.py
flask run --host 0.0.0.0 --port 7860
```
Open `http://localhost:7860` in your browser.

## Endpoints
- `POST /api/summarize`: `{ "text": "..." }` → `{ "summary": "..." }`

## Notes
- This project uses APIs only (no local model weights loaded).
- Errors from the Inference API are surfaced with HTTP 4xx/5xx and a JSON `error` message.
- The UI is intentionally minimal, accessible, and mobile-friendly.
