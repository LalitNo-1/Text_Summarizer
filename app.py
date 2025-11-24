import os
import io
from typing import List

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import pipeline


# --- Setup ---
load_dotenv()

st.set_page_config(page_title="Text Summarizer", page_icon="📝", layout="wide")

@st.cache_resource(show_spinner=False)
def get_summarizer():
    model_name = os.getenv("SUMMARIZER_MODEL", "facebook/bart-large-cnn")
    device = 0 if os.getenv("USE_GPU", "0") == "1" else -1
    return pipeline("summarization", model=model_name, device=device)


def read_pdf(file_bytes: bytes) -> str:
    buffer = io.BytesIO(file_bytes)
    reader = PdfReader(buffer)
    texts: List[str] = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(texts).strip()


def chunk_text(text: str) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", ". ", ".", "? ", "! ", " "]
    )
    return [c.strip() for c in splitter.split_text(text) if c.strip()]


def summarize_long_text(text: str, summarizer) -> str:
    chunks = chunk_text(text)
    if not chunks:
        return ""

    summaries: List[str] = []
    for c in stqdm(chunks, desc="Summarizing chunks"):
        # BART/T5 style constraints
        result = summarizer(
            c,
            max_length=180,
            min_length=60,
            do_sample=False,
            truncation=True,
        )
        summaries.append(result[0]["summary_text"])  # type: ignore[index]

    joined = "\n".join(summaries)

    # Final pass to compress combined summary
    final = summarizer(
        joined,
        max_length=220,
        min_length=80,
        do_sample=False,
        truncation=True,
    )
    return final[0]["summary_text"]  # type: ignore[index]


# Small progress iterator for Streamlit
class stqdm(list):
    def __init__(self, iterable, desc: str = ""):
        super().__init__(iterable)
        self._progress = st.progress(0, text=desc)
        self._total = len(self)

    def __iter__(self):
        for idx, item in enumerate(list.__iter__(self)):
            if self._total:
                self._progress.progress(min((idx + 1) / self._total, 1.0), text=f"{idx + 1}/{self._total}")
            yield item
        self._progress.empty()


# --- UI ---
st.title("📝 Text Summarizer")
st.caption("Summarize long text or documents using Hugging Face models.")

with st.sidebar:
    st.header("Settings")
    default_model = "facebook/bart-large-cnn"
    model = st.text_input("Model", value=os.getenv("SUMMARIZER_MODEL", default_model), help="e.g., facebook/bart-large-cnn, philschmid/bart-large-cnn-samsum, t5-base")
    use_gpu = st.checkbox("Use GPU (if available)", value=os.getenv("USE_GPU", "0") == "1")
    if st.button("Apply"):
        os.environ["SUMMARIZER_MODEL"] = model
        os.environ["USE_GPU"] = "1" if use_gpu else "0"
        st.cache_resource.clear()
        st.rerun()

mode = st.radio("Input mode", ["Paste Text", "Upload File"], horizontal=True)

input_text = ""
if mode == "Paste Text":
    input_text = st.text_area("Enter or paste text", height=220, placeholder="Paste your article, notes, or transcript here...")
else:
    uploaded = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])  # type: ignore[arg-type]
    if uploaded is not None:
        if uploaded.type == "application/pdf" or uploaded.name.lower().endswith(".pdf"):
            input_text = read_pdf(uploaded.read())
        else:
            input_text = uploaded.read().decode("utf-8", errors="ignore")

col1, col2 = st.columns([2, 1])
with col1:
    summarize_clicked = st.button("Summarize", type="primary", use_container_width=True)
with col2:
    max_len = st.slider("Max length", 60, 300, 180, 10)

if summarize_clicked:
    if not input_text or len(input_text.strip()) < 20:
        st.warning("Please provide sufficient text to summarize.")
    else:
        with st.spinner("Running summarization..."):
            summarizer = get_summarizer()
            # Temporarily override max_length via closure
            def run(text: str):
                return summarizer(text, max_length=max_len, min_length=max(30, max_len // 3), do_sample=False, truncation=True)

            if len(input_text) < 1500:
                result = run(input_text)
                st.subheader("Summary")
                st.write(result[0]["summary_text"])  # type: ignore[index]
            else:
                # Use chunking route but respect UI max_len in final pass
                # Swap in our run for the final pass
                real_summarizer = get_summarizer()
                chunks = chunk_text(input_text)
                partials: List[str] = []
                for c in stqdm(chunks, desc="Summarizing chunks"):
                    out = real_summarizer(c, max_length=180, min_length=60, do_sample=False, truncation=True)
                    partials.append(out[0]["summary_text"])  # type: ignore[index]
                joined = "\n".join(partials)
                final = real_summarizer(joined, max_length=max_len, min_length=max(30, max_len // 3), do_sample=False, truncation=True)
                st.subheader("Summary")
                st.write(final[0]["summary_text"])  # type: ignore[index]

st.divider()
st.caption("Models by Hugging Face Transformers. PDF parsing via pypdf. Text splitting via LangChain.")


'''
cd /Users/aayushsharda/Documents/TextSummarizer
source .venv/bin/activate
export FLASK_APP=flask_app.py
flask run --host 0.0.0.0 --port 7870
'''

#cd /Users/aayushsharda/Documents/TextSummarizer && pkill -f "flask_app.py" || true && pkill -f "flask run" || true && kill -9 $(lsof -ti:7860) 2>/dev/null || true && kill -9 $(lsof -ti:7870) 2>/dev/null || true && echo "Checking ports..." && (lsof -i :7860 || true) | cat && (lsof -i :7870 || true) | cat