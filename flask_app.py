import os
import textwrap
from typing import Dict, Any, List, Tuple
import re
from collections import Counter
import math
import numpy as np

from flask import Flask, jsonify, request, render_template
import requests
from dotenv import load_dotenv

# Always load variables from .env if present (override OS env when file changes)
load_dotenv(override=True)

DEFAULT_MODEL_URL = "https://api-inference.huggingface.co/models/facebook/bart-large-cnn"

app = Flask(__name__, template_folder="templates", static_folder="static")


def extractive_summarizer(text: str, num_sentences: int = 3) -> str:
    """
    Simple extractive summarizer that selects the most important sentences
    based on word frequency and sentence position.
    """
    # Clean and split text into sentences
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if len(sentences) <= num_sentences:
        return text
    
    # Calculate word frequencies
    words = re.findall(r'\b\w+\b', text.lower())
    word_freq = Counter(words)
    
    # Remove common stop words
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'}
    word_freq = {word: freq for word, freq in word_freq.items() if word not in stop_words}
    
    # Calculate sentence scores
    sentence_scores = []
    for i, sentence in enumerate(sentences):
        words_in_sentence = re.findall(r'\b\w+\b', sentence.lower())
        score = sum(word_freq.get(word, 0) for word in words_in_sentence)
        
        # Boost score for sentences at the beginning and end
        if i < len(sentences) * 0.1:  # First 10% of sentences
            score *= 1.2
        elif i > len(sentences) * 0.9:  # Last 10% of sentences
            score *= 1.1
            
        sentence_scores.append((score, i, sentence))
    
    # Sort by score and select top sentences
    sentence_scores.sort(key=lambda x: x[0], reverse=True)
    selected_sentences = sentence_scores[:num_sentences]
    
    # Sort selected sentences by original order
    selected_sentences.sort(key=lambda x: x[1])
    
    return '. '.join([s[2] for s in selected_sentences]) + '.'


def linguistic_summarizer(text: str, num_sentences: int = 3) -> str:
    """
    Advanced linguistic summarizer using TF-IDF, sentence position, 
    keyword density, and linguistic features.
    """
    # Clean and split text into sentences
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if len(sentences) <= num_sentences:
        return text
    
    # Tokenize and clean words
    def tokenize(text):
        words = re.findall(r'\b\w+\b', text.lower())
        return [word for word in words if len(word) > 2]
    
    # Calculate TF-IDF scores
    all_words = tokenize(text)
    word_freq = Counter(all_words)
    total_words = len(all_words)
    
    # Remove stop words
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
        'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did',
        'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'this', 'that',
        'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her',
        'us', 'them', 'from', 'into', 'during', 'including', 'until', 'against', 'among',
        'throughout', 'despite', 'towards', 'upon', 'concerning', 'to', 'of', 'in', 'for',
        'on', 'with', 'at', 'by', 'from', 'up', 'about', 'into', 'through', 'during',
        'before', 'after', 'above', 'below', 'up', 'down', 'out', 'off', 'over', 'under',
        'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how',
        'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no',
        'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can',
        'will', 'just', 'don', 'should', 'now'
    }
    
    # Calculate TF-IDF scores
    tf_scores = {}
    for word, freq in word_freq.items():
        if word not in stop_words and len(word) > 2:
            tf_scores[word] = freq / total_words
    
    # Calculate sentence scores using multiple linguistic features
    sentence_scores = []
    for i, sentence in enumerate(sentences):
        words_in_sentence = tokenize(sentence)
        if not words_in_sentence:
            continue
            
        # Feature 1: TF-IDF score
        tfidf_score = sum(tf_scores.get(word, 0) for word in words_in_sentence)
        
        # Feature 2: Position score (sentences at beginning and end are more important)
        position_score = 1.0
        if i < len(sentences) * 0.1:  # First 10%
            position_score = 1.5
        elif i > len(sentences) * 0.9:  # Last 10%
            position_score = 1.3
        elif i < len(sentences) * 0.2:  # First 20%
            position_score = 1.2
        elif i > len(sentences) * 0.8:  # Last 20%
            position_score = 1.1
        
        # Feature 3: Sentence length (optimal length around 15-25 words)
        word_count = len(words_in_sentence)
        length_score = 1.0
        if 15 <= word_count <= 25:
            length_score = 1.2
        elif word_count < 10 or word_count > 40:
            length_score = 0.8
        
        # Feature 4: Keyword density (sentences with more unique important words)
        unique_important_words = set(word for word in words_in_sentence if tf_scores.get(word, 0) > 0.01)
        keyword_density = len(unique_important_words) / len(words_in_sentence) if words_in_sentence else 0
        keyword_score = 1.0 + (keyword_density * 0.5)
        
        # Feature 5: Cue phrases (sentences with important linguistic cues)
        cue_phrases = [
            'important', 'significant', 'key', 'main', 'primary', 'essential', 'crucial',
            'conclusion', 'summary', 'overall', 'therefore', 'however', 'moreover',
            'furthermore', 'additionally', 'specifically', 'particularly', 'especially',
            'notably', 'interestingly', 'surprisingly', 'importantly'
        ]
        cue_score = 1.0
        for phrase in cue_phrases:
            if phrase in sentence.lower():
                cue_score += 0.3
                break
        
        # Feature 6: Numerical data (sentences with numbers are often important)
        has_numbers = bool(re.search(r'\d+', sentence))
        number_score = 1.1 if has_numbers else 1.0
        
        # Combine all features
        total_score = (tfidf_score * position_score * length_score * 
                      keyword_score * cue_score * number_score)
        
        sentence_scores.append((total_score, i, sentence))
    
    # Sort by score and select top sentences
    sentence_scores.sort(key=lambda x: x[0], reverse=True)
    selected_sentences = sentence_scores[:num_sentences]
    
    # Sort selected sentences by original order
    selected_sentences.sort(key=lambda x: x[1])
    
    return '. '.join([s[2] for s in selected_sentences]) + '.'


def call_hf_summarization(text: str) -> str:
    # Re-read env each call to avoid stale values
    load_dotenv(override=True)
    api_url = os.getenv("HF_API_URL", DEFAULT_MODEL_URL).strip() or DEFAULT_MODEL_URL
    api_token = os.getenv("HF_API_TOKEN", "").strip()

    if not api_token:
        raise RuntimeError("Missing HF_API_TOKEN environment variable")

    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "inputs": text,
        "parameters": {
            "max_length": 220,
            "min_length": 60,
            "do_sample": False,
        },
        "options": {"wait_for_model": True},
    }
    resp = requests.post(api_url, headers=headers, json=payload, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"HF API error {resp.status_code}: {resp.text}")

    data = resp.json()
    # API may return list of dicts or error dict
    if isinstance(data, list) and data and "summary_text" in data[0]:
        return data[0]["summary_text"]
    if isinstance(data, dict) and "error" in data:
        raise RuntimeError(f"HF API error: {data['error']}")
    raise RuntimeError("Unexpected HF API response format")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    # Quick check to confirm token presence
    load_dotenv(override=True)
    ok = bool(os.getenv("HF_API_TOKEN", "").strip())
    return jsonify({"ok": ok}), (200 if ok else 500)


@app.route("/api/summarize", methods=["POST"]) 
def summarize_api():
    try:
        data = request.get_json(force=True)
        text = (data.get("text") or "").strip()
        if not text or len(text) < 20:
            return jsonify({"error": "Provide at least 20 characters of text"}), 400
        summary = call_hf_summarization(text)
        return jsonify({"summary": summary})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/summarize/extractive", methods=["POST"])
def extractive_summarize_api():
    try:
        data = request.get_json(force=True)
        text = (data.get("text") or "").strip()
        num_sentences = int(data.get("num_sentences", 3))
        
        if not text or len(text) < 20:
            return jsonify({"error": "Provide at least 20 characters of text"}), 400
        
        if num_sentences < 1 or num_sentences > 10:
            return jsonify({"error": "Number of sentences must be between 1 and 10"}), 400
            
        summary = extractive_summarizer(text, num_sentences)
        return jsonify({"summary": summary})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/summarize/linguistic", methods=["POST"])
def linguistic_summarize_api():
    try:
        data = request.get_json(force=True)
        text = (data.get("text") or "").strip()
        num_sentences = int(data.get("num_sentences", 3))
        
        if not text or len(text) < 20:
            return jsonify({"error": "Provide at least 20 characters of text"}), 400
        
        if num_sentences < 1 or num_sentences > 10:
            return jsonify({"error": "Number of sentences must be between 1 and 10"}), 400
            
        summary = linguistic_summarizer(text, num_sentences)
        return jsonify({"summary": summary})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 7860)), debug=True)
#source venv/bin/activate
#python flask_app.py