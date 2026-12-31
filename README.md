# Resume vs. Job Description Matcher (FDE1 Take-Home)

Live Demo: https://resume-jd-matcher-bu4nm8pyrk76dvo7pvtriw.streamlit.app/

A zero-API-key **Streamlit** prototype that parses candidate resumes (PDF/TXT or pasted text) against a Job Description (JD), computes an explainable match score, surfaces exact skill gaps with resume evidence, generates 3 targeted screening questions, and exports a recruiter-ready 5-line summary.

## Quick Start
pip install -r requirements.txt
streamlit run app.py

## Problem Breakdown & Architecture
1. Resilient Ingestion: Handles .pdf and .txt uploads plus direct text paste. Gracefully catches 0-byte files, encrypted PDFs, malformed headers, and image-only scanned PDFs with actionable messages instead of tracebacks.
2. Deterministic Skill Normalization + TF-IDF: Normalizes aliases (k8s -> kubernetes, sklearn -> scikit-learn, postgres -> postgresql) against a curated skill taxonomy and blends 70% explicit skill coverage with 30% TF-IDF cosine similarity so scoring is transparent and works offline with zero API keys.
3. Evidence & Delta Solutioning:
   - Displays line-level resume evidence snippets for every matched skill.
   - Includes a Recruiter Live Override selector so recruiters can mark a gap as verified during a call and recalculate the score live.
   - Detects quantified resume claims (%, counts) and generates a targeted verification question alongside gap-based questions.

## Edge Cases Tested
- Empty / 0-byte file upload: Blocked with clear user feedback before scoring.
- Scanned / image-only PDF: Detected when extract_text() returns empty strings across pages; prompts user to paste text or run OCR.
- Encrypted / corrupted PDF: Caught cleanly without crashing the Streamlit session.
- Short / skill-free JD: Falls back gracefully to TF-IDF context similarity with a warning banner.

## What I Would Build Next (v2)
- OCR Fallback: Integrate pytesseract / pdf2image automatically when a scanned PDF is detected.
- Semantic Embeddings + Optional LLM Judge: Add local sentence-transformers (all-MiniLM-L6-v2) or free-tier LLM structured extraction to recognize non-taxonomic domain skills and years-of-experience constraints.
- Batch Ranking Mode: Allow uploading a ZIP of 20+ resumes to rank a candidate pipeline against one JD.
