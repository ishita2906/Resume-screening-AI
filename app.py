import io
import math
import re
from typing import Dict, List, Optional

import docx
import pdfplumber
import spacy
from flask import Flask, flash, redirect, render_template, request, url_for
from sklearn.feature_extraction.text import TfidfVectorizer

ALLOWED_EXTENSIONS = {"pdf", "docx"}
app = Flask(__name__)
app.secret_key = "resume-screening-secret"

nlp = spacy.load("en_core_web_sm")
nlp_trf: Optional[spacy.language.Language] = None


def get_transformer_nlp() -> spacy.language.Language:
    global nlp_trf
    if nlp_trf is not None:
        return nlp_trf

    try:
        nlp_trf = spacy.load("en_core_web_trf")
    except Exception as exc:
        raise RuntimeError(
            "Transformer model en_core_web_trf is not available. "
            "Install it with: python -m spacy download en_core_web_trf"
        ) from exc
    return nlp_trf


def cosine_similarity(vec_a, vec_b) -> float:
    norm_a = math.sqrt((vec_a * vec_a).sum())
    norm_b = math.sqrt((vec_b * vec_b).sum())
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float((vec_a @ vec_b) / (norm_a * norm_b))


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def clean_text(text: str) -> str:
    text = text.replace("\n", " ").replace("\t", " ")
    text = re.sub(r"[^\w\s.-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_text_from_pdf(file_stream: io.BytesIO) -> str:
    text = []
    with pdfplumber.open(file_stream) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text.append(page_text)
    return clean_text(" \n ".join(text))


def extract_text_from_docx(file_stream: io.BytesIO) -> str:
    document = docx.Document(file_stream)
    paragraphs = [para.text for para in document.paragraphs if para.text.strip()]
    return clean_text(" \n ".join(paragraphs))


def extract_resume_text(file_storage) -> str:
    raw = file_storage.read()
    file_storage.stream.seek(0)
    buffer = io.BytesIO(raw)

    if file_storage.filename.lower().endswith(".pdf"):
        return extract_text_from_pdf(buffer)
    if file_storage.filename.lower().endswith(".docx"):
        return extract_text_from_docx(buffer)
    return ""


def extract_keywords(text: str) -> str:
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if token.is_alpha and not token.is_stop and token.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"}]
    return " ".join(tokens)


def rank_resumes_tfidf(job_description: str, resumes: List[Dict[str, str]]) -> List[Dict[str, str]]:
    corpus = [job_description] + [resume["text"] for resume in resumes]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)

    job_vector = tfidf_matrix[0]
    resume_vectors = tfidf_matrix[1:]
    raw_scores = (resume_vectors * job_vector.T).toarray().flatten().tolist()

    job_kw = set(extract_keywords(job_description).split())
    normalized = []
    for score, resume in zip(raw_scores, resumes):
        resume_kw = set(extract_keywords(resume["text"]).split())
        overlap = len(job_kw & resume_kw) / max(1, len(job_kw))
        combined = 0.7 * score + 0.3 * overlap
        normalized.append({
            "filename": resume["filename"],
            "text": resume["text"],
            "score": combined,
            "match": f"{combined:.3f}",
            "keywords": sorted(job_kw & resume_kw),
        })

    return sorted(normalized, key=lambda item: item["score"], reverse=True)


def rank_resumes_semantic(job_description: str, resumes: List[Dict[str, str]]) -> List[Dict[str, str]]:
    nlp_trf_model = get_transformer_nlp()
    job_vector = nlp_trf_model(job_description).vector

    job_kw = set(extract_keywords(job_description).split())
    normalized = []
    for resume in resumes:
        resume_vector = nlp_trf_model(resume["text"]).vector
        score = cosine_similarity(job_vector, resume_vector)
        resume_kw = set(extract_keywords(resume["text"]).split())
        overlap = len(job_kw & resume_kw) / max(1, len(job_kw))
        combined = 0.8 * score + 0.2 * overlap
        normalized.append({
            "filename": resume["filename"],
            "text": resume["text"],
            "score": combined,
            "match": f"{combined:.3f}",
            "keywords": sorted(job_kw & resume_kw),
        })

    return sorted(normalized, key=lambda item: item["score"], reverse=True)


def rank_resumes(job_description: str, resumes: List[Dict[str, str]], method: str = "semantic") -> List[Dict[str, str]]:
    if method == "semantic":
        return rank_resumes_semantic(job_description, resumes)
    return rank_resumes_tfidf(job_description, resumes)


@app.route("/", methods=["GET", "POST"])
def home():
    results = []
    error = None

    if request.method == "POST":
        job_description = request.form.get("job_description", "").strip()
        files = request.files.getlist("resumes")

        if not job_description:
            error = "Please paste a job description before uploading resumes."
        elif not files:
            error = "Please upload one or more PDF or DOCX resumes to screen."
        else:
            resumes = []
            for file_storage in files:
                if file_storage and allowed_file(file_storage.filename):
                    filename = file_storage.filename
                    try:
                        text = extract_resume_text(file_storage)
                        if text:
                            resumes.append({"filename": filename, "text": text})
                        else:
                            flash(f"Could not read text from {filename}.", "warning")
                    except Exception as exc:
                        flash(f"Failed to parse {filename}: {exc}", "danger")
                else:
                    flash(f"Skipping unsupported file: {file_storage.filename}", "warning")

            model_choice = request.form.get("model", "semantic")
            if resumes:
                try:
                    results = rank_resumes(job_description, resumes, method=model_choice)
                except RuntimeError as exc:
                    error = str(exc)
            else:
                error = "No valid resumes were processed. Please upload PDF or DOCX files."

    return render_template("index.html", results=results, error=error)


if __name__ == "__main__":
    app.run(debug=True)
