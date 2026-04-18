# Resume Screening AI

A simple Python + Flask app that ranks resumes automatically against a job description. The app supports PDF and DOCX resume uploads and generates a shortlist of top candidates.

## Features

- Upload one or more resumes as PDF or DOCX
- Paste a job description into the browser UI
- Choose between TF-IDF ranking or semantic BERT-style ranking
- Shows a shortlist of top candidates automatically

## Requirements

- Python 3.11+ recommended
- `en_core_web_sm` spaCy model
- `en_core_web_trf` spaCy transformer model (optional for semantic ranking)

## Setup

1. Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_trf
```

3. Run the app:

```powershell
python app.py
```

4. Open your browser at `http://127.0.0.1:5000`

## Usage

- Paste the job description into the text box.
- Upload one or more resumes.
- The app displays a ranked shortlist of top candidates.
