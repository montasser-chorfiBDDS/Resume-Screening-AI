# Resume Screening AI

AI-powered resume screening tool that parses PDF resumes, extracts candidate profiles using a local LLM (Qwen2-0.5B-Instruct), and scores them against job descriptions — all running locally for free via HuggingFace transformers.

## Pipeline

Each resume goes through:

1. **Parse** PDF into plain text (`pdf_parser.py`)
2. **Extract** structured info — name, skills, past roles, experience (`extractor.py`)
3. **Score** candidate against JD across multiple dimensions (`scorer.py`)
4. **Critique** — optional quality review (`critique.py`)
5. **Bias Audit** — optional fairness check with demographic swaps (`bias_auditor.py`)

Output: ranked `results.json` + human-readable `report.md`.

## Quick Start

```bash
pip install -r requirements.txt
python main.py --jd sample_data/sample_jd.txt --resumes sample_data/resumes/
```

### Streamlit UI

```bash
streamlit run app.py
```

## Model

Default: **Qwen/Qwen2-0.5B-Instruct** — free, runs locally via HuggingFace transformers.

Set via `HUGGINGFACE_MODEL` in `.env` or update `DEFAULT_MODEL` in each module.

## Author

**Montasse Chorfi** — Master Big Data & Data Science
