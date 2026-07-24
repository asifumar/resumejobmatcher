# 🎯 ResumeJobMatcher – AI Resume-to-Job Fit Checker

🚀 **ResumeJobMatcher** is a **local, AI-native pipeline** for figuring out how well a resume actually fits a set of job postings.

Instead of relying on keyword-matching ATS bots, manual line-by-line comparison, or gut-feel guessing, ResumeJobMatcher uses **RAG (Retrieval-Augmented Generation) + LangChain** to semantically retrieve the closest-matching job postings and generate an **explainable, evidence-grounded fit assessment** — entirely on your own machine, no cloud APIs involved.

---

## ✨ Why This Matters

- 🔒 **Fully local & private** – resume and job data never leave your machine; no cloud API calls.
- 🧠 **Semantic, not keyword-based** – finds relevant postings even when the wording doesn't match exactly.
- 💡 **Explainable AI** – every verdict is grounded in specific skills/experience quoted from the resume, not invented.
- ⚡ **Fast to run** – a small local embedding model + FAISS index means similarity search is near-instant.

---

## 🆚 Why This Beats the Alternatives

### ❌ Keyword-matching ATS tools
- Miss relevant matches when phrasing differs ("ML" vs "machine learning").
- No reasoning — just a pass/fail keyword score.

### ❌ Manually reading every job posting
- Doesn't scale past a handful of postings.
- Inconsistent judgment from posting to posting.

### ❌ Generic "paste into ChatGPT" prompting
- No retrieval step — the model only sees what you paste, not a curated candidate set.
- No persisted, reusable index; re-embeds everything from scratch every time.

### ✅ ResumeJobMatcher (RAG + LangChain)
- **Retrieves** the top-k semantically closest job postings via FAISS vector search.
- **Grounds** the LLM's evaluation strictly in resume text — no hallucinated qualifications.
- **Persists** the job index to disk, so retrieval is instant after the first build.
- **Runs fully offline** via Ollama — no API keys, no per-call cost.

---

## 🛠️ Tech Stack

- **LangChain** → RAG orchestration (documents, retrieval, LLM invocation).
- **FAISS** → vector similarity search over job posting embeddings.
- **FastEmbed** (`BAAI/bge-small-en-v1.5`) → local ONNX embedding model, no torch required.
- **Ollama** (`llama3.1:8b`) → local LLM for the final fit explanation.
- **Python, Pandas** → data loading and pipeline glue.

---

## How It Works

1. **`build_job_database.py`** — reads job postings from a CSV, keeps a fixed set of job titles, embeds each job description with a local embedding model, and builds a [FAISS](https://github.com/facebookresearch/faiss) similarity index from the vectors. The index is saved to disk so it only has to be built once.
2. **`evaluate_resume.py`** — loads that FAISS index, embeds the resume text, and retrieves the `k` job postings whose descriptions are the closest semantic match. It then sends the resume plus those postings to a local LLM (via [Ollama](https://ollama.com)) and asks it to evaluate the fit for each job: matching skills, gaps, and an overall rating.

```
job_title_des.csv --embed--> FAISS index (data/job_index_100)
                                    |
resume.txt --embed--> similarity search --> top-k job postings --> LLM --> fit assessment
```

## Prerequisites

- Python 3.9+
- [Ollama](https://ollama.com) installed and running locally, with the model pulled:
  ```bash
  ollama pull llama3.1:8b
  ```

## 🚀 Quick Start

```bash
# 1. Set up the environment
cd src
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Build the FAISS index (only needed once, or after changing the CSV / job titles)
python build_job_database.py

# 3. Retrieve the closest job postings and get an LLM fit assessment
python evaluate_resume.py
```

## Data

Place these files under `data/` (relative to the project root):

- `job_title_des.csv` — job postings dataset with `Job Title` and `Job Description` columns.
- `usharifresume.txt` — plain-text resume to evaluate.

## 🎯 Example Output

```
0.2540  Software Engineer
0.2871  Backend Developer
0.3122  Full Stack Developer

Job Title: Software Engineer
(1) Matching skills: ...quoted directly from the resume...
(2) Gaps: ...requirements the resume doesn't show...
(3) Overall fit: strong
```

`evaluate_resume.py` first prints the top-k matched job titles with their similarity scores (lower = more similar), then prints the LLM's structured evaluation for each one.

## Project structure

```
ResumeJobMatcher/
├── data/
│   ├── job_title_des.csv      # source job postings dataset
│   └── usharifresume.txt      # resume to evaluate
└── src/
    ├── build_job_database.py  # builds and saves the FAISS index
    ├── evaluate_resume.py     # retrieves matches + runs the LLM evaluation
    ├── requirements.txt
    └── data/
        └── job_index_100/     # FAISS index output (index.faiss + index.pkl)
```

## Notes

- The embedding model (`FastEmbedEmbeddings`, `BAAI/bge-small-en-v1.5` by default) must be the same in both scripts — the index and the resume query vector need to live in the same vector space.
- `build_job_database.py` filters to a hardcoded list of `TITLES` and caps each at 25 postings (100 total) to keep the index small for local experimentation; adjust as needed for a larger dataset.
- The FAISS index used (`IndexFlatL2`) does exact brute-force search, not approximate nearest-neighbor — fine at this scale (~100 vectors), but would need a different index type (e.g. IVF/HNSW) to stay fast at much larger scale.
