# ResumeJobMatcher

A small local RAG (retrieval-augmented generation) pipeline that matches a resume against a set of job postings and asks a local LLM to explain the fit — no cloud APIs, everything runs on-device.

## How it works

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

## Setup

```bash
cd src
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Place these files under `data/` (relative to the project root):

- `job_title_des.csv` — job postings dataset with `Job Title` and `Job Description` columns.
- `usharifresume.txt` — plain-text resume to evaluate.

## Usage

Run both scripts from inside `src/` (paths in the scripts are relative to that directory):

```bash
cd src

# 1. Build the FAISS index (only needed once, or after changing the CSV / job titles)
python build_job_database.py

# 2. Retrieve the closest job postings and get an LLM fit assessment
python evaluate_resume.py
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
