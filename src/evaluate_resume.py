"""Evaluate a candidate's resume against the most relevant job postings.

Pipeline:
1. Load the FAISS vector index that ``build_job_database.py`` previously built
   from a CSV of job postings (see data/job_index_100).
2. Embed the resume text and run a similarity search against that index to
   retrieve the top-k job postings whose descriptions are closest to the
   resume (RAG-style retrieval — no fine-tuning, just nearest-neighbor lookup
   over embeddings).
3. Feed the resume plus the retrieved job postings to a local LLM (via
   Ollama) and ask it to produce a structured fit assessment for each job:
   matching skills, gaps, and an overall verdict.

Prerequisites:
- The FAISS index at data/job_index_100 must already exist (run
  build_job_database.py first).
- Ollama must be running locally with the "llama3.1:8b" model pulled
  (`ollama pull llama3.1:8b`).
- ../data/usharifresume.txt must contain the plain-text resume to evaluate.
"""

from langchain_community.vectorstores import FAISS  # vector similarity index (build/save/load)
from langchain_community.embeddings import FastEmbedEmbeddings  # text -> embedding vector model (ONNX runtime, no torch)
from langchain_core.documents import Document  # LangChain's (text, metadata) container
import pandas as pd  # CSV loading into a DataFrame
from langchain_ollama import OllamaLLM  # local LLM via Ollama (no torch/transformers needed)

# Embedding model used both to build the index (see build_job_database.py) and
# to embed the resume below. Must match the model used at index-build time,
# otherwise similarity scores are meaningless (different vector spaces).
embeddings = FastEmbedEmbeddings()

# Load the prebuilt FAISS index of job postings from disk.
# allow_dangerous_deserialization=True is required because FAISS indexes are
# unpickled from disk; only set this to True for files you trust (e.g. ones
# your own build_job_database.py wrote), never for index files from an
# untrusted source.
db = FAISS.load_local("data/job_index_100", embeddings, allow_dangerous_deserialization=True)

# Load the plain-text resume that will be matched against job postings.
with open("../data/usharifresume.txt") as f:
    resume = f.read()

# Local LLM used for the final qualitative evaluation. temperature=0 makes
# output deterministic/repeatable; num_ctx=8192 sets the context window large
# enough to hold the resume plus several full job descriptions.
llm = OllamaLLM(model="llama3.1:8b", temperature=0, num_ctx=8192)

# Retrieve the k job postings whose embeddings are nearest to the resume's
# embedding. Returns a list of (Document, score) tuples; for FAISS's default
# L2 distance, lower score = more similar.
results = db.similarity_search_with_score(f"candidate resume: {resume}", k=3)

# Quick sanity check in the console: show which jobs were retrieved and how
# close each match is before spending time/tokens on the LLM call below.
for doc, score in results:
    print(f"{score:.4f}  {doc.metadata['job_title']}")

# Concatenate the retrieved postings into a single block of context text to
# hand to the LLM alongside the resume.
job_postings = "\n\n".join(
    f"Job Title: {doc.metadata['job_title']}\n{doc.page_content}"
    for doc, score in results
)

# Prompt instructs the LLM to ground its answer strictly in the resume text
# (avoid hallucinating skills) and to produce a consistent, structured
# per-job breakdown: matches, gaps, and an overall fit rating.
prompt = (
    f"Resume:\n{resume}\n\n"
    f"Job postings:\n{job_postings}\n\n"
    "For each job posting above, evaluate the fit against the resume. "
    "Only cite skills or experience that are explicitly present in the resume text — "
    "do not assume or invent qualifications the resume does not state. "
    "For each job, list: (1) specific matching skills quoted or paraphrased directly from the resume, "
    "(2) any gaps where the job requires something the resume does not show, and "
    "(3) an overall fit assessment (strong / moderate / weak)."
)

# Run the evaluation and print the model's structured assessment.
explanation = llm.invoke(prompt)
print(explanation)
