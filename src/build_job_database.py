"""Build a FAISS vector index over a sample of job postings.

Reads job postings from a CSV, keeps only a handful of relevant titles
(capped at 25 rows each to keep the index small/fast), embeds each job
description, and writes the resulting FAISS index to disk so that
evaluate_resume.py can later run similarity search against it.

Run this once (or whenever the source CSV / TITLES filter changes) before
running evaluate_resume.py — it depends on the index this script produces.

Input:  ../data/job_title_des.csv  (expects "Job Title" and "Job Description" columns)
Output: data/job_index_100/        (FAISS index directory)
"""

from langchain_community.vectorstores import FAISS  # vector similarity index (build/save/load)
from langchain_community.embeddings import FastEmbedEmbeddings  # text -> embedding vector model (ONNX runtime, no torch)
from langchain_core.documents import Document  # LangChain's (text, metadata) container
import pandas as pd  # CSV loading into a DataFrame


# Load the full job postings dataset.
data = pd.read_csv("../data/job_title_des.csv")

# Restrict to a fixed set of job titles relevant to the candidate, and cap
# each title at 25 postings so the index stays small and fast to build/query.
# (100 total postings = 4 titles x 25, hence the "job_index_100" output name.)
TITLES = ["Software Engineer", "Machine Learning", "Backend Developer", "Full Stack Developer"]
data = (
    data[data["Job Title"].isin(TITLES)]
    .groupby("Job Title", group_keys=False)
    .head(25)
)

# Convert each surviving row into a LangChain Document: the job description
# becomes the embeddable text, and the job title is kept as metadata so it
# can be displayed/filtered on later without re-embedding.
docs = [
    Document(page_content=row["Job Description"], metadata={"job_title": row["Job Title"]})  # text + attached metadata
    for _, row in data.iterrows()  # iterate DataFrame rows as (index, Series) pairs; index unused (_)
]

# Embedding model that turns each job description into a vector. Must match
# the embedding model used later in evaluate_resume.py — mixing embedding
# models would put resume and job vectors in different, incomparable spaces.
embeddings = FastEmbedEmbeddings()  # small, fast ONNX embedding model (BAAI/bge-small-en-v1.5 by default)

# Embed all documents and build an in-memory FAISS index for nearest-neighbor
# similarity search over them.
db = FAISS.from_documents(docs, embeddings)  # embeds all docs and builds the searchable index

# Persist the index to disk (as a folder containing the FAISS index file and
# the associated docstore) so it can be reloaded without re-embedding.
db.save_local("data/job_index_100")

print("RAG Job index built and saved")
