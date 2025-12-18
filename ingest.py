# ingest.py
from retriever_setup import build_vector_store

build_vector_store()
print("Ingestion complete. Do not run again unless data changes.")
