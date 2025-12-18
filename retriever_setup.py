import os
from pathlib import Path
from dotenv import load_dotenv
from typing import List
import atexit

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_cohere import CohereEmbeddings
from langchain_qdrant import QdrantVectorStore

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# -------------------------------------------------
# Load environment variables
# -------------------------------------------------
load_dotenv()
assert os.getenv("COHERE_API_KEY"), "COHERE_API_KEY not found in environment"

# -------------------------------------------------
# Configuration
# -------------------------------------------------
MARKDOWN_PATH = Path(
    "/Users/mrbinit/Desktop/agents-as-evaluator/documents/output.md"
)
QDRANT_PATH = "./qdrant_data"
COLLECTION_NAME = "baneshwor_dense"

# -------------------------------------------------
# Initialize Embeddings + Qdrant Client
# -------------------------------------------------
embeddings = CohereEmbeddings(model="embed-english-v3.0")
client = QdrantClient(path=QDRANT_PATH)

# Ensure clean shutdown (removes Python shutdown warning)
atexit.register(lambda: client.close())

# -------------------------------------------------
# Ingestion (RUN ONCE)
# -------------------------------------------------
def ingest():
    markdown_text = MARKDOWN_PATH.read_text(encoding="utf-8").strip()
    assert markdown_text, "Markdown file is empty"

    documents = [
        Document(
            page_content=markdown_text,
            metadata={
                "source": "Baneshwor.pdf",
                "location": "Baneshwor, Kathmandu",
                "doc_type": "place_profile",
            },
        )
    ]

    vector_size = len(embeddings.embed_query("test"))

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    count = client.count(collection_name=COLLECTION_NAME).count
    if count == 0:
        vector_store.add_documents(documents)
        print("✅ Documents embedded and stored")
    else:
        print("ℹ️ Collection already populated — skipping ingestion")

# -------------------------------------------------
# Manual Hybrid Retriever (Stable & Version-Proof)
# -------------------------------------------------
class HybridRetriever:
    def __init__(self, bm25, dense, k: int = 3):
        self.bm25 = bm25
        self.dense = dense
        self.k = k

    def invoke(self, query: str) -> List[Document]:
        sparse_docs = self.bm25.invoke(query)
        dense_docs = self.dense.invoke(query)

        # Merge + deduplicate by content
        seen = set()
        merged = []

        for doc in sparse_docs + dense_docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                merged.append(doc)

        return merged[: self.k]

# -------------------------------------------------
# Build Hybrid Retriever
# -------------------------------------------------
def build_hybrid_retriever():
    markdown_text = MARKDOWN_PATH.read_text(encoding="utf-8").strip()

    documents = [
        Document(
            page_content=markdown_text,
            metadata={
                "source": "Baneshwor.pdf",
                "location": "Baneshwor, Kathmandu",
                "doc_type": "place_profile",
            },
        )
    ]

    # Sparse retriever (BM25)
    bm25 = BM25Retriever.from_documents(documents)
    bm25.k = 3

    # Dense retriever (Qdrant)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )
    dense = vector_store.as_retriever(search_kwargs={"k": 3})

    return HybridRetriever(bm25=bm25, dense=dense, k=3)

# -------------------------------------------------
# Global Retriever (Imported by app / query / judge)
# -------------------------------------------------
hybrid_retriever = build_hybrid_retriever()

# -------------------------------------------------
# Script Entry Point
# -------------------------------------------------
if __name__ == "__main__":
    ingest()
