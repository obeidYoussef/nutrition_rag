"""
retriever.py
============
Retrieval pipeline for RAG systems.
Import this module — do not run directly.
Use main.py to ask questions.
"""

import os
from typing import List, Dict, Optional

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import settings  # loads .env from project root

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHROMA_DIR      = os.getenv("CHROMA_DIR", settings.CHROMA_DIR)
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "nutrition_rag")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
TOP_K           = int(os.getenv("RETRIEVAL_TOP_K", "10"))


# ---------------------------------------------------------------------------
# Retriever class
# ---------------------------------------------------------------------------

class Retriever:
    """
    Loads the embedding model and connects to Chroma once.
    Reused across many queries — instantiate once in main.py.
    """

    def __init__(
        self,
        chroma_dir:      str = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
        top_k:           int = TOP_K,
    ):
        self.top_k          = top_k
        self.embedding_model = embedding_model

        print("🔌 Initializing retriever...")

        print(f"   🧠 Loading embedding model: {embedding_model}")
        self.model = SentenceTransformer(embedding_model)
        print("   ✅ Model ready")

        print(f"   🗄️  Connecting to Chroma at '{chroma_dir}'...")
        client = chromadb.PersistentClient(
            path=chroma_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = client.get_collection(name=collection_name)
        print(f"   ✅ Collection '{collection_name}' loaded — {self.collection.count()} vectors")
        print("✅ Retriever ready\n")


    def search(
        self,
        query:        str,
        top_k:        Optional[int] = None,
        doc_id:       Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> List[Dict]:
        """
        Search Chroma for the most relevant chunks to the query.

        Args:
            query:        The user's question.
            top_k:        Number of results (overrides default).
            doc_id:       Filter by book e.g. 'nutrition-vol1'. None = all books.
            content_type: Filter by type e.g. 'text', 'table'. None = all types.

        Returns:
            List of dicts with: text, metadata, score.
        """
        k = top_k or self.top_k

        is_bge_m3 = "bge-m3" in self.embedding_model.lower()
        encode_kwargs = dict(normalize_embeddings=True)
        if is_bge_m3:
            encode_kwargs["prompt_name"] = "retrieval.query"

        query_embedding = self.model.encode(query, **encode_kwargs).tolist()

        where = self._build_filter(doc_id, content_type)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for text, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "text":     text,
                "metadata": metadata,
                "score":    round(1 - distance, 4),
            })

        return chunks


    def format_context(self, results: List[Dict]) -> str:
        """
        Format retrieved chunks into a labeled context string
        ready to be injected into the LLM prompt.
        """
        if not results:
            return "No relevant context found."

        parts = []
        for i, r in enumerate(results, 1):
            m = r["metadata"]

            source_parts = [f"Source {i}"]
            if m.get("doc_id"):      source_parts.append(f"Book: {m['doc_id']}")
            if m.get("chapter"):     source_parts.append(f"Chapter: {m['chapter']}")
            if m.get("section"):     source_parts.append(f"Section: {m['section']}")
            page = m.get("page") or m.get("page_start")
            if page:                 source_parts.append(f"Page: {page}")
            if m.get("content_type"): source_parts.append(f"Type: {m['content_type']}")

            parts.append(f"[{' | '.join(source_parts)}]\n{r['text']}")

        return "\n\n---\n\n".join(parts)


    def _build_filter(
        self,
        doc_id:       Optional[str],
        content_type: Optional[str],
    ) -> Optional[Dict]:
        conditions = []
        if doc_id:        conditions.append({"doc_id":       {"$eq": doc_id}})
        if content_type:  conditions.append({"content_type": {"$eq": content_type}})
        if not conditions: return None
        if len(conditions) == 1: return conditions[0]
        return {"$and": conditions}