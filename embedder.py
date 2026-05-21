"""
embedder.py
===========
Embedding pipeline for RAG systems.
Loads chunks from JSON, embeds them using BGE-M3 (locally),
and stores everything in a local Chroma vector database.

Dependencies:
    pip install chromadb sentence-transformers

Usage:
    python embedder.py
"""

import os
import json
import time
from typing import List, Dict
from pathlib import Path

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import settings  # loads .env from project root

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHROMA_DIR        = os.getenv("CHROMA_DIR", settings.CHROMA_DIR)
COLLECTION_NAME   = os.getenv("COLLECTION_NAME", "nutrition_rag")
EMBEDDING_MODEL   = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
BATCH_SIZE        = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
JSON_FILES        = os.getenv("CHUNKS_JSON_FILES", "chunks_vol1.json").split(",")


# ---------------------------------------------------------------------------
# Load BGE-M3 model
# ---------------------------------------------------------------------------

def load_embedding_model() -> SentenceTransformer:
    """
    Load BGE-M3 locally via sentence-transformers.
    First run downloads ~2GB and caches it — subsequent runs are instant.
    """
    print(f"🧠 Loading embedding model: {EMBEDDING_MODEL}")
    print("   (First run downloads ~2GB — this is normal, please wait...)")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print("   ✅ Model loaded")
    return model


# ---------------------------------------------------------------------------
# Load chunks from JSON
# ---------------------------------------------------------------------------

def load_chunks(json_paths: List[str]) -> List[Dict]:
    """Load and combine chunks from one or more JSON files."""
    all_chunks = []
    for path in json_paths:
        path = path.strip()
        if not Path(path).exists():
            print(f"   ⚠️  File not found, skipping: {path}")
            continue
        with open(path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        print(f"   📂 Loaded {len(chunks)} chunks ← {path}")
        all_chunks.extend(chunks)
    print(f"   📦 Total chunks to embed: {len(all_chunks)}")
    return all_chunks


# ---------------------------------------------------------------------------
# Chroma setup
# ---------------------------------------------------------------------------

def get_chroma_collection(chroma_dir: str, collection_name: str) -> chromadb.Collection:
    """
    Create or open a persistent Chroma collection.
    Data is saved to disk at chroma_dir — survives restarts.
    """
    client = chromadb.PersistentClient(
        path=chroma_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},  # cosine similarity for BGE-M3
    )
    print(f"   🗄️  Chroma collection '{collection_name}' ready at '{chroma_dir}'")
    print(f"       Existing vectors: {collection.count()}")
    return collection


# ---------------------------------------------------------------------------
# Embed and store
# ---------------------------------------------------------------------------

def embed_and_store(
    chunks:     List[Dict],
    model:      SentenceTransformer,
    collection: chromadb.Collection,
    batch_size: int = BATCH_SIZE,
) -> None:
    """
    Embed chunks in batches and upsert into Chroma.

    Uses upsert (not add) so re-running the script never creates duplicates.
    Each chunk gets a unique ID built from doc_id + chunk_index so you can
    always trace a result back to its source.
    """
    total   = len(chunks)
    skipped = 0

    print(f"\n🔢 Embedding {total} chunks in batches of {batch_size}...")
    start_time = time.time()

    for batch_start in range(0, total, batch_size):
        batch = chunks[batch_start: batch_start + batch_size]

        # Build unique IDs — used by Chroma to deduplicate on upsert
        ids = []
        for i, c in enumerate(batch):
            m = c["metadata"]
            doc_id    = m.get("doc_id", "unknown")
            chunk_idx = m.get("chunk_index", batch_start + i)
            ct        = m.get("content_type", "chunk")
            page      = m.get("page") or m.get("page_start") or 0
            ids.append(f"{doc_id}__{ct}__p{page}__c{chunk_idx}__i{batch_start + i}")

        texts = [c["text"] for c in batch]

        # BGE-M3 uses specific prompt prefixes — other models don't support this
        is_bge_m3 = "bge-m3" in EMBEDDING_MODEL.lower()

        encode_kwargs = dict(
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        if is_bge_m3:
            encode_kwargs["prompt_name"] = "retrieval.passage"

        embeddings = model.encode(texts, **encode_kwargs).tolist()

        # Flatten metadata — Chroma only accepts str/int/float/bool values
        metadatas = []
        for c in batch:
            flat = {}
            for k, v in c["metadata"].items():
                if isinstance(v, (str, int, float, bool)):
                    flat[k] = v
                else:
                    flat[k] = str(v)  # convert lists/dicts to string
            metadatas.append(flat)

        # Upsert into Chroma
        collection.upsert(
            ids        = ids,
            documents  = texts,
            embeddings = embeddings,
            metadatas  = metadatas,
        )

        progress = min(batch_start + batch_size, total)
        elapsed  = time.time() - start_time
        rate     = progress / elapsed if elapsed > 0 else 0
        eta      = (total - progress) / rate if rate > 0 else 0

        print(f"   [{progress:>4}/{total}] "
              f"⏱ {elapsed:.0f}s elapsed — "
              f"ETA {eta:.0f}s")

    total_time = time.time() - start_time
    print(f"\n   ✅ Done — {total} chunks embedded in {total_time:.1f}s")
    print(f"   🗄️  Total vectors in collection: {collection.count()}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("  Embedding Pipeline")
    print("=" * 60)

    # 1. Load model
    model = load_embedding_model()

    # 2. Load chunks from JSON files
    print(f"\n📂 Loading chunks from: {JSON_FILES}")
    chunks = load_chunks(JSON_FILES)

    if not chunks:
        print("❌ No chunks found. Run pdf_extractor.py first.")
        exit(1)

    # 3. Connect to Chroma
    print(f"\n🗄️  Connecting to Chroma...")
    collection = get_chroma_collection(CHROMA_DIR, COLLECTION_NAME)

    # 4. Embed and store
    embed_and_store(chunks, model, collection, BATCH_SIZE)

    print("\n" + "=" * 60)
    print("  ✅ Embedding complete — ready for retrieval")
    print("=" * 60 + "\n")