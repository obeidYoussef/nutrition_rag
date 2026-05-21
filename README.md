> ⚠️ Important Note (Data / GitHub)

> The original textbooks and extracted dataset are not included in the GitHub repository due to copyright restrictions.
> Only the processing pipeline, code, and example structures are provided.

# NutriRAG (Nutrition Textbook RAG Assistant)

NutriRAG is a Streamlit application that answers nutrition questions grounded in excerpts from professional nutrition textbooks.

It uses a **three-agent architecture**:
- **Router**: classifies user messages into `nutrition`, `general`, or `out_of_scope`.
- **General chat agent**: handles greetings and off-topic messages politely (short + redirects to nutrition).
- **RAG supervisor**: retrieves relevant chunks from a local vector database (Chroma) and generates a response using only those retrieved excerpts.

> ⚠️ Medical disclaimer: this project is for informational purposes and does not provide medical advice. Always consult qualified professionals for clinical decisions.

---

## Main purpose

Provide **retrieval-augmented, source-grounded nutrition answers** from textbook content. For questions that reference *the book*, *pages*, *tables/figures*, or nutrition topics, the system routes to the RAG pipeline.

---

## Features

| Feature | Description |
|---|---|
| Grounded RAG answers | Generation is constrained by the prompt to use **only retrieved context**. |
| Structured response format | The generator is instructed to output: **Direct Answer**, **Reasoning Steps**, **Details**, and **Sources** (with a **⚠️ Notes** section). |
| Text + table + vision ingestion | `pdf_extractor.py` extracts text, tables, and image-based visuals and turns them into searchable chunks. |
| Deduplication for visuals | Visual extraction uses perceptual hashing to skip repeated images (e.g., logos/watermarks). |
| Local vector store | Embeddings are stored in a **persistent** local Chroma database (`chroma_db/`). |
| Intent + sources UI | The Streamlit UI can show detected intent and (for nutrition) source pills (page/type/score). |
| Chat persistence (lightweight) | Chat can persist via a JSON file using `CHAT_HISTORY_FILE` (or defaults to `.chat/chat_<run_id>.json`). |
| Follow-up handling (query rewriting) | If the previous assistant turn was nutrition, the system rewrites the latest message into a standalone query for retrieval. |

---

## Technologies / libraries

| Area | Used in this project |
|---|---|
| Frontend | `streamlit` |
| LLMs (generation + routing + rewriting) | `groq` (Groq chat completions; streaming) |
| Tracing | `langsmith` (`@traceable` annotations) |
| Embeddings | `sentence-transformers` (BGE models; used locally) |
| Vector database | `chromadb` (persistent Chroma store) |
| PDF parsing | `pymupdf` (PyMuPDF) and `pdfplumber` |
| Vision / figure understanding during ingestion | `google-genai` (Gemini 2.0 Flash; extracts table/graph/diagram/photo/other descriptions) |
| Images utilities | `pillow`, `imagehash` |
| Configuration | `python-dotenv` |

---

## Project architecture & folder structure

Top-level files:

```
.
├── app.py                # Streamlit UI
├── agents.py             # Three-agent architecture (router, general chat, RAG supervisor)
├── settings.py          # Loads .env + normalizes paths
├── retriever.py         # Chroma + sentence-transformer retrieval
├── generator.py         # Groq generation constrained by retrieved context
├── pdf_extractor.py     # PDF text/table/image extraction + chunking
├── embedder.py          # Embeds JSON chunks and upserts into Chroma
├── chunks_vol1.json     # Example extracted chunks (book volume 1)
├── books/               # Input PDFs
├── chroma_db/           # Persistent Chroma data
├── extracted_assets/   # Output assets from extraction (e.g., images)
└── requirements.txt
```

### Components (how they connect)

1. **Ingestion**
   - `pdf_extractor.py` extracts:
     - Text chunks (chapter/section-aware)
     - Table chunks (converted into markdown tables)
     - Visual chunks (images classified by Gemini, then described precisely)
   - `save_chunks_to_json(...)` persists extraction results.
   - `embedder.py` embeds JSON chunks and upserts them into Chroma.

2. **Runtime (UI)**
   - `app.py` loads/creates a `NutritionAssistant` and renders the chat.
   - On each user message:
     - `NutritionAssistant.chat(...)` rewrites follow-ups (if previous intent was nutrition)
     - Router classifies intent
     - For `nutrition`:
       - Retriever searches Chroma
       - Generator generates a structured, excerpt-grounded response
       - Sources are extracted and displayed

---

## Installation & setup

### 1) Clone & create a Python environment

```bash
python -m venv .venv
.
# Windows:
.venv\Scripts\activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

---

## Environment variables / configuration

The project uses `settings.py`, which loads a local `.env` file from the project root.

### Required environment variables

| Variable | Required for | Notes |
|---|---|---|
| `GROQ_API_KEY` | `agents.py`, `generator.py` | Used for routing, rewriting, and response generation. |
| `GEMINI_API_KEY` | `pdf_extractor.py` | Used for visual understanding (Gemini). |

### Common optional environment variables

| Variable | Used in | Default (if not set) |
|---|---|---|
| `GROQ_MODEL` | `agents.py`, `generator.py` | `llama-3.3-70b-versatile` |
| `CHROMA_DIR` | `retriever.py`, `embedder.py` | `chroma_db` |
| `COLLECTION_NAME` | `retriever.py`, `embedder.py` | `nutrition_rag` |
| `EMBEDDING_MODEL` | `retriever.py`, `embedder.py` | `all-MiniLM-L6-v2` (retriever), `BAAI/bge-m3` (embedder) |
| `RETRIEVAL_TOP_K` | `retriever.py` | `10` |
| `CHUNKS_JSON_FILES` | `embedder.py` | `chunks_vol1.json` |
| `EMBEDDING_BATCH_SIZE` | `embedder.py` | `32` |
| `OUTPUT_DIR` | `pdf_extractor.py` | `extracted_assets` |
| `README_OUTPUT` | `app.py` | `answers.md` |
| `CHAT_HISTORY_FILE` | `app.py` | `chat_history.json` (but runtime default uses `.chat/chat_<run_id>.json`) |

### Example `.env`

```env
GROQ_API_KEY=your_groq_key
GEMINI_API_KEY=your_gemini_key

# Optional tuning
GROQ_MODEL=llama-3.3-70b-versatile
COLLECTION_NAME=nutrition_rag
EMBEDDING_MODEL=BAAI/bge-m3
RETRIEVAL_TOP_K=10

# Ingestion/runtime outputs
OUTPUT_DIR=extracted_assets
README_OUTPUT=answers.md
CHAT_HISTORY_FILE=
```

> Note: `settings.py` also defines path-related variables (`CHROMA_DIR`, `OUTPUT_DIR`, `README_OUTPUT`, `CHAT_HISTORY_FILE`) and normalizes them relative to `PROJECT_ROOT` if they are provided as relative paths.

---

## How to run locally

### 1) Ensure you have ingested + embedded the books

The app expects Chroma to be populated. Run ingestion first (see next section).

### 2) Start the Streamlit app

```bash
streamlit run app.py
```

Then open the URL Streamlit prints in your terminal.

---

## Ingestion: extract → embed → retrieve

### Step A — Extract chunks from PDFs

`pdf_extractor.py` contains the full extraction pipeline.

At the bottom of the file, it calls `extract_all(...)` for **two example books**:
- `books/Nutrition_and_Diagnosis_Related_Care.pdf` → `doc_id="nutrition-vol1"`
- `books/Krause_and_Mahan's_Food_and_the_Nutrition_Care_Process.pdf` → `doc_id="nutrition-vol2"`

It then saves:
- `chunks_vol1.json`
- (and would save vol2 chunks depending on what you run/modify)

Run:

```bash
python pdf_extractor.py
```

Key behaviors (from code):
- Text extraction detects headings by scanning font sizes.
- It skips the first pages using `COVER_PAGE_THRESHOLD` and blank-page heuristics.
- Tables are extracted using `pdfplumber` and converted to markdown.
- Visuals are extracted using PyMuPDF images, classified by Gemini into `table`, `graph`, `diagram`, `photo`, `other`, then described precisely.

### Step B — Embed chunks and upsert into Chroma

`embedder.py` loads JSON chunks and embeds them using sentence-transformers (locally), then upserts into a persistent Chroma collection.

Run:

```bash
python embedder.py
```

The script reads the comma-separated list from `CHUNKS_JSON_FILES`.

---

## Retrieving & answering flow

For a nutrition question, the runtime pipeline is:

1. **Router** (`RouterAgent.classify`)
   - Uses deterministic heuristics in `_should_route_to_rag(message)` to decide whether the question must use RAG.
   - Otherwise calls a Groq classifier prompt and returns exactly one of: `nutrition`, `general`, `out_of_scope`.

2. **Query rewriting** (`QueryRewriter.rewrite`)
   - If the previous assistant intent is `nutrition`, the system rewrites the latest message into a standalone retrieval query using the conversation history.

3. **Retrieve** (`Retriever.search`)
   - Encodes the query using `SentenceTransformer`.
   - Queries a **Chroma persistent** collection with cosine-like configuration (`hnsw:space="cosine"`).
   - Returns chunks containing:
     - chunk `text`
     - chunk `metadata`
     - similarity score stored as `round(1 - distance, 4)`.

4. **Format context** (`Retriever.format_context`)
   - Converts retrieved chunks into a labeled context string:
     - `Source i`
     - `Book`, `Chapter`, `Section`, `Page`, `Type` (when available)

5. **Generate** (`Generator.generate_stream`)
   - Calls Groq with a strict system prompt.
   - The generator is instructed to output structured sections:
     - `Direct Answer`
     - `Reasoning Steps`
     - `Details`
     - `Sources`
     - `Notes`
   - The Streamlit app incrementally streams tokens.

---

## UI behavior (Streamlit)

`app.py` controls:
- Styling
- Sidebar controls:
  - **Sources per query** (`top_k` slider)
  - Show sources, Show intent, Save answers
- Chat rendering:
  - User messages use `msg-user`
  - Nutrition assistant messages use the structured formatting helper `_format_rag_sections(...)` based on emojis

### Output capture

If **Save answers** is enabled and the assistant intent is nutrition, `app.py` appends formatted Q&A to:
- `README_OUTPUT` env var, defaulting to `settings.README_OUTPUT`.

---

## API usage / endpoints

This project does not expose an HTTP API.

It uses external APIs via SDK calls:

### Groq (LLM)
- `agents.py` uses `Groq(...).chat.completions.create(...)` for:
  - routing classification (non-streaming)
  - query rewriting
  - general chat streaming
- `generator.py` uses `Groq(...).chat.completions.create(...)` for:
  - RAG generation (streaming and non-streaming)

### Google Gemini (vision)
- `pdf_extractor.py` initializes a Gemini client once:
  - `_client.models.generate_content(model=GEMINI_MODEL, contents=[prompt, image_part], ...)`
- It retries on rate-limit errors with a wait time.

---

## Database usage & schema explanation (Chroma)

This project uses **Chroma** as a vector database.

### Persistence
- `chromadb.PersistentClient(path=CHROMA_DIR, ...)`
- Stores data in the directory configured by `CHROMA_DIR` (default: `chroma_db`).

### Collection
- `collection_name` (default: `nutrition_rag`)
- Collection metadata includes:
  - `hnsw:space="cosine"`

### Stored fields per vector
Vectors are upserted with:
- `id`: constructed from metadata (doc_id/content_type/page/chunk_index)
- `documents`: the chunk text
- `embeddings`: embedding vector
- `metadatas`: flattened chunk metadata

In code, metadata is flattened to only JSON-compatible types (str/int/float/bool). If metadata values are complex types, they are stringified.

---

## Authentication / authorization

No user authentication is implemented.

Credentials are provided via environment variables:
- `GROQ_API_KEY`
- `GEMINI_API_KEY`

---

## Important implementation details

### 1) RAG grounding is enforced by prompt + routing
- The router deterministically routes “book/page/table” requests to RAG.
- The generator system prompt explicitly instructs the model to use **only retrieved excerpts**.

### 2) Streamlit assistant caching
`app.py` rebuilds the `NutritionAssistant` when core code files change, to avoid stale instances:
- `_rag_code_stamp()` compares mtimes of `agents.py`, `generator.py`, `retriever.py`, `settings.py`, `app.py`.

### 3) Chat persistence
`app.py` stores the conversation in a JSON file path:
- If `CHAT_HISTORY_FILE` is set, it persists across restarts.
- Otherwise it persists only for the current server run under `PROJECT_ROOT/.chat/chat_<run_id>.json`.

### 4) Visual chunk structure
Visual chunks store:
- `content_type`: `visual_<table|graph|diagram|photo|other>`
- `page`, `visual_index`, `visual_type`, `dimensions`, `image_path`

---

## Key files and components

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI, chat state management, streaming display |
| `agents.py` | Three-agent system: router, general chat, RAG supervisor, orchestration |
| `settings.py` | Load `.env`, compute absolute/normalized paths |
| `retriever.py` | Chroma retrieval + context formatting |
| `generator.py` | Groq calls + structured, excerpt-only prompt |
| `pdf_extractor.py` | Full PDF extraction for text/tables/visuals + chunk JSON persistence |
| `embedder.py` | Embed extracted chunks and upsert into Chroma |

---

## Challenges solved / technical decisions

- **Deterministic routing**: The router uses heuristics to ensure textbook-specific requests always go to RAG.
- **Query rewriting for follow-ups**: Rewrites user messages when the prior assistant turn was nutrition, enabling context-aware retrieval without breaking excerpt grounding.
- **Vision ingestion with retry logic**: Vision extraction calls Gemini and retries on rate limiting.
- **Deduplication for images**: Uses perceptual hashing to reduce unnecessary Gemini calls.
- **Metadata-first traceability**: Metadata includes doc/book, chapter/section, pages, and chunk indices for source reporting.

---

## Limitations / unclear aspects (from code inspection)

- No explicit “out-of-scope” behavior is implemented in the UI beyond using the general chat agent for both `general` and `out_of_scope`. (The router returns `out_of_scope`, but the chat agent prompt handles non-nutrition topics in a generic way.)
- There is no dedicated `main.py` in the repo snapshot; the ingestion and runtime entrypoints are `pdf_extractor.py`, `embedder.py`, and `app.py`.
- The repo snapshot does not include a committed `.env.example` file; you must create your own `.env`.

---

## Roadmap / future improvements

Based on current code structure, likely next steps:

- Add an explicit `main.py` or CLI entrypoints for:
  - `extract`
  - `embed`
  - `serve`
- Add automated checks to ensure:
  - Chroma contains required `doc_id` collections
  - embedding model config matches retrieval expectations
- Improve source rendering:
  - include chapter/section and content_type details more consistently in UI
- Add evaluation tooling:
  - retrieval quality metrics
  - regression tests on prompt formats
- Add a public dataset ingestion script or documentation for accepted PDF formats.

---

## Contributors

This repository snapshot does not include an AUTHORS file or commit history. Contributors listed here are therefore unknown.

- Author(s): _Not specified in the codebase snapshot._

