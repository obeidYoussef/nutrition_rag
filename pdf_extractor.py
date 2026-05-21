"""
pdf_extractor.py
================
Full PDF extraction pipeline for RAG systems.
Extracts text (chapter/section-aware), tables, images, and graphs.
Uses Gemini 2.0 Flash (via google-genai) for visual understanding.

Dependencies:
    pip install pymupdf pdfplumber pillow imagehash google-genai python-dotenv

Usage:
    from pdf_extractor import extract_all, save_chunks_to_json

    chunks = extract_all(
        pdf_path="nutrition_book.pdf",
        doc_id="nutrition-vol1",
        metadata={"lang": "en", "book_title": "Nutrition Science Vol.1"}
    )
"""

import os
import io
import re
import json
import time
import logging
import warnings
from pathlib import Path
from typing import List, Dict

import fitz  # PyMuPDF
import pdfplumber
from PIL import Image
import imagehash
from google import genai
from google.genai import types

# Suppress noisy pdfplumber / pdfminer color-space warnings
logging.getLogger("pdfminer").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*color.*")

import settings  # loads .env from project root

# ---------------------------------------------------------------------------
# Configuration — all values come from .env with safe defaults
# ---------------------------------------------------------------------------

GEMINI_API_KEY         = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL           = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
DEFAULT_CHUNK_TOKENS   = int(os.getenv("CHUNK_SIZE", "512"))
DEFAULT_OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP", "80"))
CHARS_PER_TOKEN        = int(os.getenv("CHARS_PER_TOKEN", "4"))
HEADING_SIZE_RATIO     = float(os.getenv("HEADING_SIZE_RATIO", "1.25"))
MIN_IMAGE_PIXELS       = int(os.getenv("MIN_IMAGE_PIXELS", "10000"))
MIN_IMAGE_WIDTH        = int(os.getenv("MIN_IMAGE_WIDTH", "80"))
MIN_IMAGE_HEIGHT       = int(os.getenv("MIN_IMAGE_HEIGHT", "80"))
MIN_TABLE_ROWS         = int(os.getenv("MIN_TABLE_ROWS", "2"))
MIN_TABLE_COLS         = int(os.getenv("MIN_TABLE_COLS", "2"))
OUTPUT_DIR             = os.getenv("OUTPUT_DIR", settings.OUTPUT_DIR)
COVER_PAGE_THRESHOLD   = int(os.getenv("COVER_PAGE_THRESHOLD", "3"))
COVER_TEXT_MIN_CHARS   = int(os.getenv("COVER_TEXT_MIN_CHARS", "100"))
BLANK_MEANINGFUL_CHARS = int(os.getenv("BLANK_MEANINGFUL_CHARS", "20"))

# Configure Gemini client once at import time
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is not set. Add it to your .env file.")

_client = genai.Client(api_key=GEMINI_API_KEY)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _approx_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def _image_hash(pil_img: Image.Image) -> str:
    return str(imagehash.average_hash(pil_img))


def _pil_to_bytes(pil_img: Image.Image) -> bytes:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def _base_metadata(doc_id: str, extra: Dict) -> Dict:
    """Every chunk gets doc_id + whatever extra metadata you pass in."""
    return {"doc_id": doc_id, **extra}


def _table_to_markdown(table: List[List]) -> str:
    """Convert a list-of-lists table into a markdown table string."""
    if not table:
        return ""

    def clean(cell):
        if cell is None:
            return ""
        return str(cell).replace("\n", " ").strip()

    rows      = [[clean(cell) for cell in row] for row in table]
    col_count = max(len(row) for row in rows)
    rows      = [row + [""] * (col_count - len(row)) for row in rows]

    header    = "| " + " | ".join(rows[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body      = "\n".join("| " + " | ".join(row) + " |" for row in rows[1:])

    return "\n".join([header, separator, body])


# ---------------------------------------------------------------------------
# Blank / cover page detection
# ---------------------------------------------------------------------------

def _is_blank_or_cover(page: fitz.Page, page_num: int) -> bool:
    """
    Return True if this page should be skipped entirely.
    Always skips the first COVER_PAGE_THRESHOLD pages unconditionally.
    Also catches: truly blank pages, pages with only headers/footers.
    """
    # Always remove the first N pages (cover, copyright, TOC, preface, etc.)
    if page_num < COVER_PAGE_THRESHOLD:
        return True
    text        = page.get_text("text").strip()
    image_count = len(page.get_images())

    if not text and image_count == 0:
        return True

    if page_num < COVER_PAGE_THRESHOLD and len(text) < COVER_TEXT_MIN_CHARS and image_count <= 1:
        return True

    meaningful = re.sub(r"[\s\d\-|/\\.,]", "", text)
    if len(meaningful) < BLANK_MEANINGFUL_CHARS:
        return True

    return False


# ---------------------------------------------------------------------------
# Heading / structure detection
# ---------------------------------------------------------------------------

def _detect_headings(doc: fitz.Document) -> List[Dict]:
    """
    Scan the full document and return detected headings with page, level, and text.
    Headings are lines whose font size is significantly above the page median.

    Returns list of dicts: {page, text, level (1/2/3), font_size}
    """
    headings = []

    for page_num in range(len(doc)):
        page   = doc[page_num]
        blocks = page.get_text("dict")["blocks"]

        sizes = [
            span["size"]
            for block in blocks if block.get("type") == 0
            for line  in block.get("lines", [])
            for span  in line.get("spans", [])
        ]

        if not sizes:
            continue

        sizes.sort()
        median_size = sizes[len(sizes) // 2]
        threshold   = median_size * HEADING_SIZE_RATIO

        for block in blocks:
            if block.get("type") != 0:
                continue

            for line in block.get("lines", []):
                line_text = ""
                max_size  = 0

                for span in line.get("spans", []):
                    line_text += span["text"]
                    max_size   = max(max_size, span["size"])

                stripped = line_text.strip()

                if not stripped or max_size < threshold or len(stripped) > 120:
                    continue

                if max_size >= median_size * 1.6:
                    level = 1
                elif max_size >= median_size * 1.35:
                    level = 2
                else:
                    level = 3

                headings.append({
                    "page":      page_num,
                    "text":      stripped,
                    "level":     level,
                    "font_size": max_size,
                })

    return headings


# ---------------------------------------------------------------------------
# Text extraction & chunking
# ---------------------------------------------------------------------------

def _split_into_sentences(text: str) -> List[str]:
    """
    Split text at sentence boundaries while avoiding false splits on
    common abbreviations like Fig., Vol., Dr., etc.

    Python's re module requires fixed-width lookbehinds, so we handle
    abbreviations by post-processing: split naively first, then re-join
    any fragment that starts with a lowercase letter or looks like a
    continuation of an abbreviation.
    """
    # Naive split at ". " / "! " / "? " followed by a capital or digit
    raw = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\"\(\[])', text.strip())

    abbrevs = {
        "fig", "no", "vol", "dr", "mr", "mrs", "ms", "prof",
        "sr", "jr", "vs", "etc", "approx", "ref", "al", "e.g",
        "i.e", "cf", "ca", "ed", "eds", "pp", "p",
    }

    merged: List[str] = []
    for fragment in raw:
        if merged:
            # Check if the previous fragment ended with a known abbreviation
            prev_last_word = merged[-1].rstrip().split()[-1].lower().rstrip(".")
            if prev_last_word in abbrevs:
                merged[-1] = merged[-1] + " " + fragment
                continue
        merged.append(fragment)

    return [s.strip() for s in merged if s.strip()]


def _chunk_text_semantically(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
    overlap: int    = DEFAULT_OVERLAP_TOKENS,
) -> List[str]:
    """
    Fill chunks sentence by sentence up to chunk_size tokens,
    then carry the last `overlap` tokens into the next chunk.
    """
    sentences = _split_into_sentences(text)
    chunks    = []

    current_sentences: List[str] = []
    current_tokens = 0

    for sentence in sentences:
        s_tokens = _approx_tokens(sentence)

        if current_tokens + s_tokens > chunk_size and current_sentences:
            chunks.append(" ".join(current_sentences))

            overlap_sents:  List[str] = []
            overlap_tokens = 0
            for s in reversed(current_sentences):
                t = _approx_tokens(s)
                if overlap_tokens + t > overlap:
                    break
                overlap_sents.insert(0, s)
                overlap_tokens += t

            current_sentences = overlap_sents
            current_tokens    = overlap_tokens

        current_sentences.append(sentence)
        current_tokens += s_tokens

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks


def extract_text_chunks(
    pdf_path:   str,
    doc_id:     str,
    metadata:   Dict,
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
    overlap:    int = DEFAULT_OVERLAP_TOKENS,
    max_pages:  int = 0,
) -> List[Dict]:
    """
    Extract text from the PDF and chunk it chapter → section → semantic chunks.

    Every chunk carries:
        doc_id, content_type, chapter, section,
        page_start, page_end, chunk_index, section_chunk_index,
        + whatever you passed in metadata (lang, book_title, etc.)
    """
    doc       = fitz.open(pdf_path)
    headings  = _detect_headings(doc)
    base_meta = _base_metadata(doc_id, metadata)
    chunks    = []

    print(f"\n📖 Extracting text — '{doc_id}' ({len(doc)} pages, {len(headings)} headings detected)")
    if max_pages:
        print(f"   ⚠️  PAGE LIMIT: first {max_pages} pages only")

    page_range = range(min(max_pages, len(doc)) if max_pages else len(doc))

    heading_by_page: Dict[int, List[Dict]] = {}
    for h in headings:
        heading_by_page.setdefault(h["page"], []).append(h)

    sections: List[Dict] = []
    current_chapter = "Introduction"
    current_section = ""
    current_pages:  List = []

    for page_num in page_range:
        page = doc[page_num]

        if _is_blank_or_cover(page, page_num):
            continue

        if page_num in heading_by_page:
            if current_pages:
                sections.append({
                    "chapter": current_chapter,
                    "section": current_section,
                    "pages":   current_pages,
                })
                current_pages = []

            for h in heading_by_page[page_num]:
                if h["level"] == 1:
                    current_chapter = h["text"]
                    current_section = ""
                elif h["level"] == 2:
                    current_section = h["text"]
                else:
                    if not current_section:
                        current_section = h["text"]

        current_pages.append((page_num, page.get_text("text")))

    if current_pages:
        sections.append({
            "chapter": current_chapter,
            "section": current_section,
            "pages":   current_pages,
        })

    global_idx = 0
    for section in sections:
        chapter      = section["chapter"]
        sec_name     = section["section"]
        section_text = "\n".join(text for _, text in section["pages"])
        first_page   = section["pages"][0][0] + 1
        last_page    = section["pages"][-1][0] + 1

        if not section_text.strip():
            continue

        text_chunks = _chunk_text_semantically(section_text, chunk_size, overlap)

        for i, chunk_text in enumerate(text_chunks):
            if not chunk_text.strip():
                continue

            chunks.append({
                "text": chunk_text.strip(),
                "metadata": {
                    **base_meta,
                    "content_type":        "text",
                    "chapter":             chapter,
                    "section":             sec_name,
                    "page_start":          first_page,
                    "page_end":            last_page,
                    "chunk_index":         global_idx,
                    "section_chunk_index": i,
                },
            })
            global_idx += 1

    print(f"   ✅ {len(chunks)} text chunks created")
    doc.close()
    return chunks


# ---------------------------------------------------------------------------
# Table extraction
# ---------------------------------------------------------------------------

def extract_table_chunks(
    pdf_path:  str,
    doc_id:    str,
    metadata:  Dict,
    max_pages: int = 0,
) -> List[Dict]:
    """
    Extract tables using pdfplumber and convert each to a markdown string.

    Every chunk carries:
        doc_id, content_type='table', page, table_index, rows, cols,
        + your metadata.
    """
    base_meta = _base_metadata(doc_id, metadata)
    chunks    = []

    print(f"\n📊 Extracting tables — '{doc_id}'")

    with pdfplumber.open(pdf_path) as pdf:
        pages = pdf.pages[:max_pages] if max_pages else pdf.pages
        for page_num, page in enumerate(pages):
            tables = page.extract_tables()
            if not tables:
                continue

            for table_idx, table in enumerate(tables):
                if not table:
                    continue

                table = [
                    row for row in table
                    if any(cell and str(cell).strip() for cell in row)
                ]

                if len(table) < MIN_TABLE_ROWS:
                    continue

                max_cols = max(len(row) for row in table)
                if max_cols < MIN_TABLE_COLS:
                    continue

                markdown = _table_to_markdown(table)
                if not markdown.strip():
                    continue

                searchable_text = (
                    f"TABLE — Source: {doc_id}, Page {page_num + 1}\n\n"
                    f"{markdown}"
                )

                chunks.append({
                    "text": searchable_text,
                    "metadata": {
                        **base_meta,
                        "content_type": "table",
                        "page":         page_num + 1,
                        "table_index":  table_idx,
                        "rows":         len(table),
                        "cols":         max_cols,
                    },
                })

    print(f"   ✅ {len(chunks)} table chunks extracted")
    return chunks


# ---------------------------------------------------------------------------
# Gemini 2.0 Flash vision helpers  (google-genai new SDK)
# ---------------------------------------------------------------------------

def _vision_describe(pil_img: Image.Image, prompt: str) -> str:
    """
    Send an image + prompt to Gemini 2.0 Flash using the new google-genai SDK.
    Automatically retries on 429 rate-limit errors using the wait time
    suggested by the API in the retryDelay field.
    Max 5 retries before giving up and raising the error.
    """
    image_part = types.Part.from_bytes(
        data=_pil_to_bytes(pil_img),
        mime_type="image/png",
    )

    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = _client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[prompt, image_part],
                config=types.GenerateContentConfig(temperature=0),
            )
            return response.text.strip()

        except Exception as e:
            error_str = str(e)

            # Only retry on rate limit (429) errors
            if "429" not in error_str and "RESOURCE_EXHAUSTED" not in error_str:
                raise

            if attempt == max_retries - 1:
                raise

            # Extract retryDelay from error message if present, else use backoff
            wait = 60  # default fallback
            import re as _re
            match = _re.search(r"retryDelay.*?(\d+)s", error_str)
            if match:
                wait = int(match.group(1)) + 2  # add 2s buffer
            else:
                wait = min(60 * (attempt + 1), 300)  # exponential cap at 5 min

            print(f"      ⏳ Rate limited — waiting {wait}s (attempt {attempt + 1}/{max_retries})...")
            time.sleep(wait)


def _classify_visual(pil_img: Image.Image) -> str:
    """
    Ask Gemini to classify the visual into exactly one category.
    Returns: 'table' | 'graph' | 'diagram' | 'photo' | 'other'
    """
    prompt = (
        "Look at this image and reply with exactly ONE word from this list: "
        "table, graph, diagram, photo, other.\n"
        "table   → rows and columns of data.\n"
        "graph   → any chart: bar, line, pie, scatter, histogram...\n"
        "diagram → flowchart, anatomy, cycle, process illustration.\n"
        "photo   → a real photograph of food, person, or place.\n"
        "other   → anything else.\n"
        "Reply with that one word only. No punctuation, no explanation."
    )
    result = _vision_describe(pil_img, prompt).lower().strip()
    for label in ("table", "graph", "diagram", "photo", "other"):
        if label in result:
            return label
    return "other"


def _describe_table_image(pil_img: Image.Image) -> str:
    return _vision_describe(pil_img, (
        "This is a table from a nutrition science book. "
        "Extract ALL data precisely: every row label, column header, numerical value, and unit. "
        "Format your answer as a markdown table. "
        "If there are footnotes or special symbols, explain them below the table."
    ))


def _describe_graph(pil_img: Image.Image) -> str:
    return _vision_describe(pil_img, (
        "This is a chart or graph from a nutrition science book. Answer these points:\n"
        "1. Chart type (bar, line, pie, scatter, etc.)\n"
        "2. Title and what it measures\n"
        "3. Axis labels and units\n"
        "4. Key data points, values, and visible trends\n"
        "5. Main conclusion a reader should take from this chart\n"
        "Be precise with all numbers that are visible."
    ))


def _describe_diagram(pil_img: Image.Image) -> str:
    return _vision_describe(pil_img, (
        "This is a diagram or illustration from a nutrition science book. Answer these points:\n"
        "1. What does it show? (anatomy, metabolic cycle, process flow, etc.)\n"
        "2. List every labeled component or step\n"
        "3. Describe any arrows or sequence directions\n"
        "4. What is the main concept being illustrated?"
    ))


def _describe_photo(pil_img: Image.Image) -> str:
    return _vision_describe(pil_img, (
        "This is a photograph from a nutrition science book. Describe:\n"
        "1. What is shown (food item, ingredient, meal, person, lab setting, etc.)\n"
        "2. Any visible text, labels, or captions in the image\n"
        "3. Why this photo is likely relevant to nutrition science"
    ))


def _describe_other(pil_img: Image.Image) -> str:
    return _vision_describe(pil_img, (
        "This image is from a nutrition science book. "
        "Describe what you see: its type, content, any text or labels, "
        "and the key information it conveys relevant to nutrition or health."
    ))


# Dispatch table — maps visual type → description function
_DESCRIBE_FN = {
    "table":   _describe_table_image,
    "graph":   _describe_graph,
    "diagram": _describe_diagram,
    "photo":   _describe_photo,
    "other":   _describe_other,
}


# ---------------------------------------------------------------------------
# Visual (image) extraction
# ---------------------------------------------------------------------------

def extract_visual_chunks(
    pdf_path:   str,
    doc_id:     str,
    metadata:   Dict,
    output_dir: str = OUTPUT_DIR,
    test_limit: int = 0,
    max_pages:  int = 0,
) -> List[Dict]:
    """
    Extract every image from the PDF, classify it with Gemini 2.0 Flash,
    generate a rich description, and return one chunk per unique image.

    Deduplication: perceptual hashing skips repeated images (logos, watermarks).
    Saved files: output_dir/{doc_id}/page{N}_img{M}.png

    Every chunk carries:
        doc_id, content_type (visual_table / visual_graph / ...), page,
        visual_index, visual_type, dimensions, image_path, + your metadata.
    """
    doc       = fitz.open(pdf_path)
    base_meta = _base_metadata(doc_id, metadata)
    chunks    = []

    seen_hashes: Dict[str, int] = {}
    type_counts: Dict[str, int] = {}   # tracks how many of each type extracted
    img_save_dir = Path(output_dir) / doc_id
    img_save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n🖼️  Extracting visuals — '{doc_id}' ({len(doc)} pages)")
    if max_pages:
        print(f"   ⚠️  PAGE LIMIT: first {max_pages} pages only")
    if test_limit:
        print(f"   ⚠️  TEST MODE: max {test_limit} per visual type")

    page_limit = min(max_pages, len(doc)) if max_pages else len(doc)

    for page_num in range(page_limit):
        page       = doc[page_num]
        image_list = page.get_images(full=True)

        if not image_list:
            continue

        for img_index, img in enumerate(image_list):
            try:
                xref       = img[0]
                base_image = doc.extract_image(xref)
                pil_img    = Image.open(io.BytesIO(base_image["image"])).convert("RGB")
                width, height = pil_img.size

                # Skip images that are too small
                if (width * height < MIN_IMAGE_PIXELS
                        or width  < MIN_IMAGE_WIDTH
                        or height < MIN_IMAGE_HEIGHT):
                    continue

                # Skip duplicate images
                h = _image_hash(pil_img)
                if h in seen_hashes:
                    print(f"   ↩️  Page {page_num+1} img{img_index}: duplicate of page {seen_hashes[h]}, skipped")
                    continue
                seen_hashes[h] = page_num + 1

                # Save to disk for reference
                img_filename = f"page{page_num+1}_img{img_index}.png"
                img_path     = img_save_dir / img_filename
                pil_img.save(str(img_path))

                print(f"   🔍 Page {page_num+1} img{img_index} ({width}×{height}) — classifying...")
                visual_type = _classify_visual(pil_img)

                # Skip if we've already hit the test limit for this type
                if test_limit and type_counts.get(visual_type, 0) >= test_limit:
                    print(f"      → {visual_type} — limit reached, skipping")
                    continue

                print(f"      → {visual_type} — describing...")

                description = _DESCRIBE_FN[visual_type](pil_img)

                searchable_text = (
                    f"VISUAL [{visual_type.upper()}] — Source: {doc_id}, Page {page_num + 1}\n\n"
                    f"{description}\n\n"
                    f"Image file: {img_filename}"
                )

                chunks.append({
                    "text": searchable_text,
                    "metadata": {
                        **base_meta,
                        "content_type": f"visual_{visual_type}",
                        "page":         page_num + 1,
                        "visual_index": img_index,
                        "visual_type":  visual_type,
                        "dimensions":   f"{width}x{height}",
                        "image_path":   str(img_path),
                    },
                })

                type_counts[visual_type] = type_counts.get(visual_type, 0) + 1

            except Exception as e:
                print(f"   ❌ Page {page_num+1} img{img_index}: {e}")
                continue

    print(f"   ✅ {len(chunks)} visual chunks extracted")
    doc.close()
    return chunks


# ---------------------------------------------------------------------------
# Master extraction function
# ---------------------------------------------------------------------------

def extract_all(
    pdf_path:        str,
    doc_id:          str,
    metadata:        Dict,
    output_dir:      str  = OUTPUT_DIR,
    chunk_size:      int  = DEFAULT_CHUNK_TOKENS,
    overlap:         int  = DEFAULT_OVERLAP_TOKENS,
    extract_text:    bool = True,
    extract_tables:  bool = True,
    extract_visuals: bool = True,
    test_limit:      int  = 0,   # 0 = full run, N = max N visuals per type
    max_pages:       int  = 0,   # 0 = all pages, N = only first N pages
) -> List[Dict]:
    """
    Run the full extraction pipeline on one PDF.

    Args:
        pdf_path:        Path to the PDF.
        doc_id:          Unique ID for this book — used to distinguish chunks
                        from different PDFs in your vector store.
                        e.g. 'nutrition-vol1', 'nutrition-vol2'
        metadata:        Extra fields attached to every chunk from this PDF.
                        e.g. {"lang": "en", "book_title": "...", "topic": "nutrition"}
        output_dir:      Where extracted images are saved.
        chunk_size:      Target chunk size in approximate tokens.
        overlap:         Overlap between consecutive text chunks in tokens.
        extract_text:    Set False to skip text extraction.
        extract_tables:  Set False to skip table extraction.
        extract_visuals: Set False to skip vision extraction (saves API quota).

    Returns:
        Combined list of all chunks. Each chunk is:
        {
            "text": "...",
            "metadata": {
                "doc_id": "nutrition-vol1",        <- always present
                "content_type": "text"|"table"|"visual_graph"|...,
                "page": 12,
                "chapter": "Chapter 3: Macronutrients",
                "section": "3.2 Proteins",
                ... (+ your custom metadata fields)
            }
        }
    """
    all_chunks: List[Dict] = []

    divider = "=" * 60
    print(f"\n{divider}")
    print(f"  Extraction start : {doc_id}")
    print(f"  File             : {pdf_path}")
    print(f"  Vision model     : {GEMINI_MODEL}")
    print(f"  Meta             : {json.dumps(metadata, ensure_ascii=False)}")
    print(divider)

    if extract_text:
        all_chunks.extend(
            extract_text_chunks(pdf_path, doc_id, metadata, chunk_size, overlap, max_pages)
        )

    if extract_tables:
        all_chunks.extend(
            extract_table_chunks(pdf_path, doc_id, metadata, max_pages)
        )

    if extract_visuals:
        all_chunks.extend(
            extract_visual_chunks(pdf_path, doc_id, metadata, output_dir, test_limit, max_pages)
        )

    breakdown: Dict[str, int] = {}
    for c in all_chunks:
        ct = c["metadata"].get("content_type", "unknown")
        breakdown[ct] = breakdown.get(ct, 0) + 1

    print(f"\n{divider}")
    print(f"  ✅ DONE: {doc_id}  —  {len(all_chunks)} total chunks")
    for ct, count in sorted(breakdown.items()):
        print(f"     {ct:<25} {count}")
    print(divider + "\n")

    return all_chunks


# ---------------------------------------------------------------------------
# JSON persistence — save before embedding, load to resume
# ---------------------------------------------------------------------------

def save_chunks_to_json(chunks: List[Dict], output_path: str) -> None:
    """Save chunks to JSON before embedding so you never re-run extraction."""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"💾 Saved {len(chunks)} chunks → {output_path}")


def load_chunks_from_json(json_path: str) -> List[Dict]:
    """Load previously saved chunks to continue from the embedding step."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"📂 Loaded {len(data)} chunks ← {json_path}")
    return data


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    # ── Book 1 ──────────────────────────────────────────────────────────────
    chunks_vol1 = extract_all(
        pdf_path="books/Nutrition_and_Diagnosis_Related_Care.pdf",
        doc_id="nutrition-vol1",
        metadata={
            "lang":       "en",
            "book_title": "Nutrition Science Volume 1",
            "topic":      "nutrition",
            "version":    "8.0",
        },
    )
    save_chunks_to_json(chunks_vol1, "chunks_vol1.json")

    # ── Book 2 ──────────────────────────────────────────────────────────────
    chunks_vol2 = extract_all(
        pdf_path="books/Krause_and_Mahan's_Food_and_the_Nutrition_Care_Process.pdf",
        doc_id="nutrition-vol2",
        metadata={
            "lang":       "en",
            "book_title": "Nutrition Science Volume 2",
            "topic":      "nutrition",
            "version":    "16.0",
        },
    )
    save_chunks_to_json(chunks_vol2, "chunks_vol2.json")

    # ── Quick preview ────────────────────────────────────────────────────────
    print("\n── Sample chunks ──")
    for chunk in chunks_vol1[:3]:
        m = chunk["metadata"]
        print(f"\n[{m['content_type']}] doc={m['doc_id']} page={m.get('page', m.get('page_start'))}")
        print(chunk["text"][:300])
        print("---")