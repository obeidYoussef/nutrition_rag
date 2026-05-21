"""
settings.py
===========
Centralized configuration for the project:
- Loads `.env` from the project root (works on Windows/macOS/Linux).
- Normalizes key filesystem paths so scripts can run from any CWD.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent

# Load env from project-local .env (do not override already-set process env)
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _as_project_path(value: str, default_rel: str) -> Path:
    raw = (value or "").strip() or default_rel
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


# Common paths (always absolute)
CHROMA_DIR_PATH = _as_project_path(os.getenv("CHROMA_DIR", ""), "chroma_db")
OUTPUT_DIR_PATH = _as_project_path(os.getenv("OUTPUT_DIR", ""), "extracted_assets")
README_OUTPUT_PATH = _as_project_path(os.getenv("README_OUTPUT", ""), "answers.md")
CHAT_HISTORY_PATH = _as_project_path(os.getenv("CHAT_HISTORY_FILE", ""), "chat_history.json")

# Frequently used env vars (kept as strings for libraries that expect str)
CHROMA_DIR = str(CHROMA_DIR_PATH)
OUTPUT_DIR = str(OUTPUT_DIR_PATH)
README_OUTPUT = str(README_OUTPUT_PATH)
CHAT_HISTORY_FILE = str(CHAT_HISTORY_PATH)

