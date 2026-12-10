"""Keyword (BM25) knowledge base over the bundled IS 456:2000 text plus per-thread uploads.

Chunks are split at markdown headings so every hit carries its clause heading
(e.g. "40.4 Design of Shear Reinforcement") for citation.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from rank_bm25 import BM25Okapi

IS456_PATH = Path(__file__).resolve().parent.parent / "pdf_to_markdown_assets" / "combined_is_456_1-127.md"
IS456_SOURCE = "IS 456:2000"
MAX_CHUNK_CHARS = 2500

_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_TAG_RE = re.compile(r"<[^>]+>")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_TABLE_CAPTION_RE = re.compile(r"^\s*Table\s+\d+\b")
_PAGE_HEADER_RE = re.compile(r"^(IS\s*\$?\s*456|SECTION\s+[XVI]+\s*$|NOTES?\s*$)", re.IGNORECASE)
_TOKEN_RE = re.compile(r"\d+(?:\.\d+)+|[a-z]+|\d+")
_STOP = {
    "the", "of", "and", "a", "an", "to", "in", "for", "is", "be", "shall", "on", "by", "with",
    "as", "or", "at", "that", "this", "it", "are", "from", "which", "what", "does", "say",
    "about", "how", "when", "where", "should", "can", "i", "me", "my", "per", "under",
}


@dataclass
class Chunk:
    source: str
    heading: str
    text: str


def clean_markdown(text: str) -> str:
    text = _IMG_RE.sub("", text)
    text = text.replace("<br>", " ")
    text = _TAG_RE.sub(" ", text)
    return text


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


def chunk_markdown(text: str, source: str) -> List[Chunk]:
    chunks: List[Chunk] = []
    heading = source
    buf: List[str] = []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            for i in range(0, len(body), MAX_CHUNK_CHARS):
                chunks.append(Chunk(source=source, heading=heading, text=body[i : i + MAX_CHUNK_CHARS]))

    clause_heading = heading
    in_table = False  # inside a captioned table: chunk it on its own
    seen_rows = False
    for line in clean_markdown(text).splitlines():
        m = _HEADING_RE.match(line)
        if m and _PAGE_HEADER_RE.match(m.group(2).strip()):
            m = None
            line = ""
        cap = _TABLE_CAPTION_RE.match(line)
        if m:
            flush()
            buf = []
            heading = clause_heading = m.group(2).strip().strip("#").strip() or heading
            in_table = seen_rows = False
        elif cap:
            flush()
            buf = [line]
            heading = f"{line.strip()[:80]} (under {clause_heading})"
            in_table, seen_rows = True, False
        elif in_table and seen_rows and line.strip() and not line.lstrip().startswith("|"):
            flush()
            buf = [line]
            heading = clause_heading
            in_table = seen_rows = False
        else:
            if in_table and line.lstrip().startswith("|"):
                seen_rows = True
            buf.append(line)
    flush()
    return chunks


class Index:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        corpus = [tokenize(c.heading + " " + c.text) for c in chunks]
        self.bm25 = BM25Okapi(corpus) if chunks else None

    def search(self, query: str, k: int = 4) -> List[tuple]:
        if not self.bm25:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(float(scores[i]), self.chunks[i]) for i in ranked if scores[i] > 0]


_lock = threading.Lock()
_base: Optional[Index] = None
_threads: Dict[str, List[Index]] = {}
_thread_files: Dict[str, List[dict]] = {}


def base_index() -> Index:
    global _base
    with _lock:
        if _base is None:
            text = IS456_PATH.read_text(encoding="utf-8") if IS456_PATH.exists() else ""
            _base = Index(chunk_markdown(text, IS456_SOURCE))
        return _base


def ingest(file_bytes: bytes, thread_id: str, filename: str) -> dict:
    text = file_bytes.decode("utf-8", errors="replace")
    if not text.strip():
        raise ValueError("Uploaded file is empty.")
    chunks = chunk_markdown(text, filename)
    with _lock:
        _threads.setdefault(str(thread_id), []).append(Index(chunks))
        info = {"filename": filename, "chunks": len(chunks)}
        _thread_files.setdefault(str(thread_id), []).append(info)
    return info


def thread_files(thread_id: str) -> List[dict]:
    return list(_thread_files.get(str(thread_id), []))


def search(query: str, thread_id: Optional[str] = None, k: int = 4) -> List[Chunk]:
    """Top-k chunks across the IS 456 index and this thread's uploads.
    Upload hits get a small boost so a user's own document wins ties."""
    hits = [(s, c) for s, c in base_index().search(query, k)]
    for idx in _threads.get(str(thread_id), []) if thread_id else []:
        hits += [(s * 1.2, c) for s, c in idx.search(query, k)]
    hits.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in hits[:k]]
