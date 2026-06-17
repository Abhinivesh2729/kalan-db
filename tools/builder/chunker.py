"""PDF text extraction + chunking (PRD §6.4).

Uses poppler's `pdftotext` (already available) to extract per-page text, then
splits into ~chunk_size-token windows with overlap, preferring sentence
boundaries and discarding fragments below the minimum size.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    page: int
    chapter: int
    token_count: int = 0
    book_id: int = 0
    subject: int = 255
    grade: int = 0
    language: int = 0  # EN


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_CHAPTER_RE = re.compile(r"\bchapter\s+(\d+)\b", re.IGNORECASE)
_WS = re.compile(r"\s+")


def extract_pages(pdf_path: str, max_pages: int | None = None) -> list[str]:
    """Returns a list of page texts using pdftotext (form-feed separated)."""
    cmd = ["pdftotext"]
    if max_pages:
        cmd += ["-l", str(max_pages)]
    cmd += [pdf_path, "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    text = out.decode("utf-8", errors="replace")
    pages = text.split("\f")
    return pages


def _tokenize_ws(text: str) -> list[str]:
    return [t for t in _WS.split(text) if t]


def chunk_pages(
    pages: list[str],
    chunk_size: int = 200,
    overlap: int = 20,
    min_size: int = 50,
) -> list[Chunk]:
    """Splits pages into overlapping, sentence-aware chunks."""
    chunks: list[Chunk] = []
    chapter = 1
    for page_idx, page_text in enumerate(pages, start=1):
        page_text = page_text.strip()
        if not page_text:
            continue
        m = _CHAPTER_RE.search(page_text)
        if m:
            chapter = int(m.group(1))

        sentences = _SENT_SPLIT.split(page_text)
        cur: list[str] = []
        cur_tokens = 0
        for sent in sentences:
            stoks = _tokenize_ws(sent)
            if not stoks:
                continue
            if cur_tokens + len(stoks) > chunk_size and cur_tokens >= min_size:
                chunks.append(_make_chunk(cur, page_idx, chapter))
                # carry overlap tokens into the next chunk
                carry = _tokenize_ws(" ".join(cur))[-overlap:]
                cur = [" ".join(carry)] if carry else []
                cur_tokens = len(carry)
            cur.append(sent)
            cur_tokens += len(stoks)
        if cur_tokens >= min_size:
            chunks.append(_make_chunk(cur, page_idx, chapter))
    return chunks


def _make_chunk(parts: list[str], page: int, chapter: int) -> Chunk:
    text = _WS.sub(" ", " ".join(parts)).strip()
    return Chunk(text=text, page=page, chapter=chapter,
                 token_count=len(_tokenize_ws(text)))
