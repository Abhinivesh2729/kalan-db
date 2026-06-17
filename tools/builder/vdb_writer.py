"""Writes the binary intermediate (.vdbin) consumed by the native vdb_build
tool. Format mirrors tools/builder/native/vdb_build.cpp exactly (little-endian).
"""

from __future__ import annotations

import struct

import numpy as np

from chunker import Chunk

_MAGIC = b"VDBI"
_VERSION = 1


def write_intermediate(path: str, chunks: list[Chunk], vectors: np.ndarray,
                       dim: int, metric: int = 0) -> None:
    assert vectors.shape == (len(chunks), dim), (vectors.shape, len(chunks), dim)
    vectors = np.ascontiguousarray(vectors, dtype="<f4")
    with open(path, "wb") as f:
        f.write(_MAGIC)
        f.write(struct.pack("<III", _VERSION, len(chunks), dim))
        f.write(struct.pack("<B", metric))
        f.write(b"\x00\x00\x00")  # padding
        for c in chunks:
            text = c.text.encode("utf-8")
            f.write(struct.pack(
                "<BBBBHHHI",
                c.book_id & 0xFF, c.subject & 0xFF, c.grade & 0xFF,
                c.language & 0xFF, c.chapter & 0xFFFF, c.page & 0xFFFF,
                min(c.token_count, 0xFFFF), len(text)))
            f.write(text)
        f.write(vectors.tobytes())
