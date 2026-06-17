#!/usr/bin/env python3
"""Offline build pipeline CLI (PRD §6).

Extracts + chunks PDFs, embeds chunks (e5 ONNX or fallback), writes the binary
intermediate, then invokes the native `vdb_build` tool to construct the BM25 +
HNSW indexes and emit the final .vdb. Also pre-embeds a demo/eval query set
(vectors shipped alongside the .vdb), since the PoC does not embed queries
on-device.

Example:
  python tools/builder/builder.py \
    --input data/Class_10_Mathematics_English.pdf \
    --output example/assets/textbooks.vdb \
    --subject MATHS --grade 10 --book-id 1 \
    --dim 384 --chunk-size 200 --overlap 20 \
    --model tools/builder/models/e5-small \
    --queries tools/builder/demo_queries.txt \
    --vdb-build build/native/vdb_build
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chunker import chunk_pages, extract_pages  # noqa: E402
from embedder import DIM, load_embedder  # noqa: E402
from vdb_writer import write_intermediate  # noqa: E402

SUBJECTS = {"ENGLISH": 0, "TAMIL": 1, "MATHS": 2, "SCIENCE": 3, "SOCIAL": 4,
            "OTHER": 255}
LANGUAGES = {"EN": 0, "TA": 1, "BILINGUAL": 2}


def main() -> int:
    ap = argparse.ArgumentParser(description="VectorDB offline builder")
    ap.add_argument("--input", required=True, help="source PDF")
    ap.add_argument("--output", required=True, help="output .vdb path")
    ap.add_argument("--subject", default="OTHER", choices=list(SUBJECTS))
    ap.add_argument("--language", default="EN", choices=list(LANGUAGES))
    ap.add_argument("--grade", type=int, default=0)
    ap.add_argument("--book-id", type=int, default=1)
    ap.add_argument("--dim", type=int, default=DIM)
    ap.add_argument("--chunk-size", type=int, default=200)
    ap.add_argument("--overlap", type=int, default=20)
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--model", default=None, help="dir with tokenizer.json + .onnx")
    ap.add_argument("--queries", default=None, help="newline-separated eval queries")
    ap.add_argument("--vdb-build", required=True, help="path to native vdb_build")
    args = ap.parse_args()

    print(f"Extracting text from {args.input} ...")
    pages = extract_pages(args.input, args.max_pages)
    chunks = chunk_pages(pages, args.chunk_size, args.overlap)
    if not chunks:
        print("No chunks produced — check the PDF / extraction.", file=sys.stderr)
        return 1
    for c in chunks:
        c.book_id = args.book_id
        c.subject = SUBJECTS[args.subject]
        c.grade = args.grade
        c.language = LANGUAGES[args.language]
    print(f"  -> {len(chunks)} chunks across {len(pages)} pages")

    embedder = load_embedder(args.model)
    print(f"Embedding with: {embedder.name}")
    vectors = embedder.embed([c.text for c in chunks], "passage")
    assert vectors.shape[1] == args.dim, "embedding dim mismatch"

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    intermediate = args.output + ".vdbin"
    write_intermediate(intermediate, chunks, vectors, args.dim, metric=0)
    print(f"Wrote intermediate {intermediate}")

    cmd = [args.vdb_build, "--input", intermediate, "--output", args.output]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    os.remove(intermediate)

    # Pre-embed demo/eval queries (query: prefix) for the on-device demo.
    if args.queries and os.path.exists(args.queries):
        with open(args.queries, encoding="utf-8") as f:
            qtexts = [ln.strip() for ln in f if ln.strip()]
        if qtexts:
            qvecs = embedder.embed(qtexts, "query")
            qout = os.path.splitext(args.output)[0] + "_queries.json"
            payload = {
                "dim": args.dim,
                "embedder": embedder.name,
                "queries": [
                    {"text": t, "vector": [round(float(x), 6) for x in v]}
                    for t, v in zip(qtexts, qvecs)
                ],
            }
            with open(qout, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            print(f"Wrote {len(qtexts)} pre-embedded queries -> {qout}")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
