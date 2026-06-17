#!/usr/bin/env python3
"""Generate relevance judgments (qrels) for the retrieval KPI harness.

Pooling-based IR evaluation: for each eval query we embed it with the SAME
bge pipeline used to build the .vdb, retrieve the top-N candidate chunks by
cosine similarity, then ask Gemini 2.5 Flash Lite to grade each candidate
0 (irrelevant) / 1 (relevant) / 2 (highly relevant). The union of graded
candidates forms the qrels used to compute Precision@5, Recall@10, NDCG@10
and MRR on-device.

The chunk ids match the .vdb because vdb_build assigns ids in .vdbin order,
and we reproduce that order by re-running the identical extract+chunk step.

Usage:
  GEMINI_API_KEY=... python3 tools/eval/gen_qrels.py \
    --input ../data/Class_10_Mathematics_English_2025_Edition-www.tntextbooks.in.pdf \
    --model tools/builder/models/bge-small-en-v1.5 \
    --queries example/assets/eval/eval_queries.json \
    --out example/assets/eval/qrels.json \
    --pool 25
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "builder"))

from chunker import chunk_pages, extract_pages  # noqa: E402
from embedder import load_embedder  # noqa: E402

GEMINI_MODEL = "gemini-2.5-flash-lite"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

_GRADE_SCHEMA = {
    "type": "object",
    "properties": {
        "grades": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "integer"},
                    "grade": {"type": "integer"},
                },
                "required": ["chunk_id", "grade"],
            },
        }
    },
    "required": ["grades"],
}


def grade_with_gemini(api_key: str, query: str,
                      candidates: list[tuple[int, str]]) -> dict[int, int]:
    """Returns {chunk_id: grade} for the candidate chunks."""
    listing = "\n\n".join(
        f"[chunk {cid}]\n{text[:700]}" for cid, text in candidates)
    prompt = (
        "You are grading the relevance of textbook passages to a student's "
        "search query, for a Class 10 Mathematics textbook.\n\n"
        f"QUERY: {query}\n\n"
        "For EACH passage below, assign a relevance grade:\n"
        "  2 = highly relevant (directly answers / defines the query topic)\n"
        "  1 = relevant (related, partially useful)\n"
        "  0 = irrelevant\n\n"
        "Be strict: most passages are 0. Only the passages truly about the "
        "query topic get 1 or 2.\n\n"
        f"PASSAGES:\n{listing}"
    )
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": _GRADE_SCHEMA,
        },
    }
    req = urllib.request.Request(
        f"{GEMINI_URL}?key={api_key}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            text = payload["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            return {int(g["chunk_id"]): int(g["grade"])
                    for g in parsed.get("grades", [])}
        except Exception as e:  # noqa: BLE001
            wait = 2 ** attempt
            print(f"  [gemini] attempt {attempt + 1} failed ({e}); retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError("Gemini grading failed after retries")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate qrels via Gemini")
    ap.add_argument("--input", required=True, help="source PDF (same as build)")
    ap.add_argument("--model", required=True, help="bge model dir")
    ap.add_argument("--queries", required=True, help="eval_queries.json")
    ap.add_argument("--out", required=True, help="output qrels.json")
    ap.add_argument("--chunk-size", type=int, default=200)
    ap.add_argument("--overlap", type=int, default=20)
    ap.add_argument("--pool", type=int, default=25, help="candidates per query")
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("ERROR: set GEMINI_API_KEY in the environment.", file=sys.stderr)
        return 2

    print("Reproducing corpus chunks (must match the .vdb build)...")
    pages = extract_pages(args.input, None)
    chunks = chunk_pages(pages, args.chunk_size, args.overlap)
    texts = [c.text for c in chunks]
    print(f"  -> {len(texts)} chunks")

    embedder = load_embedder(args.model)
    print(f"Embedding corpus + queries with: {embedder.name}")
    passages = embedder.embed(texts, "passage")  # [N, D], L2-normalized

    with open(args.queries, encoding="utf-8") as f:
        queries = json.load(f)["queries"]
    qtexts = [q["text"] for q in queries]
    qvecs = embedder.embed(qtexts, "query")       # [Q, D], L2-normalized

    sims = qvecs @ passages.T                      # cosine (both normalized)
    qrels: dict[str, dict[str, int]] = {}
    for i, q in enumerate(queries):
        top = np.argsort(-sims[i])[: args.pool]
        candidates = [(int(cid), texts[cid]) for cid in top]
        print(f"[{q['id']}] grading {len(candidates)} candidates: {q['text']}")
        grades = grade_with_gemini(api_key, q["text"], candidates)
        rels = {str(cid): g for cid, g in grades.items() if g > 0}
        qrels[q["id"]] = rels
        print(f"  -> {len(rels)} relevant "
              f"({sum(1 for g in rels.values() if g == 2)} highly)")
        time.sleep(0.3)

    out = {
        "note": "Generated by gen_qrels.py via Gemini 2.5 Flash Lite (pooled "
                "top-N candidates, graded 0/1/2). Spot-review before trusting.",
        "model": GEMINI_MODEL,
        "pool": args.pool,
        "qrels": qrels,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    total = sum(len(v) for v in qrels.values())
    print(f"\nWrote {args.out}: {len(qrels)} queries, {total} relevance judgments")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
