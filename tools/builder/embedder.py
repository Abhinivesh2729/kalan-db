"""Embedding for the offline pipeline (PRD §6.3).

Primary path: multilingual-e5-small via ONNX Runtime (mean-pool + L2 normalize,
with the required `query:` / `passage:` prefixes).

Fallback path: a deterministic hashed bag-of-words embedder used when the ONNX
model / onnxruntime is unavailable. It lets the full build + on-device demo run
end-to-end without the ~120 MB model download; swap in the real model for
quality evaluation. Build-time and query-time embeddings always come from the
SAME embedder instance, so vector/query consistency holds either way.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np

DIM = 384


class Embedder:
    def embed(self, texts: list[str], kind: str) -> np.ndarray:  # kind: passage|query
        raise NotImplementedError

    @property
    def name(self) -> str:
        return "base"


class HashEmbedder(Embedder):
    """Deterministic, model-free embedder (fallback / CI)."""

    def __init__(self, dim: int = DIM):
        self.dim = dim

    def embed(self, texts: list[str], kind: str) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in t.lower().split():
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if (h >> 8) & 1 else -1.0
                vecs[i, idx] += sign
            n = np.linalg.norm(vecs[i])
            if n > 0:
                vecs[i] /= n
        return vecs

    @property
    def name(self) -> str:
        return "hash-fallback"


class OnnxE5Embedder(Embedder):
    """multilingual-e5-small via ONNX Runtime + HF tokenizers."""

    def __init__(self, model_dir: str):
        import onnxruntime as ort  # noqa: F401
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        model_path = _find_onnx(model_dir)
        self.sess = ort.InferenceSession(model_path,
                                         providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.sess.get_inputs()}

    def embed(self, texts: list[str], kind: str) -> np.ndarray:
        prefix = "query: " if kind == "query" else "passage: "
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        batch = 64
        for start in range(0, len(texts), batch):
            chunk = [prefix + t for t in texts[start:start + batch]]
            enc = self.tok.encode_batch(chunk)
            maxlen = max(len(e.ids) for e in enc)
            ids = np.zeros((len(enc), maxlen), dtype=np.int64)
            mask = np.zeros((len(enc), maxlen), dtype=np.int64)
            for j, e in enumerate(enc):
                ids[j, : len(e.ids)] = e.ids
                mask[j, : len(e.attention_mask)] = e.attention_mask
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            last_hidden = self.sess.run(None, feeds)[0]  # [B,T,H]
            m = mask[:, :, None].astype(np.float32)
            summed = (last_hidden * m).sum(axis=1)
            counts = np.clip(m.sum(axis=1), 1e-9, None)
            emb = summed / counts
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            norms = np.clip(norms, 1e-12, None)
            out[start:start + len(enc)] = (emb / norms).astype(np.float32)
        return out

    @property
    def name(self) -> str:
        return "multilingual-e5-small (onnx)"


class BgeOnnxEmbedder(Embedder):
    """bge-small-en-v1.5 via ONNX Runtime + HF tokenizers.

    CLS pooling + L2 normalize (matches BAAI/bge-small-en-v1.5 sentence-transformers
    config: pooling_mode_cls_token + normalize_embeddings). Queries get the bge
    retrieval instruction; passages get NO prefix. This pipeline MUST stay identical
    to the on-device Dart `TextEmbedder`, or query/passage vectors won't compare.
    """

    QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_dir: str):
        import onnxruntime as ort  # noqa: F401
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.tok.enable_truncation(max_length=512)  # BERT position limit
        model_path = _find_onnx(model_dir)
        self.sess = ort.InferenceSession(model_path,
                                         providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.sess.get_inputs()}

    def embed(self, texts: list[str], kind: str) -> np.ndarray:
        prefix = self.QUERY_INSTRUCTION if kind == "query" else ""
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        batch = 64
        for start in range(0, len(texts), batch):
            chunk = [prefix + t for t in texts[start:start + batch]]
            enc = self.tok.encode_batch(chunk)
            maxlen = max(len(e.ids) for e in enc)
            ids = np.zeros((len(enc), maxlen), dtype=np.int64)
            mask = np.zeros((len(enc), maxlen), dtype=np.int64)
            for j, e in enumerate(enc):
                ids[j, : len(e.ids)] = e.ids
                mask[j, : len(e.attention_mask)] = e.attention_mask
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            last_hidden = self.sess.run(None, feeds)[0]  # [B,T,H]
            emb = last_hidden[:, 0, :]                    # CLS token
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            norms = np.clip(norms, 1e-12, None)
            out[start:start + len(enc)] = (emb / norms).astype(np.float32)
        return out

    @property
    def name(self) -> str:
        return "bge-small-en-v1.5 (onnx-int8)"


def _find_onnx(model_dir: str) -> str:
    for cand in ("model.onnx", "model_quantized.onnx",
                 os.path.join("onnx", "model.onnx"),
                 os.path.join("onnx", "model_quantized.onnx")):
        p = os.path.join(model_dir, cand)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no .onnx model found under {model_dir}")


def _detect_arch(model_dir: str) -> str:
    """Reads config.json to pick the right embedder pipeline (bge vs e5)."""
    import json
    cfg = os.path.join(model_dir, "config.json")
    name = (model_dir or "").lower()
    if "bge" in name:
        return "bge"
    if "e5" in name:
        return "e5"
    if os.path.exists(cfg):
        try:
            with open(cfg, encoding="utf-8") as f:
                model_name = json.load(f).get("_name_or_path", "").lower()
            if "bge" in model_name:
                return "bge"
        except Exception:  # noqa: BLE001
            pass
    return "e5"


def load_embedder(model_dir: str | None) -> Embedder:
    """Returns the ONNX embedder if a model dir is usable, else the fallback.

    Selects the bge (CLS-pool) or e5 (mean-pool) pipeline from the model dir.
    """
    if model_dir and os.path.isdir(model_dir):
        arch = _detect_arch(model_dir)
        try:
            if arch == "bge":
                return BgeOnnxEmbedder(model_dir)
            return OnnxE5Embedder(model_dir)
        except Exception as e:  # noqa: BLE001
            print(f"[embedder] ONNX unavailable ({e}); using hash fallback")
    else:
        print("[embedder] no --model dir; using deterministic hash fallback")
    return HashEmbedder()
