"""Text -> vector. Three interchangeable back-ends.

* ``fastembed``: small multilingual ONNX model (~220 MB) running on CPU. On an
  i5-8th-gen it embeds roughly 50-150 chunks/second: this is THE place where a local
  model is clearly worth it (free, private, fast enough, no rate limit).
* ``ollama``: uses an embedding model served by Ollama (e.g. nomic-embed-text).
* ``hashing``: no model at all (feature hashing of words and character trigrams).
  Quality is poor but it is deterministic and dependency-free: used for tests/demo.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

from ..config import RAGCfg


def _normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    if m.ndim == 1:
        m = m[None, :]
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class Embedder:
    dim: int = 0
    name: str = "base"

    def embed(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class HashingEmbedder(Embedder):
    name = "hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = re.findall(r"\w+", text.lower())
        feats = list(words)
        for w in words:
            w = f"#{w}#"
            feats += [w[i:i + 3] for i in range(max(1, len(w) - 2))]
        return feats

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for f in self._features(t):
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return _normalise(out)


class FastEmbedEmbedder(Embedder):
    name = "fastembed"

    def __init__(self, model: str):
        from fastembed import TextEmbedding  # lazy import: heavy

        self.model = TextEmbedding(model_name=model)
        self.dim = len(next(iter(self.model.embed(["dim probe"]))))

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.array(list(self.model.embed(texts, batch_size=32))))


class OllamaEmbedder(Embedder):
    name = "ollama"

    def __init__(self, model: str, base_url: str = "http://localhost:11434"):
        import httpx

        self.http = httpx.Client(timeout=300)
        self.model = model
        self.url = base_url.rstrip("/").removesuffix("/v1") + "/api/embed"
        self.dim = len(self.embed(["dim probe"])[0])

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        r = self.http.post(self.url, json={"model": self.model, "input": texts})
        r.raise_for_status()
        return _normalise(np.array(r.json()["embeddings"]))


def make_embedder(cfg: RAGCfg, ollama_url: str = "http://localhost:11434") -> Embedder:
    if cfg.embedder == "fastembed":
        return FastEmbedEmbedder(cfg.embed_model)
    if cfg.embedder == "ollama":
        return OllamaEmbedder(cfg.ollama_embed_model, ollama_url)
    return HashingEmbedder()
