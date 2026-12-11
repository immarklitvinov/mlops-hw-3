"""Local multilingual-e5-small embeddings with onnxruntime.

text -> tokens (tokenizers) -> per-token vectors (ONNX model) -> mean over real tokens
-> L2 normalisation. e5 models expect the prefixes "query: " and "passage: ".
"""
from functools import cache
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ort.set_default_logger_severity(3)  # errors only; warnings about telemetry are noise here


class Embedder(Protocol):
    model_id: str
    dim: int

    def embed_queries(self, texts: list[str]) -> np.ndarray: ...

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...


class LocalE5Embedder:
    def __init__(self, model_dir: Path, model_id: str, dim: int, max_tokens: int = 512, threads: int = 2):
        self.model_id = model_id
        self.dim = dim
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=max_tokens)
        pad_id = self._tokenizer.token_to_id("<pad>")
        self._tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(str(model_dir / "onnx" / "model.onnx"), options,
                                             providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed([f"query: {t}" for t in texts])

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._embed([f"passage: {t}" for t in texts])

    def _embed(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            encoded = self._tokenizer.encode_batch(texts[i:i + batch_size])
            ids = np.array([e.ids for e in encoded], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self._session.run(None, feeds)[0]  # (batch, tokens, dim)
            summed = (hidden * mask[..., None]).sum(axis=1)
            pooled = summed / np.clip(mask.sum(axis=1, keepdims=True), 1, None)
            out.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
        vectors = np.vstack(out) if out else np.zeros((0, self.dim), dtype=np.float32)
        if vectors.shape[1] != self.dim:
            raise ValueError(f"model returned dim {vectors.shape[1]}, config says {self.dim}")
        return vectors.astype(np.float32)


@cache
def get_embedder(models_dir: Path, model: str, revision: str, dim: int, max_tokens: int) -> LocalE5Embedder:
    """One instance per process: loading the model takes ~1 s and ~0.5 GB of memory."""
    model_dir = models_dir / model.split("/")[-1]
    pinned = (model_dir / "REVISION").read_text().strip() if (model_dir / "REVISION").exists() else None
    if pinned != revision:
        raise RuntimeError(f"model at {model_dir} has revision {pinned}, config expects {revision}")
    return LocalE5Embedder(model_dir, f"{model}@{revision[:7]}", dim, max_tokens)


def to_pgvector(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.7f}" for x in vec.tolist()) + "]"
