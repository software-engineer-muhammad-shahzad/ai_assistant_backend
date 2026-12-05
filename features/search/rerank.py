"""The reranker: bge-reranker-v2-m3, run locally with ONNX Runtime from a model folder.

A reranker reads the question and ONE chunk together and gives a relevance score. That is far more exact than comparing
two separate embeddings, so it orders the candidates better and can tell "this chunk does not answer the question".

* The model files are NOT in Git and nothing is downloaded at run time: RERANK_MODEL_PATH is a folder with tokenizer.json
  and the ONNX file (RERANK_MODEL_FILE, for example onnx/model_int8.onnx).
* Score = sigmoid(logit), 0 to 1 (about 0.5 and above: relevant).
* Runs on the CPU, or on the GPU when onnxruntime-gpu is installed (RERANK_DEVICE auto / cpu / cuda).
* Any failure (folder missing, model broken, a run error) raises RerankError. The search then falls back to the normal
  ranking and the status below says so (GET /api/health). A failed load is retried after RETRY_SECONDS.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path

from backend.core.config import settings

log = logging.getLogger("rag.rerank")

RETRY_SECONDS = 60


class RerankError(Exception):
    """The reranker could not be loaded or could not score."""


class _State:
    reranker = None
    error: str | None = None
    failed_at = 0.0
    provider: str | None = None
    lock = threading.Lock()


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


class OnnxReranker:
    def __init__(self, folder: str, model_file: str, device: str, max_tokens: int):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root = Path(folder)
        tokenizer_path, model_path = root / "tokenizer.json", root / model_file
        for path in (tokenizer_path, model_path):
            if not path.is_file():
                raise RerankError(f"missing model file: {path}")
        available = ort.get_available_providers()
        use_cuda = device != "cpu" and "CUDAExecutionProvider" in available
        if device == "cuda" and not use_cuda:
            raise RerankError("RERANK_DEVICE=cuda but onnxruntime-gpu (CUDAExecutionProvider) is not available")
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.provider = self.session.get_providers()[0]
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.max_tokens = max_tokens
        self.pad_id = self.tokenizer.token_to_id("<pad>")
        if self.pad_id is None:
            self.pad_id = 1

    def _encode(self, query: str, text: str) -> list[int]:
        pair = self.tokenizer.encode(query, text)
        ids = pair.ids
        if len(ids) <= self.max_tokens:
            return ids
        # too long: the question stays whole (up to half), the chunk is cut at the end (</s> is kept as the last token)
        q = self.tokenizer.encode(query).ids
        q = q if len(q) <= self.max_tokens // 2 else q[: self.max_tokens // 2 - 1] + q[-1:]
        t = self.tokenizer.encode(text).ids[1:-1]                  # without <s> and </s>
        room = self.max_tokens - len(q) - 2
        return q + [2] + t[: max(1, room)] + [2]

    def score(self, query: str, texts: list[str], batch_size: int) -> list[float]:
        import numpy as np

        encoded = [self._encode(query, t) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: len(encoded[i]))       # similar lengths together: less padding
        scores = [0.0] * len(texts)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            width = max(len(encoded[i]) for i in idx)
            ids = np.full((len(idx), width), self.pad_id, dtype=np.int64)
            mask = np.zeros((len(idx), width), dtype=np.int64)
            for row, i in enumerate(idx):
                ids[row, :len(encoded[i])] = encoded[i]
                mask[row, :len(encoded[i])] = 1
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            logits = self.session.run(None, {k: v for k, v in feeds.items() if k in self.input_names})[0]
            for row, i in enumerate(idx):
                scores[i] = _sigmoid(float(np.asarray(logits)[row].reshape(-1)[0]))
        return scores


def _load():
    if not settings.rerank_model_path:
        raise RerankError("RERANK_MODEL_PATH is not set")
    return OnnxReranker(settings.rerank_model_path, settings.rerank_model_file, settings.rerank_device,
                        settings.rerank_max_tokens)


def get():
    """The loaded reranker (loaded on first use). Raises RerankError, also quickly for a recent failure."""
    if _State.reranker is not None:
        return _State.reranker
    with _State.lock:
        if _State.reranker is not None:
            return _State.reranker
        if _State.error and time.time() - _State.failed_at < RETRY_SECONDS:
            raise RerankError(_State.error)
        started = time.perf_counter()
        try:
            _State.reranker = _load()
        except RerankError as exc:
            _State.error, _State.failed_at = str(exc), time.time()
            raise
        except Exception as exc:
            _State.error, _State.failed_at = f"{type(exc).__name__}: {exc}", time.time()
            raise RerankError(_State.error) from exc
        _State.error, _State.provider = None, _State.reranker.provider
        log.info("reranker loaded in %.1f s (%s)", time.perf_counter() - started, _State.provider)
        return _State.reranker


def scores(query: str, texts: list[str]) -> list[float]:
    """The relevance score (0 to 1) of every text against the query. Raises RerankError."""
    if not texts:
        return []
    reranker = get()
    try:
        return reranker.score(query, texts, settings.rerank_batch_size)
    except RerankError:
        raise
    except Exception as exc:
        _State.error, _State.failed_at = f"{type(exc).__name__}: {exc}", time.time()
        raise RerankError(_State.error) from exc


def mark_failed(reason: str) -> None:
    """The search fell back to the normal ranking: the status shows why."""
    _State.error, _State.failed_at = reason, time.time()


def warm_up() -> None:
    """Load the model at start-up (prints a clear warning when it cannot be used). Never raises."""
    if not settings.rerank_enabled:
        return
    try:
        get()
        print(f"[rerank] reranker ready ({_State.provider}, {settings.rerank_model_file})", flush=True)
    except RerankError as exc:
        print(f"[rerank] WARNING: the reranker cannot be used, searching with the normal ranking: {exc}", flush=True)


def status() -> str | None:
    """None when the reranker is off, "ok", or "unavailable: <why>" (shown in GET /api/health)."""
    if not settings.rerank_enabled:
        return None
    if _State.error:
        return f"unavailable: {_State.error}"[:300]
    return "ok"


def reset() -> None:
    """For tests: forget the loaded model and the last error."""
    _State.reranker, _State.error, _State.failed_at, _State.provider = None, None, 0.0, None
