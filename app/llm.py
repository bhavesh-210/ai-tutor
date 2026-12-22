"""The only file that talks to a model. Everything else calls embed() and chat(),
so moving from Ollama to Groq/Gemini would change this file and nothing else."""
import hashlib
import re

import httpx
import numpy as np

from . import config as C


class ModelUnavailable(Exception):
    """Ollama is stopped, timed out, or the model is not pulled. main.py turns this into a 503."""


def _post(path: str, payload: dict, timeout: float) -> dict:
    try:
        r = httpx.post(f"{C.OLLAMA_URL}{path}", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPStatusError as e:
        raise ModelUnavailable(f"Ollama returned {e.response.status_code}. Is '{payload['model']}' pulled?")
    except httpx.HTTPError:
        raise ModelUnavailable("The AI model is not reachable. Start Ollama and try again.")


def _fake_embed(text: str) -> np.ndarray:
    """Word-count vector: enough to test the plumbing without a model, not real 'meaning'."""
    v = np.zeros(256, dtype="float32")
    for w in re.findall(r"[a-z]{3,}", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
    return v


def _embed(texts: list[str]) -> np.ndarray:
    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])
    else:
        batches = [texts[i : i + 16] for i in range(0, len(texts), 16)]  # small requests, no timeouts
        m = np.vstack([
            np.array(_post("/api/embed", {"model": C.EMBED_MODEL, "input": b}, 120)["embeddings"], dtype="float32")
            for b in batches
        ])
    # Divide each vector by its length. Then a plain dot product IS the cosine similarity.
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return m / norms


# nomic-embed-text was trained with these prefixes: stored text and questions are embedded
# differently. Two named functions make it impossible to forget or mix up a prefix.
def embed_docs(texts: list[str]) -> np.ndarray:
    return _embed(["search_document: " + t for t in texts])


def embed_query(text: str) -> np.ndarray:
    return _embed(["search_query: " + text])[0]


def chat(system: str, user: str) -> str:
    if C.FAKE_MODELS:
        return "[fake-llm] " + user[-200:]
    out = _post("/api/chat", {
        "model": C.CHAT_MODEL,
        "stream": False,
        # temperature 0: a tutor should be factual and repeatable, not creative
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 300},  # 300 tokens: stops a runaway reply
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }, 180)
    return out["message"]["content"].strip()
