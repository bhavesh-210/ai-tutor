"""Saves each uploaded chapter in data/<topicId>/ so it survives a server restart."""
import json
import re

import numpy as np

from . import config as C

_cache: dict = {}  # topics already read from disk


def topic_dir(topic_id: str):
    # The id comes from the browser, so treat it as hostile: '../../etc' must never reach the disk.
    if not re.fullmatch(r"[0-9a-f]{12}", topic_id):
        raise ValueError("Invalid topicId")
    return C.DATA_DIR / topic_id


def save(topic_id: str, chunks: list[dict], vectors: np.ndarray, pages: int) -> None:
    d = topic_dir(topic_id)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "vectors.npy", vectors)
    # written last: load() looks for this file, so a half-saved topic is never used
    (d / "chunks.json").write_text(json.dumps({"pages": pages, "chunks": chunks}, ensure_ascii=False), "utf-8")


def load(topic_id: str):
    """Return {"pages", "chunks", "vectors"} or None if the topic does not exist."""
    if topic_id not in _cache:
        d = topic_dir(topic_id)
        if not (d / "chunks.json").exists():
            return None
        topic = json.loads((d / "chunks.json").read_text("utf-8"))
        topic["vectors"] = np.load(d / "vectors.npy")
        _cache[topic_id] = topic
    return _cache[topic_id]
