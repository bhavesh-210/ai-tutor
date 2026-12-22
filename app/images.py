"""Pick the one diagram that fits an answer, or none."""
import json
import re

import numpy as np

from . import config as C
from . import llm

KEYWORD_BONUS = 0.03  # small on purpose: breaks ties, cannot rescue a bad match


def load_images() -> list[dict]:
    items = json.loads((C.ROOT / "data" / "images.json").read_text("utf-8"))
    for it in items:  # fail at startup, not in front of a user
        if not (C.ROOT / "static" / "images" / it["filename"]).exists():
            raise FileNotFoundError(f"images.json lists a missing file: {it['filename']}")
        it["url"] = f"/static/images/{it['filename']}"
    return items


def build_image_index(items: list[dict]) -> np.ndarray:
    # We embed our written description of each picture, never the pixels.
    return llm.embed_docs([f"{i['title']}. {', '.join(i['keywords'])}. {i['description']}" for i in items])


def score_images(question: str, answer: str, items: list[dict], vectors: np.ndarray) -> np.ndarray:
    # The question says what the student wants (0.6); the answer adds words they did not use (0.4).
    scores = 0.6 * (vectors @ llm.embed_query(question)) + 0.4 * (vectors @ llm.embed_query(answer[:500]))
    for j, it in enumerate(items):
        # \b = whole words only, so 'echo' does not match 'echocardiography'
        if any(re.search(rf"\b{re.escape(k)}\b", question, re.I) for k in it["keywords"]):
            scores[j] += KEYWORD_BONUS
    return scores


def pick_image(question: str, result: dict, items: list[dict], vectors: np.ndarray):
    """Return one image dict, or None. A wrong picture is worse than no picture."""
    if not result["grounded"]:
        return None
    scores = score_images(question, result["answer"], items, vectors)
    best = int(np.argmax(scores))
    if scores[best] < C.IMG_MIN_SIM:
        return None
    return {**items[best], "score": round(float(scores[best]), 3)}
