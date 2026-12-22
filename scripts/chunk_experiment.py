"""Compare chunk sizes on the golden questions: python -m scripts.chunk_experiment samples/Sound.pdf

hit@k = in how many questions do the top k chunks contain the sentence that holds the answer?
No LLM is used, so this measures retrieval alone and runs in seconds.
"""
import json
import sys

from app import rag
from app.config import ROOT


def rank_of_evidence(q: dict, chunks, vectors, k=10):
    for rank, (c, _) in enumerate(rag.retrieve(q["q"], chunks, vectors, k), 1):
        if any(e.lower() in c["text"].lower() for e in q["evidence"].split("|")):
            return rank
    return None


if __name__ == "__main__":
    golden = [g for g in json.loads((ROOT / "tests/golden.json").read_text("utf-8")) if "evidence" in g]
    print(f"{'words':>5} {'overlap':>7} {'chunks':>6} {'hit@1':>6} {'hit@3':>6} {'hit@4':>6} {'hit@5':>6} {'MRR':>5}  words sent to LLM")
    for words, overlap in [(80, 20), (140, 0), (140, 30), (140, 60), (250, 50)]:
        _, chunks, vectors = rag.index_pdf(sys.argv[1], words, overlap)
        ranks = [rank_of_evidence(g, chunks, vectors) for g in golden]
        hit = lambda k: sum(r is not None and r <= k for r in ranks)
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        avg = 4 * sum(len(c["text"].split()) for c in chunks) / len(chunks)
        print(f"{words:>5} {overlap:>7} {len(chunks):>6} {hit(1):>6} {hit(3):>6} {hit(4):>6} {hit(5):>6} {mrr:>5.2f}  ~{avg:.0f}   ({len(golden)} questions)")
        print("      missed at 4:", [g["q"] for g, r in zip(golden, ranks) if not r or r > 4])
