"""Grade the whole system on tests/golden.json: python -m scripts.eval samples/Sound.pdf

Four separate scores, because 'it got it wrong' is not useful unless you know which part failed.
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from app import images, rag
from app import config as C
from scripts.chunk_experiment import rank_of_evidence

if __name__ == "__main__":
    _, chunks, vectors = rag.index_pdf(sys.argv[1])
    items = images.load_images()
    image_vectors = images.build_image_index(items)
    golden = json.loads((C.ROOT / "tests/golden.json").read_text("utf-8"))
    tally = {"retrieval": [], "answered/refused correctly": [], "answer has key fact": [], "image": []}
    print(f"MIN_SIM={C.MIN_SIM} IMG_MIN_SIM={C.IMG_MIN_SIM} model={C.CHAT_MODEL}\n")
    print(f"{'question':62} {'top':>5}  {'refused by':10} {'image':8} {'img score':9} result")
    with ThreadPoolExecutor(4) as pool:  # 4 questions at a time; map() keeps the order
        results = list(pool.map(lambda g: rag.answer(g["q"], chunks, vectors), golden))
    for g, r in zip(golden, results):
        scores = images.score_images(g["q"], r["answer"], items, image_vectors)
        img = images.pick_image(g["q"], r, items, image_vectors)
        img_id = img["id"] if img else None
        checks = {}
        if g.get("refuse"):
            checks["answered/refused correctly"] = not r["grounded"]
            checks["image"] = img_id is None
        else:
            checks["retrieval"] = (rank_of_evidence(g, chunks, vectors) or 99) <= C.TOP_K
            checks["answered/refused correctly"] = r["grounded"] or g.get("may_refuse", False)
            if r["grounded"]:
                checks["answer has key fact"] = all(re.search(w, r["answer"], re.I) for w in g["words"])
            if g["image"] != "any":  # 'any' = more than one outcome is defensible, so not graded
                checks["image"] = img_id == g["image"]
        for k, ok in checks.items():
            tally[k].append(ok)
        failed = [k for k, ok in checks.items() if not ok]
        print(f"{g['q'][:62]:62} {r['top_score']:.3f}  {str(r['refused_by'] or '-'):10} {str(img_id or '-'):8} "
              f"{items[int(scores.argmax())]['id'][-3:]}:{scores.max():.3f} {'ok' if not failed else 'FAIL ' + ', '.join(failed)}")
        if "-v" in sys.argv:
            print("     ->", r["answer"].replace("\n", " "))
    print()
    for k, v in tally.items():
        print(f"{k:28} {sum(v)}/{len(v)}")
