"""Choose IMG_MIN_SIM from data: python -m scripts.calibrate_images samples/Sound.pdf

Like calibrate.py, it uses questions that are not in tests/golden.json.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

from app import images, rag

SHOULD_SHOW = {
    "Why does a bell make a sound when it is struck?": "img_001",
    "Does a plucked rubber band make a sound?": "img_002",
    "What vibrates when we speak?": "img_003",
    "How do instruments like the sitar and flute make sound?": "img_004",
    "How are regions of high and low pressure created in air by a vibrating object?": "img_005",
    "What is rarefaction?": "img_005",
    "Does sound follow the same laws of reflection as light?": "img_006",
    "Why do we hear our shout again near a mountain?": "img_006",
}
SHOULD_NOT_SHOW = [
    "What is the frequency of a wave?", "What is wavelength?", "What is amplitude?",
    "What is infrasound?", "What is intensity of sound?", "What is echocardiography?",
    "How fast does sound travel in water?", "Which animals can hear ultrasound?",
    "How is ultrasound used for cleaning?", "Who was Heinrich Hertz?",
]

if __name__ == "__main__":
    _, chunks, vectors = rag.index_pdf(sys.argv[1])
    items = images.load_images()
    image_vectors = images.build_image_index(items)
    questions = list(SHOULD_SHOW) + SHOULD_NOT_SHOW
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda q: rag.answer(q, chunks, vectors), questions))
    rows = []
    for q, r in zip(questions, results):
        s = images.score_images(q, r["answer"], items, image_vectors)
        rows.append((q, items[int(s.argmax())]["id"], float(s.max()), r["grounded"]))
    for q, img, s, grounded in sorted(rows, key=lambda x: -x[2]):
        want = SHOULD_SHOW.get(q)
        print(f"  {s:.3f} {img} want {want or 'none   '} {'' if grounded else '(refused)'} {q}")
    for t in [x / 100 for x in range(50, 82, 2)]:
        ok = sum((img if g and s >= t else None) == SHOULD_SHOW.get(q) for q, img, s, g in rows)
        print(f"  IMG_MIN_SIM={t:.2f}  correct {ok}/{len(rows)}")
