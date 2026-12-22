"""Watch one question go through the pipeline:
python -m scripts.explain samples/Sound.pdf "What is an echo?"
"""
import sys

from app import images, llm, rag
from app import config as C

if __name__ == "__main__":
    pdf, question = sys.argv[1], sys.argv[2]
    pages, chunks, vectors = rag.index_pdf(pdf)
    print(f"1. INDEX     {pages} pages -> {len(chunks)} chunks -> vectors {vectors.shape}")
    print(f"2. EMBED     question -> {llm.embed_query(question).shape[0]} numbers, first 4: {llm.embed_query(question)[:4].round(3)}")
    print(f"3. RETRIEVE  top {C.TOP_K} by cosine similarity")
    for c, s in rag.retrieve(question, chunks, vectors):
        print(f"     {s:.3f}  {c['id']}  p.{c['pages']}  {c['section']}\n            {c['text'][:110]}...")
    r = rag.answer(question, chunks, vectors)
    print(f"4. GATE      best score {r['top_score']:.3f} vs MIN_SIM {C.MIN_SIM} -> {'refused by ' + r['refused_by'] if r['refused_by'] else 'pass'}")
    print(f"5. ANSWER    {r['answer']}")
    items = images.load_images()
    scores = images.score_images(question, r["answer"], items, images.build_image_index(items))
    print(f"6. IMAGES    cutoff IMG_MIN_SIM {C.IMG_MIN_SIM}")
    for j in scores.argsort()[::-1]:
        print(f"     {scores[j]:.3f}  {items[j]['title']}")
    img = images.pick_image(question, r, items, images.build_image_index(items))
    print(f"   shown: {img['title'] if img else 'no image'}")
