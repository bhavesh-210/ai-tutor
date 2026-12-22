import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import chunker, extract, images, llm, main, rag, store
from app import config as C

PDF = C.ROOT / "samples" / "Sound.pdf"
client = TestClient(main.app)


def upload(data: bytes, name="chapter.pdf"):
    return client.post("/upload", files={"file": (name, data, "application/pdf")})


@pytest.fixture(scope="module")
def topic():
    r = upload(PDF.read_bytes())
    assert r.status_code == 200
    return r.json()["topicId"]


@pytest.fixture(scope="module")
def pages():
    return extract.extract_pages(str(PDF))


# ---- extraction and chunking
def test_table_numbers_survive_cleaning(pages):
    page7 = next(p["text"] for p in pages if p["page"] == 7)
    assert "Air\n346" in page7 and "Helium\n965" in page7


def test_headers_and_repeated_page_are_removed(pages):
    assert not any("Reprint 2025-26" in p["text"] for p in pages)
    assert [p["page"] for p in pages] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14]  # 11 repeats 10


def test_columns_are_read_left_then_right(pages):
    text = pages[4]["text"]
    assert text.index("density of the medium oscillates") < text.index("How the brain interprets")


def test_chunks_are_unique_sized_and_have_pages(pages):
    chunks = chunker.chunk_pages(pages)
    assert len({c["text"] for c in chunks}) == len(chunks)
    assert all(c["pages"] and len(c["text"].split()) <= 280 for c in chunks)
    assert not any(a["text"].endswith(b["text"]) for a, b in zip(chunks, chunks[1:]))  # overlap-only chunk
    assert not any(c["section"].startswith("1.5 km") for c in chunks)


# ---- upload errors
def test_text_file_renamed_to_pdf():
    assert upload(b"hello, I am a text file").status_code == 400


def test_scanned_pdf_is_rejected_and_not_stored():
    doc = pymupdf.open()
    doc.new_page()
    before = list(C.DATA_DIR.iterdir())
    r = upload(doc.tobytes())
    assert r.status_code == 422 and "scanned" in r.json()["detail"]
    assert list(C.DATA_DIR.iterdir()) == before


def test_corrupt_pdf():
    assert upload(b"%PDF-1.7 broken").status_code == 422


def test_oversized_file(monkeypatch):
    monkeypatch.setattr(C, "MAX_PDF_MB", 1)
    assert upload(b"%PDF" + b"0" * 1024 * 1024).status_code == 413


def test_same_pdf_gives_same_topic(topic):
    assert upload(PDF.read_bytes(), "other-name.pdf").json()["topicId"] == topic


def test_sample_chapter_opens_like_an_upload(topic):
    assert "Sound.pdf" in client.get("/samples").json()
    assert client.post("/samples/Sound.pdf").json()["topicId"] == topic


@pytest.mark.parametrize("name", ["missing.pdf", "..%2FREADME.md", "README.md"])
def test_only_listed_samples_open(name):
    assert client.post(f"/samples/{name}").status_code == 404


# ---- chat
def ask(topic_id, question):
    return client.post("/chat", json={"topicId": topic_id, "question": question})


def test_chat_returns_answer_and_sources(topic):
    body = ask(topic, "How is sound produced by vibrating objects?").json()
    assert body["answer"] and len(body["sources"]) == C.TOP_K


@pytest.mark.parametrize("question", ["", "    ", "x" * 5000])
def test_bad_questions(topic, question):
    assert ask(topic, question).status_code == 422


def test_unknown_and_hostile_topic_ids():
    assert ask("0" * 12, "What is sound?").status_code == 404
    assert ask("../../etc", "What is sound?").status_code == 400
    assert client.get("/images/" + "0" * 12).status_code == 404
    assert client.get("/images/bad-id").status_code == 400


def test_low_score_refuses_without_calling_llm(topic, monkeypatch):
    monkeypatch.setattr(C, "MIN_SIM", 2.0)  # nothing can pass
    monkeypatch.setattr(llm, "chat", lambda *a: pytest.fail("the LLM must not be called"))
    body = ask(topic, "Who won the world cup?").json()
    assert body["answer"] == rag.REFUSAL and body["image"] is None and body["sources"] == []


def test_refusal_written_by_the_model_gets_no_image(topic, monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda *a: "I couldn’t find that in this chapter.")
    monkeypatch.setattr(C, "IMG_MIN_SIM", 0.0)
    body = ask(topic, "How is sound produced by a bell?").json()
    assert body["image"] is None and body["debug"]["refused_by"] == "model"


def test_model_down_gives_503(topic, monkeypatch):
    monkeypatch.setattr(C, "FAKE_MODELS", False)
    monkeypatch.setattr(C, "OLLAMA_URL", "http://127.0.0.1:9")
    r = ask(topic, "What is sound?")
    assert r.status_code == 503 and "Ollama" in r.json()["detail"]


def test_topic_survives_restart(topic):
    store._cache.clear()  # what a restart does to memory
    assert ask(topic, "How is sound produced?").status_code == 200


# ---- images
def test_images_endpoint(topic):
    items = client.get(f"/images/{topic}").json()
    assert len(items) == 6
    assert all(client.get(i["url"]).status_code == 200 for i in items)


def test_keyword_bonus_matches_whole_words_only():
    items = [{"title": "Echo", "keywords": ["echo"], "description": "reflected sound"}]
    vectors = images.build_image_index(items)
    zero = vectors * 0  # remove similarity so only the bonus is left
    assert images.score_images("what is echocardiography", "", items, zero)[0] == 0
    assert images.score_images("what is an echo", "", items, zero)[0] == pytest.approx(images.KEYWORD_BONUS)
