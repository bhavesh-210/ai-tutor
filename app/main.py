"""API endpoints."""
import hashlib
import os
import tempfile

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import config as C
from . import images, llm, rag, store

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory=C.ROOT / "static"), name="static")

IMAGES = images.load_images()
_image_vectors = None


def image_vectors():
    # made on first use, so the server starts even if Ollama is off
    global _image_vectors
    if _image_vectors is None:
        _image_vectors = images.build_image_index(IMAGES)
    return _image_vectors


@app.exception_handler(llm.ModelUnavailable)
def model_unavailable(_: Request, e: llm.ModelUnavailable):
    return JSONResponse({"detail": str(e)}, status_code=503)


def get_topic(topic_id: str) -> dict:
    try:
        topic = store.load(topic_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if topic is None:
        raise HTTPException(404, "Unknown topicId. Upload a PDF first.")
    return topic


@app.get("/")
def home():
    return FileResponse(C.ROOT / "static" / "index.html")


# plain def, because embedding is slow and FastAPI runs plain functions in a thread
@app.post("/upload")
def upload(file: UploadFile = File(...)):
    limit = C.MAX_PDF_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"The PDF is larger than {C.MAX_PDF_MB} MB.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "This file is not a real PDF.")

    # same file and same settings give the same id, so a second upload is instant
    settings = f"{C.EMBED_MODEL}|{C.CHUNK_WORDS}|{C.OVERLAP_WORDS}|{C.FAKE_MODELS}".encode()
    topic_id = hashlib.sha256(data + settings).hexdigest()[:12]
    topic = store.load(topic_id)
    if topic is None:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as t:
            t.write(data)
        try:
            pages, chunks, vectors = rag.index_pdf(t.name)
        except ValueError as e:  # scanned, corrupt or password protected
            raise HTTPException(422, str(e))
        finally:
            os.unlink(t.name)
        store.save(topic_id, chunks, vectors, pages)
        topic = store.load(topic_id)
    return {"topicId": topic_id, "pages": topic["pages"], "chunks": len(topic["chunks"])}


class ChatIn(BaseModel):
    topicId: str
    question: str = Field(max_length=500)

    @field_validator("question")
    @classmethod
    def not_blank(cls, q: str) -> str:
        q = q.strip()
        if len(q) < 2:
            raise ValueError("Type a question first.")
        return q


@app.post("/chat")
def chat(body: ChatIn):
    topic = get_topic(body.topicId)
    result = rag.answer(body.question, topic["chunks"], topic["vectors"])
    image = images.pick_image(body.question, result, IMAGES, image_vectors()) if result["grounded"] else None
    return {
        "answer": result["answer"],
        "image": image,
        "sources": result["sources"],
        "debug": {"top_score": round(result["top_score"], 3), "refused_by": result.get("refused_by")},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    get_topic(topic_id)  # 400 or 404 if the id is bad
    return IMAGES
