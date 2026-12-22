"""Pages -> overlapping chunks that end at sentence boundaries and remember page + section."""
import re

SENTENCE_END = re.compile(r"(?<=[.!?])(?<!Fig\.)\s+(?=[A-Z0-9(•])")  # 'Fig. 11.6' is not a sentence end
# '11.2 Propagation of Sound' or '11.3.1 ECHO'. Needs a 2-digit chapter and no closing '?' or '.',
# otherwise a wrapped line such as '1.5 km?' is mistaken for a section title.
HEADING = re.compile(r"^(?:\d{2}\.\d(?:\.\d)?\s+[A-Za-z].{2,80}(?<![?.])|What you have learnt|Exercises)$", re.I)


def _n_words(s: str) -> int:
    return len(s.split())


def _join(lines: list[str]) -> str:
    """Undo hard line wraps. 'well-' + 'defined' joins without a space."""
    return re.sub(r"(?<=[a-z])- (?=[a-z])", "-", " ".join(lines))


def _units(page_text: str):
    """Yield ('heading', text) and ('para', text) in order."""
    para, lines, i = [], page_text.split("\n"), 0
    while i < len(lines):
        if HEADING.match(lines[i]):
            if para:
                yield "para", _join(para)
                para = []
            title = lines[i]
            # capital-letter titles wrap: '11.2.2 CHARACTERISTICS OF A SOUND' + 'WAVE'
            while i + 1 < len(lines) and title.isupper() and lines[i + 1].isupper() and len(lines[i + 1]) > 3:
                i += 1
                title += " " + lines[i]
            yield "heading", title
        else:
            para.append(lines[i])
        i += 1
    if para:
        yield "para", _join(para)


def _sentences(text: str, limit: int):
    for s in SENTENCE_END.split(text):
        words = s.split()
        # tables and bullet lists have no full stops: cut them by length so no chunk is huge
        for i in range(0, len(words), limit):
            yield " ".join(words[i : i + limit])


def chunk_pages(pages: list[dict], target_words: int = 140, overlap_words: int = 30) -> list[dict]:
    chunks: list[dict] = []
    section = "Introduction"
    buf: list[tuple[str, int]] = []  # (sentence, page). Page travels with its sentence.
    fresh = False  # does buf hold anything that is not already in the previous chunk?

    def flush():
        nonlocal buf, fresh
        text = " ".join(s for s, _ in buf)
        if fresh and _n_words(text) >= 15:
            chunks.append({
                "id": f"c{len(chunks):03d}",
                "text": text,
                "pages": sorted({p for _, p in buf}),
                "section": section,
            })
        # keep the last sentences, so an idea cut by the boundary is whole in the next chunk
        tail, n = [], 0
        for s, p in reversed(buf):
            if n >= overlap_words or n + _n_words(s) > target_words // 2:
                break
            tail.insert(0, (s, p))
            n += _n_words(s)
        buf, fresh = tail, False

    for page in pages:
        for kind, text in _units(page["text"]):
            if kind == "heading":
                flush()
                buf = []  # new topic: no overlap across sections
                section = text
                continue
            for s in _sentences(text, target_words):
                buf.append((s, page["page"]))
                fresh = True
                if sum(_n_words(x) for x, _ in buf) >= target_words:
                    flush()
    flush()
    return chunks
