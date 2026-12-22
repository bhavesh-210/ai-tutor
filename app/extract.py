"""PDF -> clean text, page by page, in human reading order."""
import re

import pymupdf

# Lines that are page furniture: running headers, footers, page numbers, and the broken pieces
# of the decorative 'Question' heading (extracted as a big 'Q' plus 'uestion').
NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|C hapter|Q|uestions?|\d{1,3})$", re.I)


def _clean_block(text: str) -> list[str]:
    """Clean one text block. Returns [] if the whole block is page furniture.

    Judge the BLOCK, not the line: '346' alone looks like a page number, but in
    Table 11.1 it is the speed of sound in air. Filtering line by line deleted it.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if all(NOISE.match(ln) for ln in lines):
        return []
    out = []
    for ln in lines:
        if not out or ln != out[-1]:  # bold text is printed several times on top of itself
            out.append(ln)
    return out


def extract_pages(pdf_path: str) -> list[dict]:
    """Return [{"page": 1, "text": "..."}]. Raises ValueError if there is nothing to read."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Not a valid PDF: {e}")

    pages, seen = [], set()
    with doc:
        if doc.needs_pass:
            raise ValueError("This PDF is password protected.")
        for number, page in enumerate(doc, start=1):
            middle = page.rect.width / 2
            # block = (x0, y0, x1, y1, text, block_no, type); type 0 is text
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            # Two columns: read all of the left one top to bottom, then the right one.
            blocks.sort(key=lambda b: (b[0] >= middle - 20, round(b[1]), b[0]))
            lines = []
            for b in blocks:
                for ln in _clean_block(b[4]):
                    if not lines or ln != lines[-1]:
                        lines.append(ln)
            text = "\n".join(lines)
            # Sound.pdf contains the same page twice (PDF pages 10 and 11). Indexing both would
            # let two identical chunks take two of our four retrieval slots.
            if text and text not in seen:
                seen.add(text)
                pages.append({"page": number, "text": text})

    if sum(len(p["text"]) for p in pages) < 200:
        raise ValueError("No extractable text (is this a scanned PDF?). OCR is not supported.")
    return pages
