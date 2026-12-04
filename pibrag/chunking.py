"""Group blocks into sections, then pack sections into 200-500 word chunks."""
import re

from .config import MIN_WORDS, MAX_WORDS


def wc(text):
    return len(text.split())


def build_sections(blocks):
    """Group text blocks under their nearest heading."""
    sections, title, paras = [], "Introduction", []
    for kind, text in blocks[1:]:  # blocks[0] is the page title
        # statistic lines mistaken for headings -> treat as normal text
        if kind == "heading" and re.search(r"\b(crore|lakh)\b", text, re.I):
            kind = "text"
        if kind == "heading":
            if paras:
                sections.append({"title": title, "paras": paras})
            title, paras = text, []
        else:
            paras.append(text)
    if paras:
        sections.append({"title": title, "paras": paras})
    return sections


def make_chunks(sections):
    chunks, cur_titles, cur_paras = [], [], []

    def flush():
        nonlocal cur_titles, cur_paras
        if cur_paras:
            chunks.append({
                "title": " | ".join(cur_titles),
                "text": "\n".join(cur_paras),
            })
        cur_titles, cur_paras = [], []

    for sec in sections:
        # new section: close the current chunk if it is already big enough
        if sum(wc(p) for p in cur_paras) >= MIN_WORDS:
            flush()
        if sec["title"] not in cur_titles:
            cur_titles.append(sec["title"])
        for p in sec["paras"]:
            if sum(wc(x) for x in cur_paras) + wc(p) > MAX_WORDS:
                flush()
                cur_titles = [sec["title"]]
            cur_paras.append(p)
    flush()

    # merge a very short last chunk into the previous one
      # merge an undersized last chunk into the previous one if it still fits
    if len(chunks) > 1 and wc(chunks[-1]["text"]) < MIN_WORDS \
            and wc(chunks[-2]["text"]) + wc(chunks[-1]["text"]) <= MAX_WORDS:
        last = chunks.pop()
        chunks[-1]["text"] += "\n" + last["text"]
        chunks[-1]["title"] += " | " + last["title"]

    for i, c in enumerate(chunks):
        c["id"] = i
        c["words"] = wc(c["text"])
    return chunks
