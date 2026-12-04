"""Download the PIB page and extract clean text blocks."""
import re
import copy
import requests
from bs4 import BeautifulSoup

from .config import URL


def fetch_html():
    r = requests.get(URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    return r.text


def extract_blocks(html):
    """Return ordered (kind, text) blocks; kind is 'heading' or 'text'."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    blocks, seen = [], set()
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        # list item with a nested list: keep its OWN text, drop the sub-bullets
        # (the sub-bullets are visited separately as their own elements)
        if el.name == "li" and el.find(["ul", "ol"]):
            own = copy.copy(el)
            for sub in own.find_all(["ul", "ol"]):
                sub.decompose()
            text = re.sub(r"\s+", " ", own.get_text(" ", strip=True))
        else:
            text = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
        if len(text) <= 2 or text in seen:
            continue
        seen.add(text)

        words = text.split()
        bold = el.find(["strong", "b"])
        mostly_bold = bold and len(bold.get_text(strip=True)) >= 0.9 * len(text)
        looks_like_title = (
            el.name == "p" and len(words) <= 15
            and not text.endswith((".", ";", ":", ","))
        )
        is_heading = el.name != "li" and (
            el.name.startswith("h") or mostly_bold or looks_like_title
        )
        blocks.append(("heading" if is_heading else "text", text))
    return blocks


def cut_at_references(blocks):
    """Keep only the article body (stop at the 'References' heading)."""
    for i, (kind, text) in enumerate(blocks):
        if kind == "heading" and text.strip().lower() == "references":
            return blocks[:i]
    return blocks
