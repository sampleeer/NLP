import re
from typing import Any


URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_RE = re.compile(r"&[a-z]+;")
MENTION_RE = re.compile(r"@\w+")
SPACE_RE = re.compile(r"\s+")


def is_missing(value: Any) -> bool:
    return value is None or value != value or str(value).strip() == ""


def clean_text(text: str) -> str:
    text = str(text)
    text = URL_RE.sub(" URL ", text)
    text = MENTION_RE.sub(" USER ", text)
    text = HTML_RE.sub(" ", text)
    text = text.replace("#", " ")
    text = SPACE_RE.sub(" ", text)
    return text.strip()


def build_text(row: dict, use_keyword: bool = True, use_location: bool = False) -> str:
    pieces = []
    if use_keyword and not is_missing(row.get("keyword")):
        pieces.append(f"keyword: {row['keyword']}")
    if use_location and not is_missing(row.get("location")):
        pieces.append(f"location: {row['location']}")
    pieces.append(str(row.get("text", "")))
    return clean_text(" ".join(pieces))
