"""External web plagiarism check (Moss/JPlag style). Stub: returns no hits."""
from __future__ import annotations

from app.report.model import WebHit


def check_text(text: str) -> list[WebHit]:
    return []
