"""The target pages: data/<difficulty>/*.html, 5 per difficulty.

Pages 0, 1 and 2 of each difficulty are used for training, pages 3 and 4 only
for evaluation. "mixed" serves all 15 pages in the order easy, medium, hard.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DIFFICULTIES = ("easy", "medium", "hard")


@lru_cache(maxsize=None)
def _load(difficulty: str) -> tuple[dict, ...]:
    files = sorted((DATA_DIR / difficulty).glob("*.html"))
    if not files:
        raise FileNotFoundError(f"No pages found in {DATA_DIR / difficulty}")
    return tuple({"solution": f.read_text(encoding="utf-8"), "source": f"{difficulty}/{f.stem}"}
                 for f in files)


def load_pages(difficulty: Optional[str] = None) -> list[dict]:
    """Pages for one difficulty, or all of them for None / "mixed".

    Each page is a dict with "solution" (the HTML) and "source" (e.g. "easy/0").
    """
    if difficulty in DIFFICULTIES:
        return list(_load(difficulty))
    return [page for d in DIFFICULTIES for page in _load(d)]
