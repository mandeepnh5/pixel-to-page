"""Generate docs/data.json and docs/images/ for the demo page.

Uses the same scoring as tests/test_rewards.py, so both always agree.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from pixeltopage.settings import configure_console
from test_rewards import TESTS_DIR, VARIANTS, _ensure_renders, score_test_case


def main() -> None:
    configure_console()
    docs = ROOT / "docs"
    cases = []
    for case_id in range(15):
        if not _ensure_renders(case_id):
            sys.exit(f"Could not render case {case_id}. Run scripts\\setup.ps1 first.")
        scores = score_test_case(case_id)
        case_dir = TESTS_DIR / str(case_id)
        renders = case_dir / "renders"
        images = docs / "images" / "tests" / str(case_id)
        images.mkdir(parents=True, exist_ok=True)
        shutil.copy(renders / "reference.png", images / "reference.png")

        variants = []
        for name in VARIANTS:
            shutil.copy(renders / f"{name}.png", images / f"{name}.png")
            variants.append({
                "name": name,
                "rewards": {k: round(v, 4) for k, v in scores[name].items()},
                "image": f"images/tests/{case_id}/{name}.png",
                "html": (case_dir / "variants" / f"{name}.html").read_text(encoding="utf-8"),
            })
        variants.sort(key=lambda v: v["rewards"]["total"], reverse=True)

        meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
        cases.append({
            "id": case_id,
            "difficulty": meta["difficulty"],
            "source": meta["source"],
            "reference_image": f"images/tests/{case_id}/reference.png",
            "reference_html": (case_dir / "reference.html").read_text(encoding="utf-8"),
            "variants": variants,
        })
        print(f"case {case_id}: " + "  ".join(f"{v['name']}={v['rewards']['total']:.2f}" for v in variants))

    out = docs / "data.json"
    out.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
