"""FastAPI server: the environment API, the Studio API and the web UI.

Environment:
  POST /reset          start an episode (?difficulty=easy|medium|hard|mixed, max_steps, sample_index)
  POST /step           score HTML for a session
  POST /render         render HTML without scoring
  GET  /state          details of the latest session
  POST /reset_dataset  start every difficulty from its first page again
  DELETE /close        end of a client session (no-op)
  GET  /health         liveness check

Studio (see studio.py): /studio/config, /studio/pages, /studio/generate,
/studio/critique, /studio/score.

Web UI: / (files in ui/), with charts and test images served from docs/ at /files.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from pixeltopage.models import Action, Observation, RenderRequest, RenderResponse, State
from pixeltopage.server.environment import (
    DEFAULT_FULL_RES, DEFAULT_LOW_RES, DEFAULT_MAX_STEPS, REWARD_WEIGHTS, PixelToPageEnvironment,
)
from pixeltopage.server.studio import router as studio_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent.parent
UI_DIR = ROOT / "ui"
DOCS_DIR = ROOT / "docs"
RESULTS_DIR = ROOT / "results"
REPO_URL = "https://github.com/mandeepnh5/pixel-to-page"

app = FastAPI(
    title="PixelToPage",
    description="Screenshot-to-HTML environment with a multi-step reward, agents and a web UI.",
    version="1.0.0",
)
app.include_router(studio_router)


def _parse_res(env_var: str, default: tuple) -> tuple:
    val = os.environ.get(env_var, "")
    if val:
        try:
            w, h = val.lower().split("x")
            return (int(w), int(h))
        except ValueError:
            logger.warning("Invalid %s=%r, using default %s", env_var, val, default)
    return default


_env = PixelToPageEnvironment(
    max_steps=int(os.environ.get("MAX_STEPS", DEFAULT_MAX_STEPS)),
    low_res=_parse_res("LOW_RES", DEFAULT_LOW_RES),
    full_res=_parse_res("FULL_RES", DEFAULT_FULL_RES),
)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(UI_DIR / "index.html")


@app.get("/demo/", include_in_schema=False)
@app.get("/demo", include_in_schema=False)
def old_demo_link():
    return RedirectResponse(url="/", status_code=302)


@app.get("/api")
def api_info():
    return {
        "name": "PixelToPage",
        "endpoints": {
            "POST /reset?difficulty=easy|medium|hard|mixed": "Start an episode",
            "POST /step": "Score HTML, returns the reward and renders",
            "POST /render": "Render HTML without scoring",
            "GET /state": "Details of the latest session",
            "GET /health": "Liveness check",
        },
        "reward_weights": REWARD_WEIGHTS,
        "links": {"github": REPO_URL, "docs": "/docs"},
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reset", response_model=Observation)
def reset(
    difficulty: str = Query(default="mixed", description="easy | medium | hard | mixed"),
    max_steps: Optional[int] = Query(default=None, ge=1, le=100, description="Steps in this episode"),
    sample_index: Optional[int] = Query(default=None, ge=0, description="Use this page instead of the next one"),
) -> Observation:
    """Start an episode. Returns session_id and the target screenshot."""
    if difficulty not in ("easy", "medium", "hard", "mixed"):
        raise HTTPException(status_code=422, detail=f"Invalid difficulty: {difficulty!r}")
    try:
        obs = _env.reset(difficulty=difficulty, max_steps=max_steps, sample_index=sample_index)
    except Exception as exc:
        logger.exception("reset() failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    logger.info("Session %s started: %s", obs.session_id, obs.metadata.get("source"))
    return obs


@app.post("/step", response_model=Observation)
def step(action: Action) -> Observation:
    """Score HTML. Returns the reward, render_low, render_full and done."""
    try:
        obs = _env.step(action)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("step() failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    logger.info("Session %s step %s/%s: reward=%.4f done=%s", obs.session_id,
                obs.metadata.get("step_count"), obs.metadata.get("max_steps"), obs.reward, obs.done)
    return obs


@app.post("/render", response_model=RenderResponse)
def render(request: RenderRequest) -> RenderResponse:
    """Render HTML to images without scoring."""
    try:
        return _env.render(request)
    except Exception as exc:
        logger.exception("render() failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/state", response_model=State)
def state() -> State:
    """Details of the most recently created session."""
    return _env.state


@app.post("/reset_dataset")
def reset_dataset() -> dict:
    """Start every difficulty from its first page again (used by benchmark.py)."""
    _env.reset_page_order()
    return {"status": "ok"}


@app.delete("/close", status_code=204)
def close() -> None:
    """End of a client session. Sessions are kept until the server drops old ones."""


if UI_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=UI_DIR), name="ui")
if DOCS_DIR.is_dir():
    app.mount("/files", StaticFiles(directory=DOCS_DIR), name="files")
if RESULTS_DIR.is_dir():
    app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")


def main() -> None:
    import uvicorn
    uvicorn.run("pixeltopage.server.app:app", host="127.0.0.1", port=int(os.environ.get("PORT", 7860)))


if __name__ == "__main__":
    main()
