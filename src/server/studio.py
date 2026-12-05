"""API for the Studio page: generate HTML with the model, ask the Critic, score uploads.

Target pages from the dataset are scored with the normal /reset and /step
endpoints (all eight scores). An uploaded screenshot has no source HTML, so
/studio/score gives it an image-only score (CLIP, color, SSIM).
"""
from __future__ import annotations

import base64
import binascii
import io
import logging
import os
import time
from typing import Optional

import httpx
from fastapi import APIRouter, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from pixeltopage.dataset import DIFFICULTIES, load_pages
from pixeltopage.server.environment import image_to_b64, score_screenshot
from pixeltopage.settings import DEFAULT_API_BASE_URL, DEFAULT_MODEL_NAME

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/studio", tags=["studio"])

TRAIN_PAGES = (0, 1, 2)
MAX_MODEL_IMAGE_WIDTH = 1280      # larger screenshots are scaled down before the model sees them
MAX_IMAGE_PIXELS = 4000 * 8000


def _model_settings() -> tuple[str, str, str]:
    """(api_base, model, api_key), read on each request so changes to the environment apply."""
    api_base = os.getenv("API_BASE_URL") or DEFAULT_API_BASE_URL
    model = os.getenv("MODEL_NAME") or DEFAULT_MODEL_NAME
    api_key = os.getenv("HF_TOKEN") or os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or "ollama"
    return api_base, model, api_key


def _decode_image(b64: str) -> Image.Image:
    if "," in b64[:100]:  # accept data URLs
        b64 = b64.split(",", 1)[1]
    try:
        image = Image.open(io.BytesIO(base64.b64decode(b64, validate=False)))
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise HTTPException(413, "Image is too large. Use a screenshot under 4000 x 8000 pixels.")
        return image.convert("RGB")
    except (binascii.Error, UnidentifiedImageError, OSError) as exc:
        raise HTTPException(422, f"Not a valid PNG or JPEG image: {exc}") from exc


def _for_model(image: Image.Image) -> str:
    return image_to_b64(image, width=MAX_MODEL_IMAGE_WIDTH)


def _call_model(fn, *args, **kwargs):
    """Run an agent call and turn connection problems into clear messages."""
    from openai import APIConnectionError, APIStatusError, NotFoundError, OpenAI

    api_base, model, api_key = _model_settings()
    client = OpenAI(api_key=api_key, base_url=api_base, timeout=600, max_retries=0)
    try:
        return fn(client, model, *args, **kwargs)
    except APIConnectionError as exc:
        raise HTTPException(503, f"Cannot reach the model server at {api_base}. Is Ollama running?") from exc
    except NotFoundError as exc:
        raise HTTPException(
            503, f"Model '{model}' not found. Run: ollama create {model} -f ollama\\Modelfile"
        ) from exc
    except APIStatusError as exc:
        raise HTTPException(502, f"The model server returned an error: {exc.message}") from exc


class GenerateRequest(BaseModel):
    screenshot_b64: str
    previous_html: Optional[str] = None
    feedback: Optional[str] = None
    max_tokens: int = Field(default=4096, ge=256, le=8192)


class GenerateResponse(BaseModel):
    html: str
    seconds: float


class CritiqueRequest(BaseModel):
    screenshot_b64: str
    render_b64: str


class CritiqueResponse(BaseModel):
    feedback: str
    seconds: float


class ScoreRequest(BaseModel):
    screenshot_b64: str
    html: str


class ScoreResponse(BaseModel):
    reward: float
    rewards: dict
    render_b64: str


@router.get("/config")
def config() -> dict:
    """Which model the Studio uses, and whether it is ready."""
    api_base, model, api_key = _model_settings()
    try:
        resp = httpx.get(f"{api_base.rstrip('/')}/models", timeout=3,
                         headers={"Authorization": f"Bearer {api_key}"})
        resp.raise_for_status()
        names = {m.get("id", "") for m in resp.json().get("data", [])}
    except Exception:
        return {"model": model, "api_base": api_base, "ready": False,
                "message": f"Cannot reach {api_base}. Start Ollama to generate HTML. Scoring still works."}
    if model in names or f"{model}:latest" in names:
        return {"model": model, "api_base": api_base, "ready": True, "message": "Ready"}
    return {"model": model, "api_base": api_base, "ready": False,
            "message": f"Model '{model}' is not installed. Run: ollama create {model} -f ollama\\Modelfile"}


@router.get("/pages")
def pages() -> list[dict]:
    """The 15 target pages with their HTML and thumbnails from docs/images."""
    out = []
    for d_index, difficulty in enumerate(DIFFICULTIES):
        for index, page in enumerate(load_pages(difficulty)):
            case_id = d_index * 5 + index
            out.append({
                "difficulty": difficulty,
                "index": index,
                "source": page["source"],
                "split": "train" if index in TRAIN_PAGES else "test",
                "thumbnail": f"/files/images/tests/{case_id}/reference.png",
                "html": page["solution"],
            })
    return out


@router.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    """Ask the Developer for HTML (a new page, or a revision of previous_html)."""
    from pixeltopage.agents import generate_html

    screenshot = _for_model(_decode_image(req.screenshot_b64))
    start = time.time()
    html = _call_model(generate_html, screenshot, req.previous_html, req.feedback, req.max_tokens)
    return GenerateResponse(html=html, seconds=round(time.time() - start, 1))


@router.post("/critique", response_model=CritiqueResponse)
def critique(req: CritiqueRequest) -> CritiqueResponse:
    """Ask the Critic what differs most between the screenshot and the render."""
    from pixeltopage.agents import describe_differences

    screenshot = _for_model(_decode_image(req.screenshot_b64))
    render = _for_model(_decode_image(req.render_b64))
    start = time.time()
    feedback = _call_model(describe_differences, screenshot, render)
    return CritiqueResponse(feedback=feedback.strip(), seconds=round(time.time() - start, 1))


@router.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    """Image-only score of HTML against an uploaded screenshot."""
    rewards, render = score_screenshot(req.html, _decode_image(req.screenshot_b64))
    return ScoreResponse(reward=rewards["total"], rewards=rewards, render_b64=image_to_b64(render))
