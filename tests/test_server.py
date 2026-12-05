"""Tests for the server, the Studio API and the environment behaviour around it.

They render pages with Chromium and load CLIP, so the first run takes a minute.
No model server is needed: the model calls are only tested for their error messages.
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from pixeltopage.dataset import load_pages
from pixeltopage.models import Action
from pixeltopage.server import environment
from pixeltopage.server.app import app
from pixeltopage.server.environment import PixelToPageEnvironment, image_to_b64, score_html
from pixeltopage.server.rewards.text_block_rewards import _extract_text_blocks, _get_text_blocks
from pixeltopage.server.rewards.visual_rewards import _render_html

ROOT = Path(__file__).resolve().parent.parent
BLANK_HTML = "<!DOCTYPE html><html><head></head><body></body></html>"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _size(b64: str) -> tuple[int, int]:
    return Image.open(io.BytesIO(base64.b64decode(b64))).size


# ── Dataset ───────────────────────────────────────────────────────────────

def test_mixed_serves_all_fifteen_pages():
    pages = load_pages("mixed")
    assert len(pages) == 15
    assert [p["source"] for p in pages[:6]] == ["easy/0", "easy/1", "easy/2", "easy/3", "easy/4", "medium/0"]
    assert pages[14]["source"] == "hard/4"


def test_each_difficulty_has_five_pages():
    for difficulty in ("easy", "medium", "hard"):
        assert len(load_pages(difficulty)) == 5


# ── Environment ───────────────────────────────────────────────────────────

def test_steps_after_the_episode_ends_are_rejected():
    env = PixelToPageEnvironment()
    obs = env.reset(difficulty="easy", max_steps=1, sample_index=0)
    first = env.step(Action(html=BLANK_HTML, session_id=obs.session_id))
    assert first.done
    with pytest.raises(RuntimeError, match="Episode is over"):
        env.step(Action(html=BLANK_HTML, session_id=obs.session_id))


def test_render_keeps_the_page_proportions():
    """medium/0 is taller than 480 px; the render must not be squeezed to 640 x 480."""
    env = PixelToPageEnvironment()
    page = load_pages("medium")[0]
    obs = env.reset(difficulty="medium", sample_index=0)
    target = _size(obs.screenshot_b64)
    assert target[1] > 480
    result = env.step(Action(html=page["solution"], session_id=obs.session_id))
    assert _size(result.render_full) == target
    low_w, low_h = _size(result.render_low)
    assert low_w == 320 and abs(low_h / low_w - target[1] / target[0]) < 0.01


def test_oldest_sessions_are_dropped(monkeypatch):
    monkeypatch.setattr(environment, "MAX_SESSIONS", 2)
    env = PixelToPageEnvironment()
    first = env.reset(difficulty="easy", sample_index=0)
    env.reset(difficulty="easy", sample_index=0)
    env.reset(difficulty="easy", sample_index=0)
    with pytest.raises(RuntimeError, match="No active session"):
        env.step(Action(html=BLANK_HTML, session_id=first.session_id))


def test_environment_agrees_with_the_published_test_scores():
    """The environment and the test suite score the exact copy of easy/0 the same way."""
    cases = json.loads((ROOT / "docs" / "data.json").read_text(encoding="utf-8"))
    published = next(v for v in cases[0]["variants"] if v["name"] == "perfect")["rewards"]["total"]
    page = load_pages("easy")[0]["solution"]
    ref = _render_html(page)
    rewards, _ = score_html(page, ref, page)
    assert rewards["total"] == pytest.approx(published, abs=0.01)


def test_text_block_cache_returns_the_same_blocks():
    html = load_pages("easy")[1]["solution"]
    assert _get_text_blocks(html) == _extract_text_blocks(html, 640, 480)
    assert _get_text_blocks(html) is _get_text_blocks(html)


# ── HTTP API ──────────────────────────────────────────────────────────────

def test_reset_step_over_http(client):
    obs = client.post("/reset", params={"difficulty": "hard", "sample_index": 3, "max_steps": 2}).json()
    assert obs["metadata"]["source"] == "hard/3"
    step = client.post("/step", json={"html": BLANK_HTML, "session_id": obs["session_id"]}).json()
    assert step["reward"] == 0.0 and not step["done"]
    step = client.post("/step", json={"html": BLANK_HTML, "session_id": obs["session_id"]}).json()
    assert step["done"]
    over = client.post("/step", json={"html": BLANK_HTML, "session_id": obs["session_id"]})
    assert over.status_code == 400


def test_invalid_requests_are_rejected(client):
    assert client.post("/reset", params={"difficulty": "extreme"}).status_code == 422
    assert client.post("/reset", params={"max_steps": 0}).status_code == 422
    assert client.post("/step", json={"html": "x", "session_id": "missing"}).status_code == 400


# ── Studio API ────────────────────────────────────────────────────────────

def test_studio_pages(client):
    pages = client.get("/studio/pages").json()
    assert len(pages) == 15
    assert {p["split"] for p in pages if p["index"] <= 2} == {"train"}
    assert {p["split"] for p in pages if p["index"] >= 3} == {"test"}
    assert all(p["html"].lstrip().lower().startswith("<!doctype html") for p in pages)
    assert client.get(pages[0]["thumbnail"]).status_code == 200


def test_studio_scores_an_uploaded_screenshot(client):
    page = load_pages("easy")[0]["solution"]
    screenshot = image_to_b64(_render_html(page))
    good = client.post("/studio/score", json={"screenshot_b64": screenshot, "html": page}).json()
    assert set(good["rewards"]) == {"clip", "color", "ssim", "total"}
    assert good["reward"] > 0.95
    blank = client.post("/studio/score", json={"screenshot_b64": screenshot, "html": BLANK_HTML}).json()
    assert blank["reward"] == 0.0


def test_studio_accepts_data_urls_and_rejects_bad_images(client):
    page = load_pages("easy")[0]["solution"]
    data_url = "data:image/png;base64," + image_to_b64(_render_html(page))
    assert client.post("/studio/score", json={"screenshot_b64": data_url, "html": page}).status_code == 200
    bad = client.post("/studio/score", json={"screenshot_b64": "bm90IGFuIGltYWdl", "html": page})
    assert bad.status_code == 422


def test_studio_explains_a_missing_model_server(client, monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9/v1")
    config = client.get("/studio/config").json()
    assert config["ready"] is False and "Cannot reach" in config["message"]
    screenshot = image_to_b64(Image.new("RGB", (64, 64), "white"))
    resp = client.post("/studio/generate", json={"screenshot_b64": screenshot})
    assert resp.status_code == 503
    assert "Is Ollama running" in resp.json()["detail"]


# ── Agent loop ────────────────────────────────────────────────────────────

class _FakeLLM:
    """Stands in for the OpenAI client: the Developer gets HTML, the Critic plain text."""

    def __init__(self, *args, **kwargs):
        self.prompts: list[str] = []
        self.chat = self
        self.completions = self

    def create(self, model, messages, **kwargs):
        from types import SimpleNamespace
        system = messages[0]["content"]
        user_text = " ".join(part.get("text", "") for part in messages[1]["content"] if isinstance(part, dict))
        self.prompts.append(user_text)
        if "code reviewer" in system:
            text = "The heading should be larger and the button should be blue."  # no fix-list items
        else:
            text = f"<!DOCTYPE html><html><body><h1>Sign In {len(self.prompts)}</h1></body></html>"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def test_critic_text_without_fix_list_does_not_end_the_episode(client, monkeypatch):
    from pixeltopage import agents

    fake = _FakeLLM()
    monkeypatch.setattr(agents, "OpenAI", lambda *a, **k: fake)
    obs = client.post("/reset", params={"difficulty": "easy", "sample_index": 0, "max_steps": 2}).json()
    config = agents.AgentConfig(api_key="x", api_base="http://unused", model="fake", max_steps=2)
    steps = agents.run_episode(client, config, obs["session_id"], obs["screenshot_b64"])
    assert len(steps) == 2
    # The second Developer call revises the page and sees the Critic's notes
    assert "Your previous HTML" in fake.prompts[2] and "button should be blue" in fake.prompts[2]


# ── Web UI ────────────────────────────────────────────────────────────────

def test_ui_and_its_files_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "PixelToPage" in page.text
    for path in ("/static/app.js", "/static/style.css", "/static/favicon.svg",
                 "/files/data.json", "/files/charts/base_vs_trained.png",
                 "/results/eval_base_vs_trained.json", "/results/reward_log.csv"):
        assert client.get(path).status_code == 200, path
    assert client.get("/demo/", follow_redirects=False).headers["location"] == "/"
