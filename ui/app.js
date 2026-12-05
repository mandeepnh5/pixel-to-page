"use strict";

// ── Constants ──────────────────────────────────────────────────────────

const SCORES = [
  { key: "text_block", label: "Text blocks", weight: 3.0 },
  { key: "clip", label: "Visual similarity (CLIP)", weight: 2.5 },
  { key: "color", label: "Color", weight: 1.5 },
  { key: "ssim", label: "Pixel structure (SSIM)", weight: 1.5 },
  { key: "position", label: "Text position", weight: 1.0 },
  { key: "format", label: "Format", weight: 0.5 },
  { key: "validity", label: "Valid HTML", weight: 0.5 },
  { key: "structural", label: "Tag structure", weight: 0.5 },
];
const VISUAL_KEYS = new Set(["clip", "color", "ssim"]);

const VERSIONS = ["perfect", "minor_diff", "bad_colors", "half_styled", "no_layout", "no_style", "blank"];
const VERSION_NAMES = {
  perfect: "Exact copy",
  minor_diff: "Small changes",
  bad_colors: "Wrong colors",
  half_styled: "Half the styles",
  no_layout: "No layout",
  no_style: "No styles",
  blank: "Blank page",
};
// The expected order, set by hand (same values as tests/test_rewards.py).
const EXPECTED = { perfect: 0.95, minor_diff: 0.88, bad_colors: 0.68, half_styled: 0.60, no_layout: 0.50, no_style: 0.38, blank: 0.0 };

const MAX_UPLOAD_WIDTH = 1600;
const SESSION_STEPS = 100;

// ── Small helpers ──────────────────────────────────────────────────────

const $ = (id) => document.getElementById(id);
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const fmt = (v, digits = 3) => (typeof v === "number" && isFinite(v) ? v.toFixed(digits) : "–");
const png = (b64) => `data:image/png;base64,${b64}`;

/** Create an element. Strings become text nodes, so no text is parsed as HTML. */
function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style") Object.assign(node.style, value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "dataset") Object.assign(node.dataset, value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

async function api(path, { method = "GET", body, query } = {}) {
  const url = new URL(path, location.origin);
  for (const [k, v] of Object.entries(query || {})) url.searchParams.set(k, v);
  const res = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch { /* not JSON */ }
    const error = new Error(detail || `Request failed (${res.status})`);
    error.status = res.status;
    throw error;
  }
  return res.json();
}

let toastTimer = null;
function toast(message, isError = false) {
  $("toast-text").textContent = message;
  $("toast").classList.toggle("error", isError);
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("toast").hidden = true), isError ? 12000 : 3000);
}
$("toast-close").addEventListener("click", () => ($("toast").hidden = true));

function ranks(values) {
  const order = values.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
  const out = new Array(values.length);
  for (let i = 0; i < order.length;) {
    let j = i;
    while (j + 1 < order.length && order[j + 1][0] === order[i][0]) j++;
    for (let k = i; k <= j; k++) out[order[k][1]] = (i + j) / 2 + 1;  // ties share the mean rank
    i = j + 1;
  }
  return out;
}

/** Spearman correlation with average ranks for ties (same as scipy.stats.spearmanr). */
function spearman(x, y) {
  const rx = ranks(x), ry = ranks(y);
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const mx = mean(rx), my = mean(ry);
  let cov = 0, vx = 0, vy = 0;
  for (let i = 0; i < rx.length; i++) {
    cov += (rx[i] - mx) * (ry[i] - my);
    vx += (rx[i] - mx) ** 2;
    vy += (ry[i] - my) ** 2;
  }
  return vx && vy ? cov / Math.sqrt(vx * vy) : 0;
}

/** Bar rows for a set of scores: name, bar, value and weight. */
function scoreBars(rewards, keys) {
  const rows = SCORES.filter((s) => keys.has(s.key) && rewards[s.key] !== undefined);
  const grid = h("div", { class: "bars" });
  for (const s of rows) {
    const value = Math.max(0, Math.min(1, rewards[s.key]));
    const fill = h("div", { class: "fill" });
    grid.append(
      h("span", { class: "name" }, s.label),
      h("div", { class: "track", role: "img", "aria-label": `${s.label}: ${fmt(value, 2)}` }, fill),
      h("span", { class: "value" }, fmt(value, 2)),
      h("span", { class: "weight", title: "Weight in the total" }, `×${s.weight.toFixed(1)}`),
    );
    requestAnimationFrame(() => (fill.style.width = `${value * 100}%`));
  }
  return grid;
}

// ── Views ──────────────────────────────────────────────────────────────

const loaded = { explorer: false, results: false };

function showView(name) {
  if (!["studio", "explorer", "results"].includes(name)) name = "studio";
  for (const tab of document.querySelectorAll(".view-tab")) tab.classList.toggle("active", tab.dataset.view === name);
  for (const view of ["studio", "explorer", "results"]) $(`view-${view}`).hidden = view !== name;
  if (location.hash !== `#${name}`) history.replaceState(null, "", `#${name}`);
  if (name === "explorer" && !loaded.explorer) { loaded.explorer = true; loadExplorer(); }
  if (name === "results" && !loaded.results) { loaded.results = true; loadResults(); }
}
document.querySelector(".views").addEventListener("click", (e) => {
  const tab = e.target.closest(".view-tab");
  if (tab) showView(tab.dataset.view);
});
window.addEventListener("hashchange", () => showView(location.hash.slice(1)));

// ── Model status ───────────────────────────────────────────────────────

const studio = {
  modelReady: false,
  modelMessage: "",
  pages: [],
  difficulty: "easy",
  source: "sample",
  targets: { sample: null, upload: null },
  running: false,
  stopRequested: false,
  busy: false,          // scoring an edit
  compareMode: "side",
  selectToken: 0,
};

async function checkModel() {
  const box = $("model-status");
  try {
    const cfg = await api("/studio/config");
    studio.modelReady = cfg.ready;
    studio.modelMessage = cfg.message;
    $("model-status-text").textContent = cfg.ready ? `${cfg.model} ready` : (cfg.message.startsWith("Model") ? "Model not installed" : "Ollama not running");
    box.title = `${cfg.message}\n${cfg.api_base}`;
    box.className = `model-status ${cfg.ready ? "ready" : "offline"}`;
  } catch {
    studio.modelReady = false;
    studio.modelMessage = "Cannot reach the server.";
    $("model-status-text").textContent = "Server not reachable";
    box.className = "model-status offline";
  }
  updateControls();
  if (!studio.modelReady) setTimeout(checkModel, 20000);
}

// ── Studio: targets ────────────────────────────────────────────────────

const current = () => studio.targets[studio.source];

function newTarget(fields) {
  return { attempts: [], selected: -1, modelSteps: 0, edits: 0, ...fields };
}

async function loadPages() {
  try {
    studio.pages = await api("/studio/pages");
  } catch (e) {
    toast(`Could not load the sample pages: ${e.message}`, true);
    return;
  }
  renderThumbs();
  selectPage("easy", 0);
}

function renderThumbs() {
  const box = $("page-thumbs");
  box.replaceChildren();
  const active = studio.targets.sample;
  for (const page of studio.pages.filter((p) => p.difficulty === studio.difficulty)) {
    const isActive = active && active.difficulty === page.difficulty && active.index === page.index;
    box.append(h("button", {
      class: `page-thumb${isActive ? " active" : ""}`,
      title: `${cap(page.difficulty)} page ${page.index} (${page.split === "train" ? "used in training" : "test page"})`,
      disabled: studio.running || studio.busy,
      onclick: () => selectPage(page.difficulty, page.index),
    },
      h("img", { src: page.thumbnail, alt: `${page.difficulty} page ${page.index}`, loading: "lazy" }),
      h("span", { class: "label" }, h("span", {}, `Page ${page.index}`), h("span", { class: `split ${page.split}` }, page.split)),
    ));
  }
}

async function selectPage(difficulty, index) {
  if (studio.running || studio.busy) return;
  const page = studio.pages.find((p) => p.difficulty === difficulty && p.index === index);
  const token = ++studio.selectToken;
  studio.source = "sample";
  studio.targets.sample = newTarget({
    kind: "sample", difficulty, index, html: page ? page.html : "", loading: true,
    label: `${cap(difficulty)} page ${index}`, split: page ? page.split : "",
  });
  renderThumbs();
  renderStudio();
  try {
    const obs = await api("/reset", { method: "POST", query: { difficulty, sample_index: index, max_steps: SESSION_STEPS } });
    if (token !== studio.selectToken) return;
    Object.assign(studio.targets.sample, { loading: false, session_id: obs.session_id, screenshot_b64: obs.screenshot_b64 });
  } catch (e) {
    if (token !== studio.selectToken) return;
    studio.targets.sample.loading = false;
    toast(`Could not load the page: ${e.message}`, true);
  }
  renderStudio();
}

function setSource(source) {
  if (studio.running || studio.busy) return;
  studio.source = source;
  for (const b of $("source-seg").querySelectorAll("button")) b.classList.toggle("active", b.dataset.source === source);
  $("sample-picker").hidden = source !== "sample";
  $("upload-picker").hidden = source !== "upload";
  renderStudio();
}
$("source-seg").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b) setSource(b.dataset.source);
});
$("difficulty-seg").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  studio.difficulty = b.dataset.difficulty;
  for (const x of $("difficulty-seg").querySelectorAll("button")) x.classList.toggle("active", x === b);
  renderThumbs();
});

// Uploads: click, drag and drop, or paste.
function loadImageFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    toast("Please choose a PNG, JPEG or WebP image.", true);
    return;
  }
  if (studio.running || studio.busy) return;
  const reader = new FileReader();
  reader.onload = () => {
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, MAX_UPLOAD_WIDTH / img.naturalWidth);
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(img.naturalWidth * scale);
      canvas.height = Math.round(img.naturalHeight * scale);
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#fff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      const b64 = canvas.toDataURL("image/png").split(",")[1];
      studio.targets.upload = newTarget({ kind: "upload", label: file.name || "Pasted screenshot", screenshot_b64: b64 });
      setSource("upload");
    };
    img.onerror = () => toast("This image could not be read.", true);
    img.src = reader.result;
  };
  reader.readAsDataURL(file);
}
$("file-input").addEventListener("change", (e) => { loadImageFile(e.target.files[0]); e.target.value = ""; });
const dropzone = $("dropzone");
dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file-input").click(); } });
for (const type of ["dragenter", "dragover"]) dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.add("drag"); });
for (const type of ["dragleave", "drop"]) dropzone.addEventListener(type, () => dropzone.classList.remove("drag"));
dropzone.addEventListener("drop", (e) => { e.preventDefault(); loadImageFile(e.dataTransfer.files[0]); });
document.addEventListener("paste", (e) => {
  if ($("view-studio").hidden || e.target === $("code")) return;
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) { e.preventDefault(); loadImageFile(item.getAsFile()); }
});

// ── Studio: scoring and generation ─────────────────────────────────────

let progressTimer = null;
function setProgress(text) {
  $("progress").hidden = !text;
  clearInterval(progressTimer);
  if (!text) return;
  $("progress-text").textContent = text;
  const start = Date.now();
  const tick = () => {
    const s = Math.floor((Date.now() - start) / 1000);
    $("progress-time").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  };
  tick();
  progressTimer = setInterval(tick, 1000);
}

async function scoreFor(target, html) {
  if (target.kind === "upload") {
    const r = await api("/studio/score", { method: "POST", body: { screenshot_b64: target.screenshot_b64, html } });
    return { reward: r.reward, rewards: r.rewards, render_b64: r.render_b64 };
  }
  const step = () => api("/step", { method: "POST", body: { html, session_id: target.session_id } });
  let obs;
  try {
    obs = await step();
  } catch (e) {
    if (e.status !== 400) throw e;
    // The session ended or the server restarted: start a new one for the same page.
    const fresh = await api("/reset", { method: "POST", query: { difficulty: target.difficulty, sample_index: target.index, max_steps: SESSION_STEPS } });
    target.session_id = fresh.session_id;
    obs = await step();
  }
  return { reward: obs.reward, rewards: obs.metadata.rewards, render_b64: obs.render_full };
}

function bestAttempt(target) {
  return target.attempts.reduce((best, a) => (!best || a.reward > best.reward ? a : best), null);
}

function addAttempt(target, attempt) {
  if (attempt.kind === "model") attempt.name = `Step ${++target.modelSteps}`;
  else attempt.name = `Edit ${++target.edits}`;
  target.attempts.push(attempt);
  target.selected = target.attempts.length - 1;
  return attempt;
}

async function generate() {
  const target = current();
  if (!target || !target.screenshot_b64 || studio.running) return;
  const steps = Number($("steps").value);
  const maxTokens = Number($("max-tokens").value);
  const useCritic = $("use-critic").checked;
  studio.running = true;
  studio.stopRequested = false;
  updateControls();
  renderThumbs();
  try {
    for (let i = 1; i <= steps && !studio.stopRequested; i++) {
      const base = bestAttempt(target);
      const prefix = steps > 1 ? `Step ${i} of ${steps}: ` : "";
      setProgress(`${prefix}the Developer is writing HTML${base ? ` (revising ${base.name})` : ""}…`);
      const gen = await api("/studio/generate", {
        method: "POST",
        body: { screenshot_b64: target.screenshot_b64, previous_html: base ? base.html : null, feedback: base ? base.feedback || null : null, max_tokens: maxTokens },
      });
      setProgress(`${prefix}rendering and scoring…`);
      const score = await scoreFor(target, gen.html);
      addAttempt(target, { kind: "model", html: gen.html, seconds: gen.seconds, basedOn: base ? base.name : null, usedFeedback: base ? base.feedback || null : null, ...score });
      if (current() === target) renderStudio();

      const best = bestAttempt(target);
      if (useCritic && i < steps && !studio.stopRequested && !best.feedback) {
        setProgress(`${prefix}the Critic is reviewing ${best.name}…`);
        const c = await api("/studio/critique", { method: "POST", body: { screenshot_b64: target.screenshot_b64, render_b64: best.render_b64 } });
        best.feedback = c.feedback;
        best.feedbackSeconds = c.seconds;
        if (current() === target) renderStudio();
      }
    }
  } catch (e) {
    toast(e.message, true);
    if (e.status === 503) checkModel();
  } finally {
    studio.running = false;
    setProgress("");
    updateControls();
    renderThumbs();
  }
}

async function scoreEdits() {
  const target = current();
  const html = $("code").value.trim();
  if (!target || !target.screenshot_b64) return toast("Choose a target first.", true);
  if (!html) return toast("Paste or write some HTML first.", true);
  studio.busy = true;
  updateControls();
  setProgress("Rendering and scoring your HTML…");
  try {
    const score = await scoreFor(target, html);
    addAttempt(target, { kind: "edit", html, ...score });
    if (current() === target) renderStudio();
  } catch (e) {
    toast(e.message, true);
  } finally {
    studio.busy = false;
    setProgress("");
    updateControls();
  }
}

$("generate-btn").addEventListener("click", generate);
$("stop-btn").addEventListener("click", () => {
  studio.stopRequested = true;
  $("stop-btn").disabled = true;
  $("stop-btn").textContent = "Stopping after this step…";
});
$("score-btn").addEventListener("click", scoreEdits);
$("load-original-btn").addEventListener("click", () => {
  const t = current();
  if (t && t.kind === "sample") { $("code").value = t.html; toast("Loaded the page's own HTML. Change something and press “Score this HTML”."); }
});
$("copy-btn").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("code").value); toast("Copied."); }
  catch { toast("Copying is blocked by the browser. Select the text and press Ctrl+C.", true); }
});
$("download-btn").addEventListener("click", () => {
  const blob = new Blob([$("code").value], { type: "text/html" });
  const a = h("a", { href: URL.createObjectURL(blob), download: "pixel-to-page.html" });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
$("open-btn").addEventListener("click", () => {
  const win = window.open("", "_blank");
  if (!win) return toast("The browser blocked the new tab.", true);
  win.document.title = "PixelToPage preview";
  win.document.body.style.margin = "0";
  // A sandboxed frame: the generated page cannot run scripts or reach this app.
  const frame = win.document.createElement("iframe");
  frame.setAttribute("sandbox", "");
  frame.srcdoc = $("code").value;
  Object.assign(frame.style, { border: "0", width: "100vw", height: "100vh", display: "block" });
  win.document.body.append(frame);
});

// ── Studio: rendering ──────────────────────────────────────────────────

function updateControls() {
  const target = current();
  const ready = target && target.screenshot_b64 && !target.loading;
  const busy = studio.running || studio.busy;
  $("generate-btn").disabled = !ready || busy || !studio.modelReady;
  $("generate-btn").textContent = studio.running ? "Generating…" : "Generate HTML";
  $("stop-btn").hidden = !studio.running;
  if (!studio.running) { $("stop-btn").disabled = false; $("stop-btn").textContent = "Stop after this step"; }
  $("score-btn").disabled = !ready || busy;
  $("load-original-btn").disabled = !target || target.kind !== "sample" || busy;
  for (const b of $("source-seg").querySelectorAll("button")) b.disabled = busy;
  $("file-input").disabled = busy;
  $("generate-hint").textContent = studio.modelReady
    ? "Each step revises the best page so far. A step takes about 10 seconds with a GPU, and about a minute on the CPU only."
    : `${studio.modelMessage || "The model is not ready."} You can still paste HTML and score it.`;
}

function renderStudio() {
  const target = current();
  const attempt = target && target.selected >= 0 ? target.attempts[target.selected] : null;
  renderAttempts(target);
  renderCompare(target, attempt);
  renderScore(target, attempt);
  renderFeedback(target, attempt);
  if (attempt) $("code").value = attempt.html;
  else if (target && target.attempts.length === 0) $("code").value = "";
  updateControls();
}

function renderAttempts(target) {
  const box = $("attempts");
  box.replaceChildren();
  box.hidden = !target || target.attempts.length === 0;
  if (box.hidden) return;
  const best = bestAttempt(target);
  target.attempts.forEach((a, i) => {
    box.append(h("button", {
      class: `attempt${i === target.selected ? " active" : ""}`,
      onclick: () => { target.selected = i; renderStudio(); },
      title: a.kind === "edit" ? "Your HTML" : `Generated in ${a.seconds} s${a.basedOn ? `, revising ${a.basedOn}` : ""}`,
    },
      h("span", { class: "name" }, a.name),
      h("span", { class: "value" }, fmt(a.reward)),
      a === best && target.attempts.length > 1 ? h("span", { class: "tag" }, "Best") : null,
    ));
  });
}

function imageOrPlaceholder(b64, alt, text) {
  return b64 ? h("img", { src: png(b64), alt }) : h("div", { class: "placeholder" }, text);
}

function renderCompare(target, attempt) {
  $("compare-title").textContent = target
    ? `${target.label}${target.split ? ` · ${target.split} page` : ""}`
    : "Target";
  const targetText = !target
    ? (studio.source === "upload" ? "Upload a screenshot to start" : "Choose a target page")
    : "Rendering the target page…";
  $("target-frame").replaceChildren(imageOrPlaceholder(target && target.screenshot_b64, "Target screenshot", targetText));
  $("render-frame").replaceChildren(imageOrPlaceholder(attempt && attempt.render_b64, "Render of the HTML",
    studio.modelReady ? "Press “Generate HTML”, or paste HTML below and score it" : "Paste HTML below and score it"));
  $("render-caption").textContent = attempt ? `Render · ${attempt.name}` : "Render";

  const stage = $("slider-stage");
  stage.replaceChildren();
  if (target && target.screenshot_b64 && attempt) {
    const over = h("div", { class: "over" }, h("img", { src: png(attempt.render_b64), alt: "Render", style: { width: "100%" } }));
    stage.append(h("img", { src: png(target.screenshot_b64), alt: "Target" }), over);
    applySlider();
  } else {
    stage.append(h("div", { class: "placeholder" }, "The slider needs a target and a render"));
  }
}

function applySlider() {
  const over = $("slider-stage").querySelector(".over");
  if (!over) return;
  const cut = $("slider-range").value;
  over.style.clipPath = `inset(0 0 0 ${cut}%)`;
  over.style.setProperty("--cut", `${cut}%`);
}
$("slider-range").addEventListener("input", applySlider);
$("compare-seg").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  studio.compareMode = b.dataset.mode;
  for (const x of $("compare-seg").querySelectorAll("button")) x.classList.toggle("active", x === b);
  $("compare-side").hidden = studio.compareMode !== "side";
  $("compare-slider").hidden = studio.compareMode !== "slider";
});

function renderScore(target, attempt) {
  const body = $("score-body");
  body.replaceChildren();
  $("score-kind").textContent = target ? (target.kind === "upload" ? "Visual score only" : "All eight scores") : "";
  if (!attempt) {
    body.append(h("p", { class: "empty" }, "Generate HTML or score your own to see the reward."));
    return;
  }
  const index = target.attempts.indexOf(attempt);
  const prev = index > 0 ? target.attempts[index - 1] : null;
  const delta = prev ? attempt.reward - prev.reward : null;
  body.append(h("div", { class: "score-total" },
    h("span", { class: "big" }, fmt(attempt.reward)),
    h("span", { class: "muted" }, "out of 1"),
    delta !== null && Math.abs(delta) >= 0.0005
      ? h("span", { class: `delta ${delta > 0 ? "up" : "down"}` }, `${delta > 0 ? "+" : "−"}${fmt(Math.abs(delta))} vs ${prev.name}`)
      : null,
  ));
  const keys = target.kind === "upload" ? VISUAL_KEYS : new Set(SCORES.map((s) => s.key));
  body.append(scoreBars(attempt.rewards, keys));
  const blank = attempt.reward < 0.0005 && Object.entries(attempt.rewards).some(([k, v]) => k !== "total" && v > 0);
  body.append(h("p", { class: "score-note" }, blank
    ? "The render is blank, so the total is 0 even though some scores are above 0."
    : "The total is the weighted mean of the scores. A blank render scores 0."));
}

function renderFeedback(target, attempt) {
  const box = $("feedback");
  box.replaceChildren();
  $("critic-meta").textContent = "";
  if (attempt && attempt.feedback) {
    $("critic-meta").textContent = `on ${attempt.name}${attempt.feedbackSeconds ? `, ${attempt.feedbackSeconds} s` : ""}`;
    box.append(attempt.feedback);
  } else if (attempt && attempt.usedFeedback) {
    $("critic-meta").textContent = `used for ${attempt.name}`;
    box.append(h("p", { class: "muted small" }, `${attempt.name} revised ${attempt.basedOn} using these notes:`), attempt.usedFeedback);
  } else {
    box.append(h("p", { class: "empty" }, "With Critic feedback on, the Critic compares each best render with the target and the next step uses its notes."));
  }
}

// ── Reward explorer ────────────────────────────────────────────────────

let cases = [];
let explorerFilter = "all";

async function loadSiteData() {
  const res = await fetch("/files/data.json");
  if (!res.ok) throw new Error(`data.json: ${res.status}`);
  return res.json();
}

function caseTitle(c) {
  const [difficulty, index] = c.source.split("/");
  return { difficulty, index: Number(index), title: `${cap(difficulty)} page ${index}`, split: Number(index) <= 2 ? "train" : "test" };
}

function caseRho(c) {
  const byName = Object.fromEntries(c.variants.map((v) => [v.name, v.rewards.total]));
  const names = VERSIONS.filter((n) => n in byName);
  return spearman(names.map((n) => byName[n]), names.map((n) => EXPECTED[n]));
}

function globalRho(data) {
  const actual = [], expected = [];
  for (const c of data) for (const v of c.variants) { actual.push(v.rewards.total); expected.push(EXPECTED[v.name]); }
  return { rho: spearman(actual, expected), n: actual.length };
}

async function loadExplorer() {
  try {
    cases = await loadSiteData();
  } catch (e) {
    $("case-grid").append(h("p", { class: "empty" }, `Could not load the test data (${e.message}). Run scripts\\generate_site_data.py.`));
    return;
  }
  const { rho, n } = globalRho(cases);
  $("explorer-summary").textContent = `Rank correlation with the expected order across all ${n} versions: ${fmt(rho, 2)}`;
  renderCases();
}

function renderCases() {
  const grid = $("case-grid");
  grid.replaceChildren();
  for (const c of cases) {
    const info = caseTitle(c);
    if (explorerFilter !== "all" && info.difficulty !== explorerFilter) continue;
    const score = (name) => c.variants.find((v) => v.name === name)?.rewards.total;
    grid.append(h("button", { class: "case-card", onclick: () => openCase(c) },
      h("img", { src: `/files/${c.reference_image}`, alt: info.title, loading: "lazy" }),
      h("div", { class: "body" },
        h("div", { class: "row" }, h("span", { class: "title" }, info.title), h("span", { class: "diff" }, info.split)),
        h("span", { class: "meta" }, `Exact copy ${fmt(score("perfect"), 2)} · Blank ${fmt(score("blank"), 2)}`),
        h("span", { class: "meta" }, `Rank correlation ${fmt(caseRho(c), 2)}`),
      ),
    ));
  }
}

$("explorer-filter").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  explorerFilter = b.dataset.filter;
  for (const x of $("explorer-filter").querySelectorAll("button")) x.classList.toggle("active", x === b);
  renderCases();
});

function openCase(c) {
  const info = caseTitle(c);
  $("case-grid").hidden = true;
  document.querySelector(".explorer-controls").hidden = true;
  $("case-detail").hidden = false;
  $("case-head").replaceChildren(
    h("h2", {}, info.title),
    h("span", { class: "diff" }, `${info.split} page`),
    h("span", { class: "muted" }, `Rank correlation with the expected order: ${fmt(caseRho(c), 2)}`),
  );
  $("case-ref").replaceChildren(h("img", { src: `/files/${c.reference_image}`, alt: "Target" }));

  const list = $("version-list");
  list.replaceChildren();
  const ordered = VERSIONS.map((name) => c.variants.find((v) => v.name === name)).filter(Boolean);
  ordered.forEach((v, i) => {
    const fill = h("div", { class: "fill" });
    const row = h("button", { class: "version", dataset: { name: v.name }, onclick: () => selectVersion(c, v) },
      h("span", { class: "rank" }, String(i + 1)),
      h("span", { class: "vname" }, VERSION_NAMES[v.name] || v.name),
      h("div", { class: "track" }, fill),
      h("span", { class: "value" }, fmt(v.rewards.total, 2)),
    );
    list.append(row);
    requestAnimationFrame(() => (fill.style.width = `${Math.max(0, v.rewards.total) * 100}%`));
  });
  selectVersion(c, ordered[0]);
  window.scrollTo({ top: 0 });
}

function selectVersion(c, v) {
  for (const row of $("version-list").children) row.classList.toggle("active", row.dataset.name === v.name);
  $("version-title").textContent = VERSION_NAMES[v.name] || v.name;
  $("version-total").textContent = `Total ${fmt(v.rewards.total)}`;
  $("case-version").replaceChildren(h("img", { src: `/files/${v.image}`, alt: VERSION_NAMES[v.name] }));
  $("version-scores").replaceChildren(scoreBars(v.rewards, new Set(SCORES.map((s) => s.key))));
  $("version-html").textContent = v.html;
}

$("case-back").addEventListener("click", () => {
  $("case-detail").hidden = true;
  $("case-grid").hidden = false;
  document.querySelector(".explorer-controls").hidden = false;
});

// ── Results ────────────────────────────────────────────────────────────

const LOOP_NAMES = {
  A: "Developer and Critic",
  B: "Developer, full history",
  C: "Developer, last attempt only",
  D: "Full history and a simple Critic",
};

const CHARTS = [
  { file: "base_vs_trained.png", title: "Base vs trained", text: "InternVL3.5-1B before and after GRPO, on pages never used in training." },
  { file: "model_comparison.png", title: "Small models compared", text: "Three base models on the same held-out pages, 2 Developer steps each." },
  { file: "agent_loops.png", title: "Agent loops", text: "Four ways to run the Developer and Critic, with InternVL3-1B through Ollama." },
  { file: "training_curve.png", title: "Training", text: "Mean reward of the 4 attempts in each training episode." },
  { file: "reward_by_variant.png", title: "Reward by kind of damage", text: "Scores of each version across the 15 pages." },
  { file: "reward_weights.png", title: "What the reward is made of", text: "How much each score counts towards the total." },
];

async function getJson(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(res.status);
  return res.json();
}

function stat(value, label, note) {
  return h("div", { class: "card stat" },
    h("div", { class: "value" }, value),
    h("div", { class: "label" }, label),
    h("div", { class: "note" }, note),
  );
}

async function loadResults() {
  const [site, evalRun, bench, log] = await Promise.allSettled([
    loadSiteData(),
    getJson("/results/eval_base_vs_trained.json"),
    getJson("/results/benchmark_summary.json"),
    fetch("/results/reward_log.csv").then((r) => (r.ok ? r.text() : Promise.reject(r.status))),
  ]);
  const row = $("stat-row");
  if (site.status === "fulfilled") {
    const { rho, n } = globalRho(site.value);
    row.append(stat(fmt(rho, 2), "Reward rank correlation", `Spearman, ${n} page versions against the expected order`));
  }
  if (evalRun.status === "fulfilled") {
    const e = evalRun.value;
    row.append(stat(fmt(e.base.mean), "InternVL3.5-1B, base", "Mean reward on held-out pages"));
    if (e.trained) {
      let note = "Mean reward on the same pages";
      if (log.status === "fulfilled") {
        const rows = log.value.trim().split(/\r?\n/).slice(1).map((line) => line.split(","));
        const updates = rows.filter((r) => r[5] && r[5] !== "nan").length;
        note = `${updates} of ${rows.length} updates ran; the rest ran out of GPU memory`;
      }
      row.append(stat(fmt(e.trained.mean), "After GRPO training", note));
    }
  }
  if (bench.status === "fulfilled") {
    const loops = Object.entries(bench.value).sort((a, b) => b[1].mean_reward - a[1].mean_reward);
    if (loops.length) {
      const [id, best] = loops[0];
      const runnerUp = loops[1] ? ` (${loops[1][0]}: ${fmt(loops[1][1].mean_reward)})` : "";
      row.append(stat(fmt(best.mean_reward), "Best agent loop", `${id}: ${LOOP_NAMES[id] || best.label}, mean of ${best.rewards.length} episodes${runnerUp}`));
    }
  }
  if (!row.children.length) row.append(h("p", { class: "empty" }, "No results yet. Run a Kaggle job and download its results."));

  const grid = $("chart-grid");
  for (const chart of CHARTS) {
    const card = h("figure", { class: "card chart-card", style: { margin: "0" } },
      h("h3", {}, chart.title),
      h("p", {}, chart.text),
      h("img", { src: `/files/charts/${chart.file}`, alt: chart.title, loading: "lazy", onerror: () => card.remove() }),
    );
    grid.append(card);
  }
}

// ── Start ──────────────────────────────────────────────────────────────

showView(location.hash.slice(1) || "studio");
updateControls();
checkModel();
loadPages();
