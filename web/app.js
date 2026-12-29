// SET finder: camera -> card detector -> flatten each card -> classifier -> SETs.
// Both models run in the browser (onnxruntime-web: WebGPU when available, else WebAssembly).
import { letterbox, decodeDetections, cropBatch, argmaxRows, findSets, Stabilizer, DET_SIZE, CROP } from "./core.js";
import { cardIcon } from "./icons.js";

const ORT_VERSION = "1.31.1";
const SET_COLORS = ["#ffd400", "#ff50ff", "#50ff50", "#00a0ff", "#ff7800", "#00ffff"];
const params = new URLSearchParams(location.search);
const CONF = +(params.get("conf") || 0.4);

const $ = (id) => document.getElementById(id);
const view = $("view"), vctx = view.getContext("2d");
const video = $("video");
const work = document.createElement("canvas"), wctx = work.getContext("2d", { willReadFrequently: true });

let ort, det, cls, backend = "";
let running = false, paused = false, facing = "environment", stream = null;
const stab = new Stabilizer();
let lastKey = "";
let selected = null;          // the selected SET, as its sorted card ids ("3,40,77"); null = none
let last = null;              // last analysed frame, to redraw when the selection changes

const setKey = (cards, t) => t.map((i) => cards[i].id).sort((a, b) => a - b).join(",");

// ---------------------------------------------------------------------------
async function loadOrt() {
  // a local copy in ./ort/ is used if present (offline use), otherwise the CDN
  for (const base of ["./ort/", `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`]) {
    try {
      const abs = new URL(base, location.href).href;      // absolute: ORT resolves relative paths from its own folder
      const m = await import(abs + "ort.all.min.mjs");
      m.env.wasm.wasmPaths = abs;
      return m;
    } catch (e) { /* try next */ }
  }
  throw new Error("Could not load onnxruntime-web (no internet?)");
}

async function createSession(url) {
  const want = params.get("backend");               // ?backend=wasm forces WebAssembly
  const order = want ? [want] : ("gpu" in navigator ? ["webgpu", "wasm"] : ["wasm"]);
  let err;
  for (const ep of order) {
    try {
      const s = await ort.InferenceSession.create(url, { executionProviders: [ep], graphOptimizationLevel: "all" });
      return { s, ep };
    } catch (e) { err = e; console.warn(ep, "failed", e); }
  }
  throw err;
}

async function init() {
  try {
    ort = await loadOrt();
    const d = await createSession("models/det.onnx");
    const c = await createSession("models/cls.onnx");
    det = d.s; cls = c.s; backend = d.ep === c.ep ? d.ep : `${d.ep}/${c.ep}`;
    $("msg").textContent = `Models ready (${backend}).`;
  } catch (e) {
    $("msg").textContent = "Could not load the models: " + e.message;
    throw e;
  }
}
const ready = init();

// ---------------------------------------------------------------------------
async function analyse(source, w, h) {
  if (work.width !== w || work.height !== h) { work.width = w; work.height = h; }
  wctx.drawImage(source, 0, 0, w, h);
  const img = wctx.getImageData(0, 0, w, h);
  const t0 = performance.now();
  const lb = letterbox(img, DET_SIZE);
  const out = await det.run({ images: new ort.Tensor("float32", lb.tensor, [1, 3, DET_SIZE, DET_SIZE]) });
  const cards = decodeDetections(out.output0.data, lb, CONF);
  const t1 = performance.now();
  if (cards.length) {
    const p = await cls.run({ images: new ort.Tensor("float32", cropBatch(img, cards), [cards.length, 3, CROP, CROP]) });
    argmaxRows(p.output0.data).forEach((r, i) => { cards[i].id = r.id; cards[i].p = r.p; });
  }
  const t2 = performance.now();
  return { cards, ms: [t1 - t0, t2 - t1] };
}

function draw(source, w, h, cards, sets) {
  if (view.width !== w || view.height !== h) { view.width = w; view.height = h; }
  vctx.drawImage(source, 0, 0, w, h);
  const lw = Math.max(3, h / 180);
  sets.forEach((t, k) => {
    if (setKey(cards, t) !== selected) return;           // only the SET picked in the panel
    vctx.strokeStyle = SET_COLORS[k % SET_COLORS.length];
    vctx.lineWidth = lw;
    for (const i of t) {
      const q = cards[i].quad, cx = (q[0][0] + q[2][0]) / 2, cy = (q[0][1] + q[2][1]) / 2;
      const g = 1.07;
      vctx.beginPath();
      q.forEach(([x, y], j) => (j ? vctx.lineTo : vctx.moveTo).call(vctx, cx + (x - cx) * g, cy + (y - cy) * g));
      vctx.closePath(); vctx.stroke();
    }
  });
  for (const c of cards) {
    const q = c.quad;
    vctx.strokeStyle = "rgba(255,255,255,.8)"; vctx.lineWidth = 1;
    vctx.beginPath(); q.forEach(([x, y], j) => (j ? vctx.lineTo(x, y) : vctx.moveTo(x, y))); vctx.closePath(); vctx.stroke();
    const short = Math.min(...[0, 1, 2, 3].map((i) => Math.hypot(q[i][0] - q[(i + 1) % 4][0], q[i][1] - q[(i + 1) % 4][1])));
    const ih = Math.min(Math.max(short * 0.55, 26), 0.13 * Math.min(w, h));
    const icon = cardIcon(c.id, ih);
    const corner = q.reduce((a, b) => (a[0] + a[1] <= b[0] + b[1] ? a : b));   // nearest the top-left
    vctx.save(); vctx.shadowColor = "rgba(0,0,0,.5)"; vctx.shadowBlur = 4; vctx.shadowOffsetY = 1;
    vctx.drawImage(icon, corner[0] - icon.width / 2, corner[1] - icon.height / 2);
    vctx.restore();
  }
}

function updatePanel(cards, sets) {
  $("title").textContent = `${sets.length} SET${sets.length === 1 ? "" : "s"}`;
  $("sub").textContent = `${cards.length} card${cards.length === 1 ? "" : "s"} in view` +
    (sets.length ? " · tap a SET to show it" : "");
  const keys = sets.map((t) => setKey(cards, t));
  const key = keys.join("|") + "#" + selected;
  if (key === lastKey) return;
  lastKey = key;
  const box = $("sets");
  box.innerHTML = "";
  if (!sets.length) { box.innerHTML = '<div id="none">No SET in view</div>'; return; }
  sets.forEach((t, k) => {
    const row = document.createElement("div");
    row.className = "set" + (keys[k] === selected ? " selected" : "");
    row.style.borderLeftColor = SET_COLORS[k % SET_COLORS.length];
    row.style.setProperty("--c", SET_COLORS[k % SET_COLORS.length]);
    row.onclick = () => {
      selected = selected === keys[k] ? null : keys[k];
      if (last) { draw(last.source, last.w, last.h, last.cards, last.sets); updatePanel(last.cards, last.sets); }
    };
    for (const i of t) {
      const src = cardIcon(cards[i].id, 120);
      const cv = document.createElement("canvas");
      cv.width = src.width; cv.height = src.height; cv.getContext("2d").drawImage(src, 0, 0);
      row.appendChild(cv);
    }
    box.appendChild(row);
  });
}

async function step(source, w, h, still = false) {
  const { cards, ms } = await analyse(source, w, h);
  if (!still) stab.update(cards);
  const sets = findSets(cards.map((c) => c.id)).sort((a, b) => (setKey(cards, a) < setKey(cards, b) ? -1 : 1));
  last = { source, w, h, cards, sets };
  draw(source, w, h, cards, sets);
  updatePanel(cards, sets);
  $("status").textContent = `${backend} · detect ${ms[0].toFixed(0)} ms · classify ${ms[1].toFixed(0)} ms · ${w}×${h}`;
}

async function loop() {
  while (running) {
    if (!paused && video.readyState >= 2 && video.videoWidth) {
      try { await step(video, video.videoWidth, video.videoHeight); }
      catch (e) { console.error(e); $("status").textContent = "Error: " + e.message; }
    }
    await new Promise((r) => requestAnimationFrame(r));
  }
}

// ---------------------------------------------------------------------------
async function startCamera() {
  await ready;
  if (!navigator.mediaDevices?.getUserMedia) {
    $("msg").textContent = "The camera needs a secure page (https://). See web/README.md.";
    return;
  }
  try {
    stream?.getTracks().forEach((t) => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false, video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
    });
  } catch (e) {
    $("msg").textContent = "Camera not available: " + e.message;
    return;
  }
  video.srcObject = stream;
  await video.play();
  begin();
}

function begin() {
  $("start").classList.add("hidden");
  $("controls").classList.remove("hidden");
  if (!running) { running = true; loop(); }
}

$("btnCam").onclick = startCamera;
$("btnPause").onclick = () => { paused = !paused; $("btnPause").textContent = paused ? "Resume" : "Pause"; };
$("btnFlip").onclick = () => { facing = facing === "environment" ? "user" : "environment"; if (stream) startCamera(); };
view.onclick = () => $("btnPause").click();   // tap the picture to freeze / unfreeze

$("file").onchange = async (ev) => {
  const f = ev.target.files[0];
  if (!f) return;
  await ready;
  const url = URL.createObjectURL(f);
  if (f.type.startsWith("video")) {
    stream?.getTracks().forEach((t) => t.stop()); stream = null;
    video.srcObject = null; video.src = url; video.loop = true;
    await video.play();
    begin();
  } else {
    const im = new Image();
    im.onload = async () => {
      running = false;
      $("start").classList.add("hidden");
      await step(im, im.naturalWidth, im.naturalHeight, true);
    };
    im.src = url;
  }
};
