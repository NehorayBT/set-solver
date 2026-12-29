// Card icons drawn with Canvas 2D — same look as train/card_icons.py.
import { attrs } from "./core.js";

const INK = ["#de2030", "#0e9648", "#66288c"];   // red, green, purple
const ASPECT = 0.68;

function diamond(w, h) { return [[-w / 2, 0], [0, -h / 2], [w / 2, 0], [0, h / 2]]; }
function oval(w, h, n = 60) {
  const r = h / 2, s = w / 2 - r, p = [];
  for (let i = 0; i < n / 2; i++) { const t = Math.PI / 2 + (Math.PI * i) / (n / 2 - 1); p.push([-s + r * Math.cos(t), r * Math.sin(t)]); }
  for (let i = 0; i < n / 2; i++) { const t = -Math.PI / 2 + (Math.PI * i) / (n / 2 - 1); p.push([s + r * Math.cos(t), r * Math.sin(t)]); }
  return p;
}
function squiggle(w, h, n = 100) {
  // same model as the card generator, at the values fitted to real cards (mirrored = real orientation)
  const [A, B, T, K, E, P, L] = [0.127, 0.148, 0.312, 0.033, 0.807, 2.41, 0.268];
  const top = [], bot = [];
  for (let i = 0; i < n / 2; i++) {
    const u = (1 - Math.cos((Math.PI * i) / (n / 2 - 1))) - 1;
    const cap = Math.max(1 - Math.abs(u) ** P, 0) ** (1 / P);
    const t = T * cap * (1 + E * u * u - K * Math.exp(-((u / 0.4) ** 2)));
    const c = A * Math.sin(Math.PI * u) + B * u;
    const lean = L * Math.sin(Math.PI * u) * cap;
    top.push([u, c - t - lean]); bot.push([u, c + t - lean]);
  }
  const pts = top.concat(bot.reverse().slice(1, -1));
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  return pts.map(([x, y]) => [-((x - (x0 + x1) / 2) * w) / (x1 - x0), ((y - (y0 + y1) / 2) * h) / (y1 - y0)]).reverse();
}
const OUTLINES = [diamond, oval, squiggle];

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

const cache = new Map();

// returns a canvas with the icon of card `id`, `height` px tall (cached)
export function cardIcon(id, height) {
  height = Math.max(12, Math.round(height));
  const key = id * 10000 + height;
  if (cache.has(key)) return cache.get(key);
  const H = height, W = Math.round(height * ASPECT);
  const cv = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(W, H) : Object.assign(document.createElement("canvas"), { width: W, height: H });
  const ctx = cv.getContext("2d");
  const [n, col, shp, fil] = attrs(id);
  roundRect(ctx, 0.5, 0.5, W - 1, H - 1, W * 0.12);
  ctx.fillStyle = "#fff"; ctx.fill();
  ctx.strokeStyle = "#999"; ctx.lineWidth = 1; ctx.stroke();
  const sw = W * 0.7, sh = sw * 0.46, gap = sh * 0.32;
  ctx.strokeStyle = ctx.fillStyle = INK[col];
  ctx.lineWidth = Math.max(1, W * 0.045);
  ctx.lineJoin = "round";
  const base = OUTLINES[shp](sw, sh);
  for (let i = 0; i <= n; i++) {
    const cy = H / 2 + (i - n / 2) * (sh + gap);
    const path = new Path2D();
    base.forEach(([x, y], k) => (k ? path.lineTo(W / 2 + x, cy + y) : path.moveTo(W / 2 + x, cy + y)));
    path.closePath();
    if (fil === 0) { ctx.fill(path); continue; }
    if (fil === 1) {
      ctx.save(); ctx.clip(path);
      const pitch = Math.max(2, W * 0.06);
      ctx.lineWidth = Math.max(0.8, pitch / 3);
      ctx.beginPath();
      for (let x = 0; x < W; x += pitch) { ctx.moveTo(x, 0); ctx.lineTo(x, H); }
      ctx.stroke(); ctx.restore();
      ctx.lineWidth = Math.max(1, W * 0.045);
    }
    ctx.stroke(path);
  }
  cache.set(key, cv);
  return cv;
}
