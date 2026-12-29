// Model-side logic, no DOM: letterbox, detector decoding, card warping, classifier input,
// SET finding, and a small tracker that steadies the card names over frames.
// Used by app.js in the browser and by test_core.mjs in Node.
//
// Images are {data: Uint8ClampedArray RGBA, width, height} (what canvas getImageData returns).

export const DET_SIZE = 640;
export const CROP = 224;

// ---------------------------------------------------------------------------
// letterbox: fit into SxS keeping aspect, centred, grey (114) padding — same as Ultralytics
// ---------------------------------------------------------------------------
export function letterbox(img, S = DET_SIZE) {
  const { width: W, height: H, data } = img;
  const r = Math.min(S / W, S / H);
  const nw = Math.round(W * r), nh = Math.round(H * r);
  const left = Math.round((S - nw) / 2 - 0.1), top = Math.round((S - nh) / 2 - 0.1);
  const plane = S * S;
  const t = new Float32Array(3 * plane).fill(114 / 255);
  // bilinear, half-pixel centres (like cv2.INTER_LINEAR)
  const sxs = W / nw, sys = H / nh;
  const x0s = new Int32Array(nw), x1s = new Int32Array(nw), fxs = new Float32Array(nw);
  for (let x = 0; x < nw; x++) {
    let sx = (x + 0.5) * sxs - 0.5; if (sx < 0) sx = 0;
    const x0 = Math.min(Math.floor(sx), W - 1);
    x0s[x] = x0; x1s[x] = Math.min(x0 + 1, W - 1); fxs[x] = sx - x0;
  }
  for (let y = 0; y < nh; y++) {
    let sy = (y + 0.5) * sys - 0.5; if (sy < 0) sy = 0;
    const y0 = Math.min(Math.floor(sy), H - 1), y1 = Math.min(y0 + 1, H - 1), fy = sy - y0;
    const r0 = y0 * W * 4, r1 = y1 * W * 4;
    let o = (y + top) * S + left;
    for (let x = 0; x < nw; x++, o++) {
      const a = r0 + x0s[x] * 4, b = r0 + x1s[x] * 4, c = r1 + x0s[x] * 4, d = r1 + x1s[x] * 4;
      const fx = fxs[x], w00 = (1 - fx) * (1 - fy), w01 = fx * (1 - fy), w10 = (1 - fx) * fy, w11 = fx * fy;
      for (let ch = 0; ch < 3; ch++) {
        t[ch * plane + o] = (data[a + ch] * w00 + data[b + ch] * w01 + data[c + ch] * w10 + data[d + ch] * w11) / 255;
      }
    }
  }
  return { tensor: t, r, left, top };
}

// ---------------------------------------------------------------------------
// detector output [1, N, 18]: x1 y1 x2 y2 score class, then 4 corners (x, y, visibility)
// ---------------------------------------------------------------------------
export function decodeDetections(out, lb, conf = 0.4) {
  const cards = [];
  const n = out.length / 18;
  for (let i = 0; i < n; i++) {
    const o = i * 18;
    const score = out[o + 4];
    if (score < conf) continue;
    const quad = [];
    for (let k = 0; k < 4; k++) {
      quad.push([(out[o + 6 + k * 3] - lb.left) / lb.r, (out[o + 7 + k * 3] - lb.top) / lb.r]);
    }
    cards.push({ score, quad: shortEdgeFirst(quad) });
  }
  return cards;
}

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

// edge 0->1 must be a short side, so the warp never turns the card by 90 degrees
export function shortEdgeFirst(q) {
  return dist(q[0], q[1]) + dist(q[2], q[3]) > dist(q[1], q[2]) + dist(q[3], q[0]) ? [q[1], q[2], q[3], q[0]] : q;
}

// ---------------------------------------------------------------------------
// perspective warp of one card to CROP x CROP, written as CHW float into `dst` at `offset`
// (same mapping as cv2.getPerspectiveTransform + warpPerspective, bilinear, edge replicate)
// ---------------------------------------------------------------------------
function homographyFromSquare(quad, S) {
  // maps (u, v) in the crop to (x, y) in the image: crop corners (0,0),(S,0),(S,S),(0,S) -> quad
  const src = [[0, 0], [S, 0], [S, S], [0, S]];
  const A = [], bvec = [];
  for (let i = 0; i < 4; i++) {
    const [u, v] = src[i], [x, y] = quad[i];
    A.push([u, v, 1, 0, 0, 0, -u * x, -v * x]); bvec.push(x);
    A.push([0, 0, 0, u, v, 1, -u * y, -v * y]); bvec.push(y);
  }
  // Gaussian elimination with partial pivoting (8x8)
  for (let c = 0; c < 8; c++) {
    let p = c;
    for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]]; [bvec[c], bvec[p]] = [bvec[p], bvec[c]];
    for (let r = c + 1; r < 8; r++) {
      const f = A[r][c] / A[c][c];
      for (let k = c; k < 8; k++) A[r][k] -= f * A[c][k];
      bvec[r] -= f * bvec[c];
    }
  }
  const h = new Array(8);
  for (let r = 7; r >= 0; r--) {
    let s = bvec[r];
    for (let k = r + 1; k < 8; k++) s -= A[r][k] * h[k];
    h[r] = s / A[r][r];
  }
  return h;
}

export function warpCard(img, quad, dst, offset = 0, S = CROP) {
  const { width: W, height: H, data } = img;
  const h = homographyFromSquare(quad, S);
  const plane = S * S;
  for (let v = 0; v < S; v++) {
    for (let u = 0; u < S; u++) {
      const den = h[6] * u + h[7] * v + 1;
      let x = (h[0] * u + h[1] * v + h[2]) / den;
      let y = (h[3] * u + h[4] * v + h[5]) / den;
      x = Math.min(Math.max(x, 0), W - 1); y = Math.min(Math.max(y, 0), H - 1);
      const x0 = Math.floor(x), y0 = Math.floor(y);
      const x1 = Math.min(x0 + 1, W - 1), y1 = Math.min(y0 + 1, H - 1);
      const fx = x - x0, fy = y - y0;
      const a = (y0 * W + x0) * 4, b = (y0 * W + x1) * 4, c = (y1 * W + x0) * 4, d = (y1 * W + x1) * 4;
      const w00 = (1 - fx) * (1 - fy), w01 = fx * (1 - fy), w10 = (1 - fx) * fy, w11 = fx * fy;
      const o = offset + v * S + u;
      for (let ch = 0; ch < 3; ch++) {
        dst[o + ch * plane] = (data[a + ch] * w00 + data[b + ch] * w01 + data[c + ch] * w10 + data[d + ch] * w11) / 255;
      }
    }
  }
}

export function cropBatch(img, cards, S = CROP) {
  const per = 3 * S * S;
  const t = new Float32Array(cards.length * per);
  cards.forEach((c, i) => warpCard(img, c.quad, t, i * per, S));
  return t;
}

export function argmaxRows(probs, nCls = 81) {
  const out = [];
  for (let i = 0; i < probs.length / nCls; i++) {
    let best = 0, bp = -1;
    for (let k = 0; k < nCls; k++) if (probs[i * nCls + k] > bp) { bp = probs[i * nCls + k]; best = k; }
    out.push({ id: best, p: bp });
  }
  return out;
}

// ---------------------------------------------------------------------------
// SET logic: per attribute the three values sum to 0 mod 3 (all same or all different)
// ---------------------------------------------------------------------------
export const attrs = (id) => [Math.floor(id / 27), Math.floor(id / 9) % 3, Math.floor(id / 3) % 3, id % 3];

export function findSets(ids) {
  const a = ids.map(attrs), sets = [];
  for (let i = 0; i < ids.length; i++)
    for (let j = i + 1; j < ids.length; j++)
      for (let k = j + 1; k < ids.length; k++)
        if ([0, 1, 2, 3].every((t) => (a[i][t] + a[j][t] + a[k][t]) % 3 === 0)) sets.push([i, j, k]);
  return sets;
}

// ---------------------------------------------------------------------------
// Tracker: follows cards between frames and shows the most frequent recent name,
// so a single wrong frame doesn't make labels (and SETs) flicker.
// ---------------------------------------------------------------------------
export class Stabilizer {
  constructor(history = 7, maxMissed = 4) {
    this.tracks = []; this.history = history; this.maxMissed = maxMissed;
  }
  update(cards) {
    const centre = (q) => [(q[0][0] + q[1][0] + q[2][0] + q[3][0]) / 4, (q[0][1] + q[1][1] + q[2][1] + q[3][1]) / 4];
    const used = new Set();
    for (const c of cards) {
      const cc = centre(c.quad);
      const size = dist(c.quad[0], c.quad[2]);
      let best = -1, bd = size * 0.5;
      this.tracks.forEach((t, i) => {
        if (used.has(i)) return;
        const d = dist(cc, t.c);
        if (d < bd) { bd = d; best = i; }
      });
      if (best < 0) { this.tracks.push({ c: cc, hist: [], missed: 0 }); best = this.tracks.length - 1; }
      const t = this.tracks[best];
      used.add(best);
      t.c = cc; t.missed = -1;
      t.hist.push(c.id); if (t.hist.length > this.history) t.hist.shift();
      const counts = {};
      for (const id of t.hist) counts[id] = (counts[id] || 0) + 1;
      c.id = +Object.keys(counts).reduce((a, b) => (counts[a] >= counts[b] ? a : b));
    }
    this.tracks.forEach((t) => t.missed++);
    this.tracks = this.tracks.filter((t) => t.missed <= this.maxMissed);
    return cards;
  }
}
