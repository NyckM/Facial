// Depth sort of the deformed Gaussians, off the main thread.
//
// The worker holds the bind-pose centres and skinning weights. Each request
// brings the current matrix palette and the camera's depth row; the worker
// evaluates every Gaussian's view depth through its blend of palette entries
// and counting-sorts back to front.

let pos = null, bindIdx = null, bindW = null, N = 0;
let depth = null, keys = null, counts = null, gk = null;

self.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === 'init') {
    pos = msg.pos; bindIdx = msg.bindIdx; bindW = msg.bindW;
    N = pos.length / 3;
    depth = new Float32Array(N);
    keys = new Uint16Array(N);
    counts = new Uint32Array(65536);
    return;
  }
  if (msg.type !== 'sort' || !pos) return;
  const pal = msg.palette, r = msg.depthRow;
  const C = (pal.length / 12) | 0;
  if (!gk || gk.length !== C * 4) gk = new Float32Array(C * 4);
  const r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3];
  for (let c = 0; c < C; ++c) {
    const o = c * 12, q = c * 4;
    gk[q] = r0 * pal[o] + r1 * pal[o + 4] + r2 * pal[o + 8];
    gk[q + 1] = r0 * pal[o + 1] + r1 * pal[o + 5] + r2 * pal[o + 9];
    gk[q + 2] = r0 * pal[o + 2] + r1 * pal[o + 6] + r2 * pal[o + 10];
    gk[q + 3] = r0 * pal[o + 3] + r1 * pal[o + 7] + r2 * pal[o + 11] + r3;
  }
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < N; ++i) {
    const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
    let d = 0;
    for (let k = 0; k < 4; ++k) {
      const w = bindW[i * 4 + k];
      if (w === 0) continue;
      const q = bindIdx[i * 4 + k] * 4;
      d += w * (gk[q] * x + gk[q + 1] * y + gk[q + 2] * z + gk[q + 3]);
    }
    depth[i] = d;
    if (d < lo) lo = d;
    if (d > hi) hi = d;
  }
  // View depth is negative in front of the camera; the most negative is farthest and is drawn first.
  const scale = 65535 / Math.max(hi - lo, 1e-9);
  counts.fill(0);
  for (let i = 0; i < N; ++i) {
    const k = ((depth[i] - lo) * scale) | 0;
    keys[i] = k; counts[k]++;
  }
  let sum = 0;
  for (let k = 0; k < 65536; ++k) { const c = counts[k]; counts[k] = sum; sum += c; }
  const order = new Uint32Array(N);
  for (let i = 0; i < N; ++i) order[counts[keys[i]]++] = i;
  self.postMessage({type: 'sorted', order, id: msg.id}, [order.buffer]);
};
