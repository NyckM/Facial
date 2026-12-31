// Mesh -> matrix palette.
//
// Every control point (each GNM vertex, each deformation-graph node, plus one
// static slot) gets an affine map x -> A x + t taking the avatar's bind pose
// to the current pose. Gaussians blend up to four of them in the vertex shader.
// Mirrors server/deform_ref.py, which the pipeline tests run against.

export const PALETTE_COLS = 512;      // control points per texture row (3 texels each)

export class Deformer {
  /**
   * @param {Uint16Array} triangles  [T*3]
   * @param {Float32Array} rest      bind-pose vertices [V*3]
   * @param {?Object} nodes          {offsets:Int32Array, idx:Uint16Array, w:Float32Array} or null
   */
  constructor(triangles, rest, nodes) {
    this.triangles = triangles;
    this.rest = rest;
    this.V = rest.length / 3;
    this.T = triangles.length / 3;
    this.nodes = nodes;
    this.M = nodes ? nodes.offsets.length - 1 : 0;
    this.count = this.V + this.M + 1;
    this.rows = Math.ceil(this.count / PALETTE_COLS);
    // 12 floats per control, laid out as three RGBA texels: (A row, t component).
    this.palette = new Float32Array(this.rows * PALETTE_COLS * 12);
    this._A = new Float32Array(this.V * 9);
    this._dinv = new Float32Array(this.T * 9);
    this._area = new Float32Array(this.T);
    this._wsum = new Float32Array(this.V);
    this._nodeRest = new Float32Array(this.M * 3);
    this._prepare();
    this.reset();
  }

  _prepare() {
    const {triangles: tri, rest, T} = this;
    for (let t = 0; t < T; ++t) {
      const a = tri[t * 3] * 3, b = tri[t * 3 + 1] * 3, c = tri[t * 3 + 2] * 3;
      const e1x = rest[b] - rest[a], e1y = rest[b + 1] - rest[a + 1], e1z = rest[b + 2] - rest[a + 2];
      const e2x = rest[c] - rest[a], e2y = rest[c + 1] - rest[a + 1], e2z = rest[c + 2] - rest[a + 2];
      let nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
      const area2 = Math.hypot(nx, ny, nz) || 1e-18;
      nx /= area2; ny /= area2; nz /= area2;
      // Inverse of D = [e1 e2 n] (columns).
      const det = e1x * (e2y * nz - e2z * ny) - e2x * (e1y * nz - e1z * ny) + nx * (e1y * e2z - e1z * e2y);
      const id = 1 / (det || 1e-18);
      const o = t * 9;
      this._dinv[o] = (e2y * nz - e2z * ny) * id;
      this._dinv[o + 1] = (e2z * nx - e2x * nz) * id;
      this._dinv[o + 2] = (e2x * ny - e2y * nx) * id;
      this._dinv[o + 3] = (e1z * ny - e1y * nz) * id;
      this._dinv[o + 4] = (e1x * nz - e1z * nx) * id;
      this._dinv[o + 5] = (e1y * nx - e1x * ny) * id;
      this._dinv[o + 6] = (e1y * e2z - e1z * e2y) * id;
      this._dinv[o + 7] = (e1z * e2x - e1x * e2z) * id;
      this._dinv[o + 8] = (e1x * e2y - e1y * e2x) * id;
      this._area[t] = area2;
      this._wsum[tri[t * 3]] += area2; this._wsum[tri[t * 3 + 1]] += area2; this._wsum[tri[t * 3 + 2]] += area2;
    }
    if (this.nodes) {
      const {offsets, idx, w} = this.nodes;
      for (let n = 0; n < this.M; ++n) {
        let x = 0, y = 0, z = 0;
        for (let k = offsets[n]; k < offsets[n + 1]; ++k) {
          const v = idx[k] * 3;
          x += rest[v] * w[k]; y += rest[v + 1] * w[k]; z += rest[v + 2] * w[k];
        }
        this._nodeRest[n * 3] = x; this._nodeRest[n * 3 + 1] = y; this._nodeRest[n * 3 + 2] = z;
      }
    }
  }

  /** Identity palette (bind pose). */
  reset() {
    const p = this.palette;
    p.fill(0);
    for (let i = 0; i < this.count; ++i) { p[i * 12] = 1; p[i * 12 + 5] = 1; p[i * 12 + 10] = 1; }
  }

  /** Recomputes the palette for the current vertices [V*3]. */
  update(cur) {
    const {triangles: tri, rest, T, V, _A: A, _dinv: dinv, _area: area, palette: p} = this;
    A.fill(0);
    for (let t = 0; t < T; ++t) {
      const ia = tri[t * 3], ib = tri[t * 3 + 1], ic = tri[t * 3 + 2];
      const a = ia * 3, b = ib * 3, c = ic * 3;
      const e1x = cur[b] - cur[a], e1y = cur[b + 1] - cur[a + 1], e1z = cur[b + 2] - cur[a + 2];
      const e2x = cur[c] - cur[a], e2y = cur[c + 1] - cur[a + 1], e2z = cur[c + 2] - cur[a + 2];
      let nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
      const l = Math.hypot(nx, ny, nz) || 1e-18;
      nx /= l; ny /= l; nz /= l;
      const o = t * 9, w = area[t];
      const d0 = dinv[o], d1 = dinv[o + 1], d2 = dinv[o + 2], d3 = dinv[o + 3], d4 = dinv[o + 4],
        d5 = dinv[o + 5], d6 = dinv[o + 6], d7 = dinv[o + 7], d8 = dinv[o + 8];
      // F = [e1 e2 n] * Dinv, weighted by rest area.
      const f0 = (e1x * d0 + e2x * d3 + nx * d6) * w, f1 = (e1x * d1 + e2x * d4 + nx * d7) * w, f2 = (e1x * d2 + e2x * d5 + nx * d8) * w;
      const f3 = (e1y * d0 + e2y * d3 + ny * d6) * w, f4 = (e1y * d1 + e2y * d4 + ny * d7) * w, f5 = (e1y * d2 + e2y * d5 + ny * d8) * w;
      const f6 = (e1z * d0 + e2z * d3 + nz * d6) * w, f7 = (e1z * d1 + e2z * d4 + nz * d7) * w, f8 = (e1z * d2 + e2z * d5 + nz * d8) * w;
      let q = ia * 9;
      A[q] += f0; A[q + 1] += f1; A[q + 2] += f2; A[q + 3] += f3; A[q + 4] += f4; A[q + 5] += f5; A[q + 6] += f6; A[q + 7] += f7; A[q + 8] += f8;
      q = ib * 9;
      A[q] += f0; A[q + 1] += f1; A[q + 2] += f2; A[q + 3] += f3; A[q + 4] += f4; A[q + 5] += f5; A[q + 6] += f6; A[q + 7] += f7; A[q + 8] += f8;
      q = ic * 9;
      A[q] += f0; A[q + 1] += f1; A[q + 2] += f2; A[q + 3] += f3; A[q + 4] += f4; A[q + 5] += f5; A[q + 6] += f6; A[q + 7] += f7; A[q + 8] += f8;
    }
    const wsum = this._wsum;
    for (let v = 0; v < V; ++v) {
      const q = v * 9, o = v * 12, r = v * 3;
      const s = wsum[v];
      if (s < 1e-18) {
        A[q] = A[q + 4] = A[q + 8] = 1; A[q + 1] = A[q + 2] = A[q + 3] = A[q + 5] = A[q + 6] = A[q + 7] = 0;
      } else {
        const inv = 1 / s;
        for (let k = 0; k < 9; ++k) A[q + k] *= inv;
      }
      const x = rest[r], y = rest[r + 1], z = rest[r + 2];
      p[o] = A[q]; p[o + 1] = A[q + 1]; p[o + 2] = A[q + 2];
      p[o + 3] = cur[r] - (A[q] * x + A[q + 1] * y + A[q + 2] * z);
      p[o + 4] = A[q + 3]; p[o + 5] = A[q + 4]; p[o + 6] = A[q + 5];
      p[o + 7] = cur[r + 1] - (A[q + 3] * x + A[q + 4] * y + A[q + 5] * z);
      p[o + 8] = A[q + 6]; p[o + 9] = A[q + 7]; p[o + 10] = A[q + 8];
      p[o + 11] = cur[r + 2] - (A[q + 6] * x + A[q + 7] * y + A[q + 8] * z);
    }
    if (this.nodes) {
      const {offsets, idx, w} = this.nodes;
      const nr = this._nodeRest;
      const m = new Float64Array(12);
      for (let n = 0; n < this.M; ++n) {
        m.fill(0);
        for (let k = offsets[n]; k < offsets[n + 1]; ++k) {
          const v = idx[k], wk = w[k], q = v * 9, r = v * 3;
          m[0] += A[q] * wk; m[1] += A[q + 1] * wk; m[2] += A[q + 2] * wk;
          m[3] += A[q + 3] * wk; m[4] += A[q + 4] * wk; m[5] += A[q + 5] * wk;
          m[6] += A[q + 6] * wk; m[7] += A[q + 7] * wk; m[8] += A[q + 8] * wk;
          m[9] += cur[r] * wk; m[10] += cur[r + 1] * wk; m[11] += cur[r + 2] * wk;
        }
        const x = nr[n * 3], y = nr[n * 3 + 1], z = nr[n * 3 + 2];
        const o = (V + n) * 12;
        p[o] = m[0]; p[o + 1] = m[1]; p[o + 2] = m[2]; p[o + 3] = m[9] - (m[0] * x + m[1] * y + m[2] * z);
        p[o + 4] = m[3]; p[o + 5] = m[4]; p[o + 6] = m[5]; p[o + 7] = m[10] - (m[3] * x + m[4] * y + m[5] * z);
        p[o + 8] = m[6]; p[o + 9] = m[7]; p[o + 10] = m[8]; p[o + 11] = m[11] - (m[6] * x + m[7] * y + m[8] * z);
      }
    }
    return p;
  }
}
