// Face rig on top of the GNM head.
//
// GNM's expression space is PCA; this layer exposes it as named controls
// (models/gnm_semantics.json), presets, a tracked layer written by the face
// tracker, plus head pose and gaze. Everything is linear in vertex space, so
// each control is cached as a displacement field and a pose is a weighted sum.

import {eulerToAxisAngle} from './math.js';

const HEAD_JOINT = 1, LEFT_EYE = 2, RIGHT_EYE = 3;
const DEG = Math.PI / 180;

export class HeadRig {
  constructor(model, semantics, bindExpression) {
    this.model = model;
    this.V = model.numVertices;
    this.semantics = semantics;
    this.controlNames = Object.keys(semantics.controls);
    this.presetNames = Object.keys(semantics.presets || {});
    this.weights = new Float32Array(this.controlNames.length);     // authored layer (sliders, keys)
    this.tracked = new Float32Array(this.controlNames.length);     // written by the tracker
    this.presetWeights = new Float32Array(this.presetNames.length);
    this.trackedExpression = null;                                  // Float32Array(expressionDim) or null
    this.trackedActive = null;                                      // indices worth visiting
    this.head = {yaw: 0, pitch: 0, roll: 0};                        // degrees, authored
    this.trackedHead = null;                                        // axis-angle, radians
    this.gaze = {x: 0, y: 0};                                       // degrees, authored
    this.trackedGaze = null;                                        // {x, y} radians
    this._fields = new Map();
    this._index = new Map(this.controlNames.map((n, i) => [n, i]));
    this._sum = new Float32Array(this.V * 3);
    this._aa = new Float32Array(3);
    this.bindField = this._fieldFromDense(bindExpression || []);
    this.dirty = true;
  }

  indexOf(name) { return this._index.get(name); }

  _accumulate(out, component, factor) {
    const f = factor * this.model.expressionScales[component];
    if (f === 0) return;
    // GNM's expression basis is regional: four fifths of it are zeros. Only the vertices a component moves are visited.
    const sp = sparseBasis(this.model), idx = sp.idx, val = sp.val;
    for (let i = sp.start[component], e = sp.start[component + 1]; i < e; ++i) {
      const o = idx[i], j = i * 3;
      out[o] += val[j] * f; out[o + 1] += val[j + 1] * f; out[o + 2] += val[j + 2] * f;
    }
  }

  _fieldFromDense(values) {
    const out = new Float32Array(this.V * 3);
    for (let k = 0; k < values.length; ++k) if (values[k]) this._accumulate(out, k, values[k]);
    return out;
  }

  /** Displacement field [V*3] of a control at weight 1 (cached). */
  controlField(name) {
    let f = this._fields.get('c:' + name);
    if (!f) {
      const c = this.semantics.controls[name];
      f = new Float32Array(this.V * 3);
      for (let i = 0; i < c.index.length; ++i) this._accumulate(f, c.index[i], c.value[i]);
      this._fields.set('c:' + name, f);
    }
    return f;
  }

  presetField(name) {
    let f = this._fields.get('p:' + name);
    if (!f) {
      f = this._fieldFromDense(this.semantics.presets[name]);
      this._fields.set('p:' + name, f);
    }
    return f;
  }

  setControl(name, value) {
    const i = this._index.get(name);
    if (i === undefined || this.weights[i] === value) return;
    this.weights[i] = value; this.dirty = true;
  }

  getControl(name) { return this.weights[this._index.get(name)] || 0; }

  resetAuthored() {
    this.weights.fill(0); this.presetWeights.fill(0);
    this.head = {yaw: 0, pitch: 0, roll: 0}; this.gaze = {x: 0, y: 0};
    this.dirty = true;
  }

  clearTracked() {
    this.tracked.fill(0); this.trackedExpression = null; this.trackedHead = null; this.trackedGaze = null;
    this.dirty = true;
  }

  /** Authored state as a plain object (for keyframes and undo). */
  snapshot() {
    return {w: Array.from(this.weights), p: Array.from(this.presetWeights), head: {...this.head}, gaze: {...this.gaze}};
  }

  applySnapshot(s) {
    this.weights.set(s.w); this.presetWeights.set(s.p);
    this.head = {...s.head}; this.gaze = {...s.gaze};
    this.dirty = true;
  }

  /** Blend of two snapshots, written into the authored layer. */
  applyBlend(a, b, t) {
    for (let i = 0; i < this.weights.length; ++i) this.weights[i] = a.w[i] + (b.w[i] - a.w[i]) * t;
    for (let i = 0; i < this.presetWeights.length; ++i) this.presetWeights[i] = a.p[i] + (b.p[i] - a.p[i]) * t;
    for (const k of ['yaw', 'pitch', 'roll']) this.head[k] = a.head[k] + (b.head[k] - a.head[k]) * t;
    for (const k of ['x', 'y']) this.gaze[k] = a.gaze[k] + (b.gaze[k] - a.gaze[k]) * t;
    this.dirty = true;
  }

  /** Sum of every expression layer as a displacement from the template+identity shape. */
  displacement(includeTrackedControls = true) {
    const sum = this._sum;
    const bw = this.bindWeight ?? 1;                 // 0: start from the neutral face instead of the photographed one
    if (bw === 1) sum.set(this.bindField);
    else for (let j = 0, n = sum.length; j < n; ++j) sum[j] = this.bindField[j] * bw;
    const add = (field, w) => { for (let j = 0, n = sum.length; j < n; ++j) sum[j] += field[j] * w; };
    for (let i = 0; i < this.controlNames.length; ++i) {
      const w = this.weights[i] + (includeTrackedControls ? this.tracked[i] : 0);
      if (Math.abs(w) > 1e-5) add(this.controlField(this.controlNames[i]), w);
    }
    for (let i = 0; i < this.presetNames.length; ++i) {
      if (Math.abs(this.presetWeights[i]) > 1e-5) add(this.presetField(this.presetNames[i]), this.presetWeights[i]);
    }
    if (this.trackedExpression) {
      const idx = this.trackedActive;
      if (idx) for (let i = 0; i < idx.length; ++i) this._accumulate(sum, idx[i], this.trackedExpression[idx[i]]);
      else for (let k = 0; k < this.trackedExpression.length; ++k) if (this.trackedExpression[k]) this._accumulate(sum, k, this.trackedExpression[k]);
    }
    return sum;
  }

  /** Bind-pose vertices of this avatar: identity + the expression it was photographed with. */
  restVertices(out) {
    const m = this.model;
    m._exprSum.set(this.bindField);
    m.resetPose();
    m.computeVertices(out);
    this.dirty = true;
    return out;
  }

  /** World-from-head rotation of the last computed pose, column-major mat3 (the neck stays at rest). */
  headRotation(out) {
    const [x, y, z] = this.headAxisAngle, a = Math.hypot(x, y, z);
    if (a < 1e-9) { out.set([1, 0, 0, 0, 1, 0, 0, 0, 1]); return out; }
    const ux = x / a, uy = y / a, uz = z / a, c = Math.cos(a), s = Math.sin(a), k = 1 - c;
    out[0] = c + ux * ux * k;      out[1] = uy * ux * k + uz * s; out[2] = uz * ux * k - uy * s;
    out[3] = ux * uy * k - uz * s; out[4] = c + uy * uy * k;      out[5] = uz * uy * k + ux * s;
    out[6] = ux * uz * k + uy * s; out[7] = uy * uz * k - ux * s; out[8] = c + uz * uz * k;
    return out;
  }

  /** Evaluates the current pose into `out` [V*3]. */
  compute(out) {
    this.headAxisAngle ??= [0, 0, 0];
    const m = this.model;
    m._exprSum.set(this.displacement());
    const aa = eulerToAxisAngle(this.head.yaw * DEG, this.head.pitch * DEG, this.head.roll * DEG, this._aa);
    const th = this.trackedHead;
    const hx = aa[0] + (th ? th[0] : 0), hy = aa[1] + (th ? th[1] : 0), hz = aa[2] + (th ? th[2] : 0);
    m.setJointRotation(HEAD_JOINT, hx, hy, hz);
    this.headAxisAngle[0] = hx; this.headAxisAngle[1] = hy; this.headAxisAngle[2] = hz;
    // Eye forward is +z: looking towards +x is a rotation about +y, looking up is about -x.
    const gx = this.gaze.x * DEG + (this.trackedGaze ? this.trackedGaze.x : 0);
    const gy = this.gaze.y * DEG + (this.trackedGaze ? this.trackedGaze.y : 0);
    m.setJointRotation(LEFT_EYE, -gy, gx, 0);
    m.setJointRotation(RIGHT_EYE, -gy, gx, 0);
    m.computeVertices(out);
    this.dirty = false;
    return out;
  }
}

/** The expression basis as lists: per component, the vertices it moves (as offsets into a [V*3] field) and by how much. */
function sparseBasis(model) {
  if (model._sparseBasis) return model._sparseBasis;
  const B = model.expressionBasis, n3 = model.numVertices * 3, K = Math.round(B.length / n3);
  const start = new Uint32Array(K + 1);
  let total = 0;
  for (let k = 0; k < K; ++k) {
    const off = k * n3;
    for (let o = 0; o < n3; o += 3) if (B[off + o] !== 0 || B[off + o + 1] !== 0 || B[off + o + 2] !== 0) total++;
    start[k + 1] = total;
  }
  const idx = n3 <= 65536 ? new Uint16Array(total) : new Uint32Array(total), val = new B.constructor(total * 3);
  let i = 0;
  for (let k = 0; k < K; ++k) {
    const off = k * n3;
    for (let o = 0; o < n3; o += 3) {
      if (B[off + o] === 0 && B[off + o + 1] === 0 && B[off + o + 2] === 0) continue;
      idx[i] = o; val[i * 3] = B[off + o]; val[i * 3 + 1] = B[off + o + 1]; val[i * 3 + 2] = B[off + o + 2];
      i++;
    }
  }
  return (model._sparseBasis = {start, idx, val});
}

/**
 * Displacement of one vertex under the rig's current layers, without building
 * the whole field. `withTrackedControls` false leaves the tracker's own
 * control layer out, which is what its closed-loop corrections need.
 */
HeadRig.prototype.displacementAt = function (vertex, withTrackedControls, out) {
  const o = vertex * 3;
  const bw = this.bindWeight ?? 1;
  let x = this.bindField[o] * bw, y = this.bindField[o + 1] * bw, z = this.bindField[o + 2] * bw;
  for (let i = 0; i < this.controlNames.length; ++i) {
    const w = this.weights[i] + (withTrackedControls ? this.tracked[i] : 0);
    if (Math.abs(w) < 1e-5) continue;
    const f = this.controlField(this.controlNames[i]);
    x += f[o] * w; y += f[o + 1] * w; z += f[o + 2] * w;
  }
  for (let i = 0; i < this.presetNames.length; ++i) {
    const w = this.presetWeights[i];
    if (Math.abs(w) < 1e-5) continue;
    const f = this.presetField(this.presetNames[i]);
    x += f[o] * w; y += f[o + 1] * w; z += f[o + 2] * w;
  }
  if (this.trackedExpression) {
    const basis = this.model.expressionBasis, scales = this.model.expressionScales, stride = this.V * 3;
    const idx = this.trackedActive;
    const n = idx ? idx.length : this.trackedExpression.length;
    for (let i = 0; i < n; ++i) {
      const k = idx ? idx[i] : i;
      const c = this.trackedExpression[k];
      if (!c) continue;
      const s = c * scales[k], b = k * stride + o;
      x += basis[b] * s; y += basis[b + 1] * s; z += basis[b + 2] * s;
    }
  }
  out[0] = x; out[1] = y; out[2] = z;
  return out;
};
