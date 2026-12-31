// The fitted mesh over a video: as a grid (the edges of its quads), as a shaded surface, or not at all.
//
// Both drawings take the same thing: where each vertex of the GNM mesh falls on the picture, in pixels of the overlay,
// and how far it is from the camera. The grid is stroked on a 2D canvas; the surface is drawn by WebGL on a second
// canvas under it, with a depth buffer, so the nose hides the cheek behind it.

const VS = `#version 300 es
in vec3 aClip; in vec3 aPoint; out vec3 vPoint;
void main() { vPoint = aPoint; gl_Position = vec4(aClip, 1.0); }`;
const FS = `#version 300 es
precision highp float;
in vec3 vPoint; out vec4 colour; uniform vec3 uColour;
void main() {
  vec3 n = normalize(cross(dFdx(vPoint), dFdy(vPoint)));     // the facet's own normal: no vertex normals to keep up to date
  colour = vec4(uColour * (0.28 + 0.72 * abs(n.z)), 1.0);
}`;

/** Edges (each once) and triangles of the skin: of the named regions of the face only, or of the whole head. */
export function meshSets(m, namedOnly) {
  const key = namedOnly ? '_overlayNamed' : '_overlaySkin';
  if (m[key]) return m[key];
  const keep = (v) => m.componentId[v] === 0 && (!namedOnly || m.regionId[v] !== 255);
  const seen = new Set(), edges = [], tris = [];
  for (let q = 0; q < m.quads.length; q += 4) {
    for (let e = 0; e < 4; ++e) {
      const a = m.quads[q + e], b = m.quads[q + ((e + 1) % 4)];
      if (!keep(a) || !keep(b)) continue;
      const k = a < b ? a * 65536 + b : b * 65536 + a;
      if (!seen.has(k)) { seen.add(k); edges.push(a, b); }
    }
  }
  for (let t = 0; t < m.triangles.length; t += 3) {
    const a = m.triangles[t], b = m.triangles[t + 1], c = m.triangles[t + 2];
    if (keep(a) && keep(b) && keep(c)) tris.push(a, b, c);
  }
  return (m[key] = {edges: Uint16Array.from(edges), tris: Uint16Array.from(tris)});
}

export class MeshOverlay {
  constructor(wire, solid) {
    this.wire = wire; this.solid = solid;
    this.mode = 'wire';                                      // 'wire' | 'solid' | 'off'
    this.opacity = 0.6;
    this.gl = null; this.failed = false;
    this.apply();
  }

  /** Shows the canvas of the current mode, at the current opacity. */
  apply() {
    this.wire.style.opacity = this.solid.style.opacity = String(this.opacity);
    this.wire.style.visibility = this.mode === 'wire' || (this.mode === 'solid' && this.failed) ? 'visible' : 'hidden';
    this.solid.style.visibility = this.mode === 'solid' && !this.failed ? 'visible' : 'hidden';
  }

  clear() {
    this.wire.getContext('2d').clearRect(0, 0, this.wire.width, this.wire.height);
    if (this.gl) { this.gl.clearColor(0, 0, 0, 0); this.gl.clear(this.gl.COLOR_BUFFER_BIT | this.gl.DEPTH_BUFFER_BIT); }
  }

  /**
   * xy [V*2]: pixels on a W x H picture. z [V]: distance from the camera, any unit, larger = farther.
   * depthScale: pixels per unit of z at the head (so the shading sees real slopes). colour: of the grid, CSS.
   */
  draw(sets, xy, z, W, H, depthScale, colour = 'rgb(255,170,60)') {
    if (this.mode === 'off') return;
    if (this.mode === 'solid' && !this.failed && this.drawSolid(sets, xy, z, W, H, depthScale)) return;
    const o = this.wire, n = z.length;
    if (o.width !== W || o.height !== H) { o.width = W; o.height = H; }
    let mean = 0;
    for (let v = 0; v < n; ++v) mean += z[v];
    mean /= n;
    const far = mean + 0.012, edges = sets.edges, ctx = o.getContext('2d');
    ctx.clearRect(0, 0, W, H);
    ctx.beginPath();
    for (let e = 0; e < edges.length; e += 2) {
      const a = edges[e], b = edges[e + 1];
      if (z[a] > far || z[b] > far) continue;                // the half of the head that faces away
      ctx.moveTo(xy[a * 2], xy[a * 2 + 1]); ctx.lineTo(xy[b * 2], xy[b * 2 + 1]);
    }
    ctx.strokeStyle = colour;
    ctx.lineWidth = Math.max(1, W / 900);
    ctx.stroke();
  }

  drawSolid(sets, xy, z, W, H, depthScale) {
    const c = this.solid;
    if (!this.gl) {
      const gl = c.getContext('webgl2', {alpha: true, antialias: true, premultipliedAlpha: true});
      if (!gl) { this.failed = true; this.apply(); return false; }
      const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
      const prog = gl.createProgram();
      gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { this.failed = true; this.apply(); return false; }
      this.gl = gl; this.prog = prog;
      this.vbo = gl.createBuffer(); this.ibo = gl.createBuffer();
      this.aClip = gl.getAttribLocation(prog, 'aClip'); this.aPoint = gl.getAttribLocation(prog, 'aPoint');
      this.uColour = gl.getUniformLocation(prog, 'uColour');
    }
    const gl = this.gl, n = z.length;
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    if (!this.data || this.data.length !== n * 6) this.data = new Float32Array(n * 6);
    let lo = Infinity, hi = -Infinity;
    for (let v = 0; v < n; ++v) { if (z[v] < lo) lo = z[v]; if (z[v] > hi) hi = z[v]; }
    const span = Math.max(hi - lo, 1e-9), d = this.data;
    for (let v = 0; v < n; ++v) {
      const x = xy[v * 2], y = xy[v * 2 + 1], o = v * 6;
      d[o] = x / W * 2 - 1; d[o + 1] = 1 - y / H * 2; d[o + 2] = (z[v] - lo) / span * 1.8 - 0.9;
      d[o + 3] = x; d[o + 4] = y; d[o + 5] = z[v] * depthScale;
    }
    gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 0, 0); gl.clearDepth(1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.disable(gl.CULL_FACE); gl.disable(gl.BLEND);
    gl.useProgram(this.prog);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, d, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(this.aClip); gl.vertexAttribPointer(this.aClip, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(this.aPoint); gl.vertexAttribPointer(this.aPoint, 3, gl.FLOAT, false, 24, 12);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
    if (this.indexed !== sets.tris) { gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, sets.tris, gl.STATIC_DRAW); this.indexed = sets.tris; }
    gl.uniform3f(this.uColour, 0.42, 0.56, 0.93);            // the blue of the GNM mannequin
    gl.drawElements(gl.TRIANGLES, sets.tris.length, gl.UNSIGNED_SHORT, 0);
    return true;
  }
}
