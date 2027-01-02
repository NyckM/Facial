// A character: the take's animation on any sculpt (server/retarget.py). This screen loads the sculpt, lets the user
// click the 53 points on it beside the GNM head that shows which point is asked for, runs the fit and the skin wrap
// on the server, shows the fitted mask over the sculpt, and exports the animated character as a .glb.

const VS = `#version 300 es
in vec3 p; in vec3 c; in float s; uniform mat4 mvp, mv; uniform float dots; out vec3 vp; out vec3 vc;
void main() { vec4 q = mv * vec4(p, 1.0); vp = q.xyz; vc = c; gl_Position = mvp * vec4(p, 1.0); gl_PointSize = s; if (dots > 0.5) gl_Position.z -= 0.002 * gl_Position.w; }`;
const FS = `#version 300 es
precision highp float; in vec3 vp; in vec3 vc; uniform vec4 tint; uniform float dots; out vec4 o;
void main() {
  if (dots > 0.5) { vec2 d = gl_PointCoord - 0.5; float r = dot(d, d); if (r > 0.25) discard; o = vec4(r > 0.16 ? vec3(0.05) : vc, 1.0); return; }
  if (tint.a < 0.5) { o = vec4(tint.rgb, 1.0); return; }
  vec3 n = normalize(cross(dFdx(vp), dFdy(vp)));
  o = vec4(tint.rgb * (0.28 + 0.72 * abs(n.z)), 1.0);
}`;

const mul = (a, b) => { const o = new Float32Array(16); for (let i = 0; i < 4; ++i) for (let j = 0; j < 4; ++j) { let s = 0; for (let k = 0; k < 4; ++k) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s; } return o; };
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a) => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

/** A small viewer: one mesh, optional lines and dots, orbit with the mouse, and "which point of the mesh is under the click". */
export class MeshView {
  constructor(canvas, colour) {
    this.canvas = canvas; this.colour = colour; this.yaw = 0; this.pitch = 0; this.dist = 1; this.target = [0, 0, 0]; this.radius = 1; this.zUp = false;
    this.dots = []; this.onPick = null;
    const gl = this.gl = canvas.getContext('webgl2', {antialias: true});
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const prog = this.prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(prog);
    this.loc = {p: gl.getAttribLocation(prog, 'p'), c: gl.getAttribLocation(prog, 'c'), s: gl.getAttribLocation(prog, 's')};
    this.uni = Object.fromEntries(['mvp', 'mv', 'tint', 'dots'].map((n) => [n, gl.getUniformLocation(prog, n)]));
    this.buf = {mesh: gl.createBuffer(), index: gl.createBuffer(), lines: gl.createBuffer(), lineIndex: gl.createBuffer(), dots: gl.createBuffer()};
    let down = null;
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    canvas.addEventListener('pointerdown', (e) => { down = {x: e.clientX, y: e.clientY, moved: false, pan: e.button !== 0 || e.shiftKey}; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener('pointermove', (e) => {
      if (!down) return;
      const dx = e.clientX - down.x, dy = e.clientY - down.y;
      if (!down.moved && Math.hypot(dx, dy) < 4) return;
      down.moved = true; down.x = e.clientX; down.y = e.clientY;
      if (down.pan) { const {right, up} = this.axes(), k = this.dist / canvas.clientHeight; this.target = this.target.map((v, i) => v - right[i] * dx * k + up[i] * dy * k); }
      else { this.yaw -= dx * 0.008; this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + dy * 0.008)); }
      this.draw();
    });
    canvas.addEventListener('pointerup', (e) => { const d = down; down = null; if (d && !d.moved && !d.pan && this.onPick) { const hit = this.pick(e); if (hit) this.onPick(hit); } });
    canvas.addEventListener('wheel', (e) => { e.preventDefault(); this.dist *= Math.exp(e.deltaY * 0.0012); this.draw(); }, {passive: false});
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  setMesh(pos, idx) {
    const gl = this.gl;
    this.pos = pos; this.idx = idx;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.mesh); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buf.index); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    const lo = [1e30, 1e30, 1e30], hi = [-1e30, -1e30, -1e30];
    for (let i = 0; i < pos.length; i += 3) for (let k = 0; k < 3; ++k) { const v = pos[i + k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
    this.centre = lo.map((v, k) => (v + hi[k]) / 2); this.radius = Math.hypot(...sub(hi, lo)) / 2;
    this.frame();
  }

  /** Looks at a point (or the centre); closeness 1 shows the whole mesh. */
  frame(point, closeness = 1) { this.target = this.world(point || this.centre); this.dist = this.radius * 6.2 * closeness; this.draw(); }
  setLines(pos, idx) { const gl = this.gl; this.lineCount = idx ? idx.length : 0; if (!idx) return this.draw(); gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.lines); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buf.lineIndex); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW); this.draw(); }
  setDots(dots) { this.dots = dots; this.draw(); }
  world(p) { return this.zUp ? [p[0], p[2], -p[1]] : p; }              // a sculpt made with Z up, shown standing
  model() { return this.zUp ? new Float32Array([1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1]) : new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]); }

  axes() {
    const cp = Math.cos(this.pitch), back = [Math.sin(this.yaw) * cp, -Math.sin(this.pitch), Math.cos(this.yaw) * cp];
    const right = unit(cross([0, 1, 0], back)), up = cross(back, right);
    return {back, right, up, eye: this.target.map((v, i) => v + back[i] * this.dist)};
  }

  matrices() {
    const {back, right, up, eye} = this.axes(), c = this.canvas;
    const view = new Float32Array([right[0], up[0], back[0], 0, right[1], up[1], back[1], 0, right[2], up[2], back[2], 0, -dot(right, eye), -dot(up, eye), -dot(back, eye), 1]);
    const f = 1 / Math.tan(0.35 / 2 * 1.0) / 1, a = c.width / Math.max(1, c.height), n = this.dist * 0.02, far = this.dist + this.radius * 6;
    const proj = new Float32Array([f / a, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + n) / (n - far), -1, 0, 0, 2 * far * n / (n - far), 0]);
    const mv = mul(view, this.model());
    return {mv, mvp: mul(proj, mv), f, a};
  }

  draw() {
    const gl = this.gl, c = this.canvas, ratio = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.round(c.clientWidth * ratio), h = Math.round(c.clientHeight * ratio);
    if (!w || !h) return;
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    gl.viewport(0, 0, w, h); gl.clearColor(0.07, 0.075, 0.085, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.pos) return;
    const {mv, mvp} = this.matrices();
    gl.useProgram(this.prog); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
    gl.uniformMatrix4fv(this.uni.mvp, false, mvp); gl.uniformMatrix4fv(this.uni.mv, false, mv);
    gl.disableVertexAttribArray(this.loc.c); gl.disableVertexAttribArray(this.loc.s); gl.vertexAttrib1f(this.loc.s, 1);
    gl.enableVertexAttribArray(this.loc.p);
    gl.uniform1f(this.uni.dots, 0); gl.uniform4f(this.uni.tint, ...this.colour, 1);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.mesh); gl.vertexAttribPointer(this.loc.p, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buf.index);
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 2);
    gl.drawElements(gl.TRIANGLES, this.idx.length, gl.UNSIGNED_INT, 0);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    if (this.lineCount) {
      gl.uniform4f(this.uni.tint, 0.16, 0.86, 0.78, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.lines); gl.vertexAttribPointer(this.loc.p, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buf.lineIndex);
      gl.drawElements(gl.LINES, this.lineCount, gl.UNSIGNED_INT, 0);
    }
    if (this.dots.length) {
      const data = new Float32Array(this.dots.length * 7);
      this.dots.forEach((d, i) => data.set([...d.p, ...d.colour, d.size * ratio], i * 7));
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.dots); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(this.loc.c); gl.enableVertexAttribArray(this.loc.s);
      gl.vertexAttribPointer(this.loc.p, 3, gl.FLOAT, false, 28, 0); gl.vertexAttribPointer(this.loc.c, 3, gl.FLOAT, false, 28, 12); gl.vertexAttribPointer(this.loc.s, 1, gl.FLOAT, false, 28, 24);
      gl.uniform1f(this.uni.dots, 1);
      gl.drawArrays(gl.POINTS, 0, this.dots.length);
    }
  }

  /** The point of the mesh under the pointer (in the mesh's own coordinates), or null. */
  pick(e) {
    const r = this.canvas.getBoundingClientRect(), {right, up, back, eye} = this.axes(), {f, a} = this.matrices();
    const x = ((e.clientX - r.left) / r.width * 2 - 1) * a / f, y = (1 - (e.clientY - r.top) / r.height * 2) / f;
    let o = eye, d = unit([right[0] * x + up[0] * y - back[0], right[1] * x + up[1] * y - back[1], right[2] * x + up[2] * y - back[2]]);
    if (this.zUp) { o = [o[0], -o[2], o[1]]; d = [d[0], -d[2], d[1]]; }
    const P = this.pos, I = this.idx;
    let best = Infinity;
    for (let t = 0; t < I.length; t += 3) {                            // every triangle: a click is rare, a million of these is quick
      const i = I[t] * 3, j = I[t + 1] * 3, k = I[t + 2] * 3;
      const e1x = P[j] - P[i], e1y = P[j + 1] - P[i + 1], e1z = P[j + 2] - P[i + 2], e2x = P[k] - P[i], e2y = P[k + 1] - P[i + 1], e2z = P[k + 2] - P[i + 2];
      const px = d[1] * e2z - d[2] * e2y, py = d[2] * e2x - d[0] * e2z, pz = d[0] * e2y - d[1] * e2x;
      const det = e1x * px + e1y * py + e1z * pz;
      if (det > -1e-12 && det < 1e-12) continue;
      const inv = 1 / det, tx = o[0] - P[i], ty = o[1] - P[i + 1], tz = o[2] - P[i + 2];
      const u = (tx * px + ty * py + tz * pz) * inv;
      if (u < 0 || u > 1) continue;
      const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
      const v = (d[0] * qx + d[1] * qy + d[2] * qz) * inv;
      if (v < 0 || u + v > 1) continue;
      const dist = (e2x * qx + e2y * qy + e2z * qz) * inv;
      if (dist > 1e-9 && dist < best) best = dist;
    }
    return best < Infinity ? [o[0] + d[0] * best, o[1] + d[1] * best, o[2] + d[2] * best] : null;
  }
}

async function meshOf(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
  const buf = await r.arrayBuffer(), [nv, nf] = new Uint32Array(buf, 0, 2);
  return {pos: new Float32Array(buf, 8, nv * 3), idx: new Uint32Array(buf, 8 + nv * 12, nf * 3)};
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const jsonOf = async (r) => { const j = await r.json().catch(() => ({})); if (!r.ok) throw new Error(j.detail || `HTTP ${r.status}`); return j; };
const GREY = [0.45, 0.5, 0.58], DONE = [0.35, 0.85, 0.55], NOW = [1.0, 0.72, 0.2];

/** Opens the screen. getTake() gives the take on the timeline as {name, fps, active, frames: [[values]]} or null. */
export async function openCharacter(getTake) {
  const el = document.createElement('div');
  el.className = 'char-screen';
  el.innerHTML = `<header><h2>Passar a animação para um personagem</h2><span class="char-status" id="charStatus"></span><button class="btn" id="charClose">Fechar</button></header>
    <div class="char-body"><section><h3 id="charSculptTitle">O seu personagem</h3><canvas id="charSculpt"></canvas>
      <p class="char-hint">Clique no personagem para marcar o ponto pedido. Arraste para girar, Shift + arrastar para mover, roda do mouse para aproximar.</p></section>
    <section><h3 id="charAsk">Cabeça do GNM</h3><canvas id="charRef"></canvas>
      <p class="char-hint">O ponto laranja é o que marcar agora. Os verdes já estão no personagem.</p></section>
    <aside><div class="row"><select id="charList"></select><button class="btn" id="charOpen">Abrir um sculpt (.obj, .glb, .stl)</button><input type="file" id="charFile" accept=".obj,.glb,.stl" hidden></div>
      <label class="char-field">Ponto<select id="charPoint" size="12"></select></label>
      <div class="row"><button class="btn" id="charBack">Ponto anterior</button><button class="btn" id="charSkip">Pular</button><button class="btn" id="charUp">Eixo Z para cima</button></div>
      <div class="row"><button class="btn" id="charPP">Abrir pontos do MeshLab (.pp)</button><input type="file" id="charPPFile" accept=".pp,.xml" hidden></div>
      <div class="row"><button class="btn primary" id="charFit" disabled>Ajustar a malha e prender</button></div>
      <p class="char-result" id="charFitInfo"></p>
      <label class="char-field">Quadro de repouso da tomada (vazio: o rosto neutro do GNM)<input id="charRest" type="number" min="0"></label>
      <div class="row"><button class="btn primary" id="charExport" disabled>Exportar o personagem animado (.glb)</button></div>
      <p class="char-result" id="charExportInfo"></p></aside></div>`;
  document.body.appendChild(el);
  const $ = (id) => el.querySelector(`#${id}`), say = (t) => { $('charStatus').textContent = t; };
  const sculpt = new MeshView($('charSculpt'), [0.72, 0.73, 0.76]), ref = new MeshView($('charRef'), [0.16, 0.5, 0.9]);
  const st = {id: null, marks: {}, order: [], cur: 0, fitted: false, gnm: null};
  $('charClose').onclick = () => el.remove();

  const lm = await jsonOf(await fetch('/api/characters/gnm/landmarks'));
  for (const g of lm.groups) g.ids.forEach((id, k) => st.order.push({id, name: g.ids.length > 1 ? `${g.name} ${k + 1}` : g.name}));
  st.gnm = lm.positions;
  const gm = await meshOf('/api/characters/gnm/mesh');
  ref.setMesh(gm.pos, gm.idx);

  const paint = () => {
    const cur = st.order[st.cur];
    $('charPoint').innerHTML = st.order.map((o, i) => `<option value="${i}"${i === st.cur ? ' selected' : ''}>${st.marks[o.id] ? '●' : '○'} ${esc(o.name)}</option>`).join('');
    const placed = Object.keys(st.marks).length;
    $('charAsk').textContent = cur ? `Ponto ${st.cur + 1} de ${st.order.length}: ${cur.name}` : 'Cabeça do GNM';
    ref.setDots(st.order.map((o, i) => ({p: st.gnm[o.id], colour: i === st.cur ? NOW : st.marks[o.id] ? DONE : GREY, size: i === st.cur ? 15 : 8})));
    sculpt.setDots(st.order.filter((o) => st.marks[o.id]).map((o) => ({p: st.marks[o.id], colour: o.id === cur?.id ? NOW : DONE, size: o.id === cur?.id ? 14 : 9})));
    $('charFit').disabled = !st.id || placed < 12;
    $('charExport').disabled = !st.fitted;
    say(st.id ? `${placed} de ${st.order.length} pontos marcados` : 'Abra o sculpt do personagem para começar');
  };
  const go = (i) => { st.cur = Math.max(0, Math.min(st.order.length - 1, i)); const o = st.order[st.cur]; ref.frame(st.gnm[o.id], 0.3); paint(); };
  const nextFree = (from = 1) => { for (let k = from; k < st.order.length + from; ++k) { const i = (st.cur + k) % st.order.length; if (!st.marks[st.order[i].id]) return go(i); } go(st.cur); };
  let saving = null;
  const save = () => { clearTimeout(saving); saving = setTimeout(() => fetch(`/api/characters/${st.id}/landmarks`, {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(st.marks)}), 400); };
  const unfit = () => { st.fitted = false; sculpt.setLines(null, null); $('charFitInfo').textContent = ''; };
  sculpt.onPick = (p) => { if (!st.id) return; st.marks[st.order[st.cur].id] = p.map((v) => +v.toFixed(5)); unfit(); save(); nextFree(); };
  $('charPoint').onchange = (e) => go(+e.target.value);
  $('charBack').onclick = () => go(st.cur - 1);
  $('charSkip').onclick = () => go(st.cur + 1);
  $('charUp').onclick = () => { sculpt.zUp = !sculpt.zUp; sculpt.frame(); };

  const load = async (id) => {
    say('Abrindo o personagem…');
    const m = await meshOf(`/api/characters/${id}/mesh`);
    st.id = id; st.marks = await jsonOf(await fetch(`/api/characters/${id}/landmarks`)); unfit();
    sculpt.setMesh(m.pos, m.idx);
    st.cur = 0; nextFree(0);
  };
  const list = async (pick) => {
    const all = await jsonOf(await fetch('/api/characters'));
    $('charList').hidden = !all.length;
    $('charList').innerHTML = all.map((c) => `<option value="${esc(c.id)}"${c.id === pick ? ' selected' : ''}>${esc(c.name)} (${c.vertices.toLocaleString()} vértices)</option>`).join('');
    if (all.length) await load(pick || all[all.length - 1].id);
    else paint();
  };
  $('charList').onchange = (e) => load(e.target.value).catch((err) => say(err.message));
  $('charOpen').onclick = () => $('charFile').click();
  $('charFile').onchange = async (e) => {
    const f = e.target.files[0]; e.target.value = '';
    if (!f) return;
    say('Lendo a malha…');
    try { const form = new FormData(); form.append('file', f, f.name); const c = await jsonOf(await fetch('/api/characters', {method: 'POST', body: form})); await list(c.id); } catch (err) { say(err.message); }
  };
  $('charPP').onclick = () => $('charPPFile').click();
  $('charPPFile').onchange = async (e) => {
    const f = e.target.files[0]; e.target.value = '';
    if (!f || !st.id) return;
    const known = new Set(st.order.map((o) => String(o.id)));
    let n = 0;
    for (const tag of (await f.text()).match(/<point\b[^>]*>/g) || []) {
      const at = (k) => (tag.match(new RegExp(`\\b${k}="([^"]*)"`)) || [])[1];
      const id = (at('name') || '').trim(), p = ['x', 'y', 'z'].map((k) => parseFloat(at(k)));
      if (known.has(id) && p.every(Number.isFinite)) { st.marks[id] = p; ++n; }
    }
    unfit(); save(); nextFree(0);
    say(n ? `${n} pontos lidos do arquivo` : 'Nenhum ponto com o número de um vértice do GNM neste arquivo');
  };
  $('charFit').onclick = async () => {
    clearTimeout(saving);
    $('charFit').disabled = true; say('Ajustando a malha do GNM ao personagem…');
    try {
      await fetch(`/api/characters/${st.id}/landmarks`, {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(st.marks)});
      const r = await jsonOf(await fetch(`/api/characters/${st.id}/fit`, {method: 'POST'}));
      sculpt.setLines(new Float32Array(r.wire.points), new Uint32Array(r.wire.edges));
      st.fitted = true;
      $('charFitInfo').textContent = `${Math.round(r.onSurface * 100)}% da máscara encostada no personagem; ${r.moving.toLocaleString()} de ${r.vertices.toLocaleString()} vértices vão se mexer. Confira de frente e de perfil: as linhas devem seguir os lábios e as pálpebras.`;
      paint(); say('Malha ajustada e presa');
    } catch (err) { say(err.message); paint(); }
  };
  $('charExport').onclick = async () => {
    const take = getTake();
    if (!take) { $('charExportInfo').textContent = 'Abra uma tomada na linha do tempo (o clipe rastreado, um áudio ou outro vídeo) antes de exportar.'; return; }
    $('charExport').disabled = true; $('charExportInfo').textContent = 'Passando a animação…';
    try {
      const rest = $('charRest').value === '' ? null : +$('charRest').value;
      const r = await jsonOf(await fetch(`/api/characters/${st.id}/export`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({...take, rest})}));
      const a = document.createElement('a'); a.href = r.url; a.download = r.file; document.body.appendChild(a); a.click(); a.remove();
      $('charExportInfo').textContent = `${r.file} (${r.megabytes} MB): ${r.frames} quadros em ${r.keys} shape keys. Foi baixado e também está na pasta de exports.`;
    } catch (err) { $('charExportInfo').textContent = err.message; }
    $('charExport').disabled = false;
  };
  await list().catch((err) => say(err.message));
}
