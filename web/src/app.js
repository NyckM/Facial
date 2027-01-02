// Facial — application shell: avatar loading, the frame loop, the control
// panel, handles, capture, and the timeline.

import {GNMHeadModel, parseContainer} from '../vendor/gnm/GNMModel.js';
import {openCharacter} from './character.js';
import {SplatRenderer} from './splatRenderer.js';
import {Deformer} from './deform.js';
import {HeadRig} from './rig.js';
import {OrbitCamera} from './camera.js';
import {applySample, addClipGaze} from './take.js';
import {MeshOverlay, meshSets} from './overlay.js';
import {vertexNormals, mapFrame, matchColours, fillSkin, blendSkin} from './skinmap.js';
import {project, clamp, smoothstep, multiply} from './math.js';
import {getLang, setLang, browserLang, onLang, t as tr} from './i18n.js';
import {measureFps} from './clipfps.js';
import {decodeAudio, analyse as analyseSpeech} from './lipsync.js';
const NUMBER_LOCALE = {pt: 'pt-BR', en: 'en-US', zh: 'zh-CN'};

const $ = (id) => document.getElementById(id);
const PAPER = [0.165, 0.17, 0.185];
const MANNEQUIN_PAPER = [0.105, 0.11, 0.125];
const DEG = Math.PI / 180;

const S = {
  model: null, sem: null, avatars: [], avatar: null, rig: null, deformer: null,
  verts: null, rest: null, mode: 'splat', handles: true, mirror: true, side: 'both',
  poseVersion: 0, sortedPose: -1, sortedCam: -1, live: null, busy: false,
  takeUse: {expression: true, head: true, gaze: true}, videoFile: null, thumbs: {}, thumbTurn: 0,
  refreshers: [], lastSync: 0, lids: null,
};
const TL = {t: 0, duration: 10, playing: false, loop: true, fps: 30, take: null, keys: [], dirty: true};

const renderer = new SplatRenderer($('view'));
const camera = new OrbitCamera();
const video = $('driverVideo');

// ----------------------------------------------------------------------------
// API

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) { /* not JSON */ }
    throw new Error(detail);
  }
  return res;
}

// ----------------------------------------------------------------------------
// Boot

async function boot() {
  const msg = $('bootMsg'), bar = $('bootBar');
  try {
    let status = await (await api('/api/status')).json();
    if (!status.ok) {                                         // first run: the Studio fetches its own model files
      msg.textContent = 'Baixando os modelos do Studio (só na primeira vez)…';
      const got = await (await api('/api/models/fetch', {method: 'POST'})).json();
      status = await (await api('/api/status')).json();
      if (!status.ok) {
        const missing = Object.entries(status.models).filter(([, ok]) => !ok).map(([n]) => n).join(', ');
        throw new Error(`Não consegui baixar os modelos do Studio (${missing}). Há internet? ${(got.log || []).slice(-1)[0] || ''}`);
      }
    }
    S.status = status;
    S.model = await GNMHeadModel.load('/models/gnm_head_web.bin', (p) => { bar.style.width = `${Math.round(p * 100)}%`; });
    S.sem = await (await api('/models/gnm_semantics.json')).json();
    renderer.setMesh(S.model);
    buildPanel();
    bindChrome();
    loadSettings();
    await refreshAvatars();
    bindScreens();
    await showScreen('home');                                  // Projects first: open one, or start a new one
    $('boot').hidden = true;
    $('boot').style.display = 'none';
    requestAnimationFrame(frame);
    if (!status.gnmPrediction) offerInstall();
  } catch (err) {
    $('boot').classList.add('error');
    msg.textContent = err.message;
    console.error(err);
  }
}

/** The tracker is not on this machine yet: say so once, with the button that installs it. */
function offerInstall() {
  const {done} = exportNote();
  done('<h3>Falta instalar o rastreador</h3><p>O Facial rastreia rostos com o <b>GNM Prediction</b> do Google, e ele ainda não está nesta máquina. ' +
    'A instalação é feita aqui mesmo, sem nada para rodar por fora: baixa o GNM Prediction e as redes (cerca de 2 GB) e leva alguns minutos.</p>' +
    '<div class="row"><button class="btn primary" id="installNow">Instalar agora</button></div>');
  $('installNow').onclick = () => { showNote(); installGnm(); };
}

async function refreshAvatars() {
  S.avatars = await (await api('/api/avatars')).json();
  const sel = $('avatarSelect');
  sel.innerHTML = '';
  if (!S.avatars.length) sel.append(new Option('Nenhum avatar', ''));
  for (const a of S.avatars) sel.append(new Option(a.registered ? a.name : `${a.name} — .ply sem rig`, a.id));
  if (S.avatar) sel.value = S.avatar.id;
}

async function loadAvatar(id) {
  await showScreen('project');                               // the stage needs its size before anything is drawn
  if (S.mode === 'mannequin' || S.mode === 'texture') setMode('splat');
  S.busy = true;
  const buffer = await (await api(`/api/avatars/${id}/package`)).arrayBuffer();
  const {meta, sections} = parseContainer(buffer);
  const model = S.model, V = model.numVertices;
  stopPlayback();
  S.avatar = {id, meta, sections, info: S.avatars.find((a) => a.id === id) || {id, name: id}};
  if (renderer.mesh) renderer.mesh.lipVerts = null;                       // rebuild the mouth and eye pass for this head
  renderer.setEyeColors(meta.stats?.iris_rgb, meta.stats?.sclera_rgb);
  renderer.setSceneLight(meta.stats?.skin_rgb);
  renderer.setLipColor(meta.stats?.lip_rgb);
  renderer.setTeeth((meta.teeth?.upperLiftMm || 0) / 1000, (meta.teeth?.lowerShowMm || 3) / 1000);
  S.bank = meta.bank && sections.bank_desc ? {meta: meta.bank, desc: sections.bank_desc, probes: sections.bank_probes} : null;
  localStorage.setItem('mesh.avatar', id);
  $('avatarSelect').value = id;
  S.verts = new Float32Array(V * 3);
  if (meta.registered) {
    model.setIdentityVector(Float32Array.from(meta.identity));
    S.rig = new HeadRig(model, S.sem, meta.bindExpression);
    S.rest = S.rig.restVertices(new Float32Array(V * 3));
    S.rig.restCache = S.rest;
    S.deformer = new Deformer(model.triangles, S.rest,
      {offsets: sections.node_offsets, idx: sections.node_nbr_idx, w: sections.node_nbr_w});
    const eyeY = (model.jointsWorld[7] + model.jointsWorld[10]) / 2;
    camera.frame([0, eyeY - 0.035, 0.03], 0.95, 1);
    S.lids = lidProbes();
  } else {
    renderer.setLipLocal(null);
    model.resetIdentity();
    S.rig = null;
    S.rest = new Float32Array(V * 3);
    model._exprSum.fill(0); model.resetPose(); model.computeVertices(S.rest);
    S.deformer = new Deformer(model.triangles, S.rest, null);
    const lo = meta.bboxMin, hi = meta.bboxMax;
    const size = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    camera.frame([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2], (size * 1.2) / (2 * Math.tan(camera.fovY / 2)), -1);
    setMode('splat');
    S.lids = null;
  }
  S.verts.set(S.rest);
  let restN = null;
  if (meta.registered) {
    S.avatar.lipRepaired = repairLipSeam(model, S.rest, sections, meta.fit?.coverage || S.avatar.info?.fit?.coverage);          // first: the colours below are read from the skin
    renderer.setLipLocal(localLipColours(model, S.rest, sections, meta.stats?.lip_rgb));
    const cover = meta.fit?.coverage || S.avatar.info?.fit?.coverage;
    restN = vertexNormals(model.triangles, S.rest, V);
    const trust = cover ? photoTrust(model, S.rest, restN, sections, cover) : null;     // only avatars made from a photo or a clip have a camera to judge by
    const skin = skinVertexColours(model, sections, cover, trust);
    const reach = skin ? skinReach(model, skin.fixed) : null;
    renderer.setSkinUnder(skin, reach);
    S.avatar.skinUnder = skin ? skin.photographed : 0;
    S.avatar.untrusted = skin && trust ? fadeUntrusted(model, sections, trust, reach, skin, cover) : 0;     // only with the skin underneath to show instead
    S.avatar.trust = trust;
    const mem0 = skin && sections.bank_mem ? skinMembership(model, sections, cover) : null;
    S.skin = skin ? {avatar: id, V, rest: skin, fixed: skin.fixed, mem: mem0, rest0: Float32Array.from(skin), fixed0: Uint8Array.from(skin.fixed), mem0, bank: null} : null;
  } else { renderer.setSkinUnder(null, null); S.skin = null; }
  renderer.eyeMapped = false;                                // until this avatar's clip is mapped
  syncTextureButtons();
  renderer.texSel = renderer.texW = null;
  renderer.dropSkinTex();
  renderer.onMesh = (meta.fit?.coverage || S.avatar.info?.fit?.coverage)?.on_mesh || 0;
  renderer.setAvatar(sections, S.deformer, restN ? splatNormals(model, restN, sections) : null);
  renderer.setBank(sections, meta.bank);
  $('optBank').disabled = !renderer.bank;
  if (S.clipSource && S.clipSource !== id) closeSource();
  $('optClipMesh').disabled = !meta.bank;                 // the appearance bank marks an avatar made from a clip
  $('optClipCam').disabled = !meta.bank;
  $('optClipCam').checked = false;                        // a newly opened avatar starts on the free camera
  if (S.syncCam) S.syncCam();
  if (!meta.bank) $('optClipMesh').checked = false;
  renderer.eyeFade = [0, 0];
  TL.take = null; TL.keys = []; TL.t = 0; TL.duration = 10; TL.dirty = true;
  loadRefine();
  if (S.live === 'video' && isFinite(video.duration)) TL.duration = video.duration;
  S.poseVersion++;
  buildHandles();
  showNote();
  updateFacts();
  syncPanel(true);
  if (meta.registered) {
    loadKeys();
    await makeThumbnails();
  }
  enterProject();
  S.busy = false;
  // An avatar made from a clip opens with its clip on the left, the mesh over it, and the clip's
  // performance on the timeline: that is what there is to see about it.
  if (meta.bank) { $('optClipMesh').checked = true; showAvatarClip(true); }
  loadTexture();
}

// ----------------------------------------------------------------------------
// Frame loop

let lastTime = 0, fpsAcc = 0, fpsN = 0;

// The camera the clip was fitted with, for the frame the timeline is on: the avatar is then seen exactly as
// the video frames it. The fit says X = Rm p + T (x right, y down, z ahead) and pixel = f X / X_z + c; WebGL
// looks down -z with y up, so the view is diag(1, -1, -1) [Rm | T]. The clip's frame is fitted inside the
// canvas, whatever the shape of the window.
function clipCameraMatrices(aspect) {
  const clip = TL.take?.clip, frameBox = $('clipFrame');
  const on = $('optClipCam').checked && clip?.cameras?.length && clip.cameras[0]?.length >= 29;
  if (!on) { frameBox.hidden = true; S.clipRect = null; return null; }
  const i = clamp(Math.round(TL.t * TL.take.fps), 0, clip.cameras.length - 1), cam = clipCams()[i];
  const view = new Float32Array(16);
  view[0] = cam[13]; view[4] = cam[14]; view[8] = cam[15]; view[12] = cam[22];
  view[1] = -cam[16]; view[5] = -cam[17]; view[9] = -cam[18]; view[13] = -cam[23];
  view[2] = -cam[19]; view[6] = -cam[20]; view[10] = -cam[21]; view[14] = -cam[24];
  view[15] = 1;
  const W = clip.width, H = clip.height, frameAspect = W / H;
  const sx = aspect > frameAspect ? frameAspect / aspect : 1, sy = aspect > frameAspect ? 1 : aspect / frameAspect;
  const near = 0.01, far = 50, proj = new Float32Array(16);
  proj[0] = (2 * cam[25] / W) * sx; proj[5] = (2 * cam[26] / H) * sy;
  proj[8] = (1 - 2 * cam[27] / W) * sx; proj[9] = (2 * cam[28] / H - 1) * sy;
  proj[10] = (far + near) / (near - far); proj[11] = -1; proj[14] = (2 * far * near) / (near - far);
  // the outline of the clip's frame over the canvas
  frameBox.hidden = false;
  frameBox.style.width = `${sx * 100}%`; frameBox.style.height = `${sy * 100}%`;
  frameBox.style.left = `${(1 - sx) * 50}%`; frameBox.style.top = `${(1 - sy) * 50}%`;
  const cv = $('view'), rw = Math.round(sx * cv.width), rh = Math.round(sy * cv.height);
  S.clipRect = {x: Math.round((cv.width - rw) / 2), y: Math.round((cv.height - rh) / 2), w: rw, h: rh};
  return {view, proj, viewProj: multiply(proj, view), key: `clip:${i}:${aspect.toFixed(4)}:${refineOn() ? 'r' : 'g'}`};
}

function currentMatrices() {
  const c = $('view'), aspect = c.width / Math.max(c.height, 1);
  const m = clipCameraMatrices(aspect) || camera.matrices(aspect);
  if (!m.key) m.key = `orbit:${camera.version}`;
  return m;
}

function fitCanvas() {
  const stage = $('stage');
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  renderer.resize(Math.max(2, Math.round(stage.clientWidth * dpr)), Math.max(2, Math.round(stage.clientHeight * dpr)));
}

function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min((now - lastTime) / 1000, 0.1);
  lastTime = now;
  if (!S.avatar || S.busy || S.screen !== 'project') return;
  fitCanvas();
  advanceTimeline(dt);
  if (S.rig && (S.rig.dirty || S.poseVersion === 0)) evaluatePose();
  renderStage();
  if (!S.tracking) drawDriverMesh();
  if (TL.dirty || TL.playing) drawTimeline();
  fpsAcc += dt; fpsN++;
  if (fpsAcc > 0.5) {
    $('hud').textContent = `${Math.round(fpsN / fpsAcc)} qps · ${S.avatar.meta.numGaussians.toLocaleString(NUMBER_LOCALE[getLang()])} gaussianas`;
    fpsAcc = 0; fpsN = 0;
  }
  if (now - S.lastSync > 120 && (TL.playing || S.panelStale)) { syncPanel(); S.lastSync = now; }
}

/** The avatar on the stage, for the pose and camera of this instant. */
function renderStage() {
  const m = currentMatrices();
  if (S.sortedPose !== S.poseVersion || S.sortedCam !== m.key) {
    S.sortedPose = S.poseVersion; S.sortedCam = m.key;
    renderer.requestSort(m.view);
  }
  renderer.render(m.view, m.proj, S.avatar.meta.registered ? (S.mode === 'mannequin' || S.mode === 'texture' ? 'mesh' : S.mode) : 'splat');
  placeHandles(m.viewProj);
}

/**
 * The normal of the surface each Gaussian lies on, at rest: of the vertices it is bound to. With it the renderer
 * leaves out Gaussians on a side of the head that has turned away from the camera, which otherwise show through
 * along the outline. Hair and clothes have none and are always drawn.
 */
function splatNormals(model, vn, sections) {
  const V = model.numVertices, {bind_idx: bi, bind_w: bw, flags} = sections;
  if (!bi || !bw || !flags) return null;
  const n = flags.length, out = new Float32Array(n * 3);
  for (let i = 0; i < n; ++i) {
    let x = 0, y = 0, z = 0, onMesh = 0;
    for (let k = 0; k < 4; ++k) {
      const w = bw[i * 4 + k], v = bi[i * 4 + k];
      if (w <= 0 || v >= V) continue;
      x += w * vn[v * 3]; y += w * vn[v * 3 + 1]; z += w * vn[v * 3 + 2]; onMesh += w;
    }
    const l = Math.hypot(x, y, z);
    if (onMesh < 0.6 || l < 0.5) continue;                 // bound to the graph (hair, clothes), or across a fold: no normal
    out[i * 3] = x / l; out[i * 3 + 1] = y / l; out[i * 3 + 2] = z / l;
  }
  return out;
}

/**
 * How far the photo can be trusted at each vertex of the skin, 0 to 1. The colours come from one photo: where
 * the surface was turned away from that camera, hidden behind the nose, or within 2 mm of an outline in the picture,
 * the pixel that landed on it belongs to something else (the bright ridge of the nose on the cheek behind it, the
 * shadow line of the outline on the far side of the nose). Seen from that camera nothing is wrong; when the head
 * turns it shows as a pale and a dark line down the nose. The camera's direction is read from the Gaussians
 * themselves: they exist only on what the photo saw, so their mean normal points at it.
 */
function photoTrust(model, rest, vn, sections, coverage) {
  const V = model.numVertices, tri = model.triangles, comp = model.componentId;
  const {rgba, flags, bind_idx: bi, bind_w: bw} = sections;
  const n = Math.min(flags.length, coverage ? coverage.on_mesh : flags.length);
  let dx = 0, dy = 0, dz = 0;
  for (let i = 0; i < n; ++i) {
    if (flags[i] !== 0 || rgba[i * 4 + 3] < 128) continue;
    for (let k = 0; k < 4; ++k) { const w = bw[i * 4 + k], v = bi[i * 4 + k]; if (w > 0 && v < V) { dx += w * vn[v * 3]; dy += w * vn[v * 3 + 1]; dz += w * vn[v * 3 + 2]; } }
  }
  const dl = Math.hypot(dx, dy, dz);
  if (dl < 1) return null;
  const d = [dx / dl, dy / dl, dz / dl];
  // a frame around d, and a depth map of the head seen along it, half a millimetre a cell
  const up = Math.abs(d[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let ax = [up[1] * d[2] - up[2] * d[1], up[2] * d[0] - up[0] * d[2], up[0] * d[1] - up[1] * d[0]];
  const al = Math.hypot(ax[0], ax[1], ax[2]); ax = ax.map((x) => x / al);
  const ay = [d[1] * ax[2] - d[2] * ax[1], d[2] * ax[0] - d[0] * ax[2], d[0] * ax[1] - d[1] * ax[0]];
  const cell = 0.0005, px = new Float32Array(V), py = new Float32Array(V), pq = new Float32Array(V);
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let v = 0; v < V; ++v) {
    const x = rest[v * 3], y = rest[v * 3 + 1], z = rest[v * 3 + 2];
    px[v] = (x * ax[0] + y * ax[1] + z * ax[2]) / cell; py[v] = (x * ay[0] + y * ay[1] + z * ay[2]) / cell; pq[v] = x * d[0] + y * d[1] + z * d[2];
    x0 = Math.min(x0, px[v]); x1 = Math.max(x1, px[v]); y0 = Math.min(y0, py[v]); y1 = Math.max(y1, py[v]);
  }
  x0 = Math.floor(x0) - 4; y0 = Math.floor(y0) - 4;
  const W = Math.ceil(x1) - x0 + 5, H = Math.ceil(y1) - y0 + 5;
  if (W * H > 8e6) return null;
  const zb = new Float32Array(W * H).fill(-Infinity);        // the nearest surface to the camera in each cell
  for (let t = 0; t < tri.length; t += 3) {
    const a = tri[t], b = tri[t + 1], c = tri[t + 2];
    const xa = px[a] - x0, ya = py[a] - y0, xb = px[b] - x0, yb = py[b] - y0, xc = px[c] - x0, yc = py[c] - y0;
    const area = (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya);
    const ix0 = Math.max(0, Math.floor(Math.min(xa, xb, xc))), ix1 = Math.min(W - 1, Math.ceil(Math.max(xa, xb, xc)));
    const iy0 = Math.max(0, Math.floor(Math.min(ya, yb, yc))), iy1 = Math.min(H - 1, Math.ceil(Math.max(ya, yb, yc)));
    for (let iy = iy0; iy <= iy1; ++iy) for (let ix = ix0; ix <= ix1; ++ix) {
      let q;
      if (Math.abs(area) < 1e-9) q = Math.max(pq[a], pq[b], pq[c]);
      else {
        const w0 = ((xb - ix) * (yc - iy) - (xc - ix) * (yb - iy)) / area, w1 = ((xc - ix) * (ya - iy) - (xa - ix) * (yc - iy)) / area, w2 = 1 - w0 - w1;
        if (w0 < -0.02 || w1 < -0.02 || w2 < -0.02) continue;
        q = w0 * pq[a] + w1 * pq[b] + w2 * pq[c];
      }
      const o = iy * W + ix;
      if (q > zb[o]) zb[o] = q;
    }
  }
  const trust = new Float32Array(V), R = 4, region = model.regionId;
  for (let v = 0; v < V; ++v) {
    if (comp[v] !== 0) continue;
    // The lips are left alone: their edge is an outline by this test (the mouth is behind it), and thinning the
    // Gaussians there would bare the teeth at the corners. Their colours have their own repair (repairLipSeam).
    if (region && (region[v] === 17 || region[v] === 18)) { trust[v] = 1; continue; }
    const facing = vn[v * 3] * d[0] + vn[v * 3 + 1] * d[1] + vn[v * 3 + 2] * d[2];
    let t = Math.min(1, Math.max(0, (facing - 0.05) / 0.1));    // turned away, or edge on
    if (t <= 0) continue;
    const fx = Math.floor(px[v] - x0), fy = Math.floor(py[v] - y0), cx = Math.round(px[v] - x0), cy = Math.round(py[v] - y0);
    // Hidden in the photo: something lies in front of this very point, by a millimetre or more. That is the part of
    // an upper lid folded away while the eye is open, which shows, stretched into stripes, when the lid closes.
    let hidden = Infinity;
    for (let iy = fy; iy <= fy + 1; ++iy) for (let ix = fx; ix <= fx + 1; ++ix) if (ix >= 0 && iy >= 0 && ix < W && iy < H) hidden = Math.min(hidden, zb[iy * W + ix] - pq[v]);
    if (hidden !== Infinity) t *= 1 - Math.min(1, Math.max(0, (hidden - 0.0008) / 0.0008));
    if (t <= 0) continue;
    // Within 2 mm of this vertex in the photo: how far in front of it the head comes (it is behind an outline),
    // and how far behind it the picture falls away (it is on an outline itself).
    let over = 0, drop = 0;
    for (let iy = cy - R; iy <= cy + R; ++iy) for (let ix = cx - R; ix <= cx + R; ++ix) {
      const z = ix < 0 || iy < 0 || ix >= W || iy >= H ? -Infinity : zb[iy * W + ix];
      over = Math.max(over, z - pq[v]); drop = Math.max(drop, pq[v] - z);
    }
    t *= 1 - Math.min(1, Math.max(0, (over - 0.004) / 0.004));
    t *= 1 - Math.min(1, Math.max(0, (drop - 0.010) / 0.006));
    trust[v] = t * t * (3 - 2 * t);
  }
  trust.direction = d;
  return trust;
}

/**
 * The photo's colour at every vertex of the skin, for the surface the renderer draws under the splats.
 * Each photographed Gaussian gives its colour to the vertices it is bound to; vertices the photo never saw
 * or cannot be trusted at (see photoTrust) are filled in smoothly from the skin around them.
 */
function skinVertexColours(model, sections, coverage, trust) {
  const V = model.numVertices, comp = model.componentId, tri = model.triangles;
  const {rgba, flags, bind_idx: bi, bind_w: bw} = sections;
  if (!rgba || !flags || !bi || !bw) return null;
  const n = Math.min(flags.length, coverage ? coverage.on_mesh : flags.length);
  const acc = new Float64Array(V * 3), wsum = new Float64Array(V);
  for (let i = 0; i < n; ++i) {
    if (flags[i] !== 0 || rgba[i * 4 + 3] < 128) continue;
    for (let k = 0; k < 4; ++k) {
      const w = bw[i * 4 + k], v = bi[i * 4 + k];
      if (w <= 0 || v >= V || comp[v] !== 0) continue;
      acc[v * 3] += w * rgba[i * 4]; acc[v * 3 + 1] += w * rgba[i * 4 + 1]; acc[v * 3 + 2] += w * rgba[i * 4 + 2]; wsum[v] += w;
    }
  }
  const out = new Float32Array(V * 3), fixed = new Uint8Array(V);
  let have = 0;
  for (let v = 0; v < V; ++v) {
    if (wsum[v] <= 0.05 || (trust && trust[v] < 0.5)) continue;
    for (let k = 0; k < 3; ++k) out[v * 3 + k] = acc[v * 3 + k] / wsum[v] / 255;
    fixed[v] = 1; have++;
  }
  if (have < 200) return null;
  fillSkin(model, out, fixed);
  out.fixed = fixed;
  out.photographed = have;
  return out;
}

/**
 * Turns each eyeball of a posed mesh about its own centre by the rotation GNM Prediction fitted for it: turned[0..2]
 * the rotation vector of the left eye (the one on +x), turned[3..5] of the right. The same as the exporter does.
 */
function turnEyeballs(model, verts, turned) {
  const V = model.numVertices, comp = model.componentId;
  for (const c of [1, 2]) {
    let cx = 0, cy = 0, cz = 0, n = 0;
    for (let v = 0; v < V; ++v) if (comp[v] === c) { cx += verts[v * 3]; cy += verts[v * 3 + 1]; cz += verts[v * 3 + 2]; n++; }
    if (!n) continue;
    cx /= n; cy /= n; cz /= n;
    const o = cx > 0 ? 0 : 3, rx = turned[o], ry = turned[o + 1], rz = turned[o + 2], angle = Math.hypot(rx, ry, rz);
    if (angle < 1e-9) continue;
    const x = rx / angle, y = ry / angle, z = rz / angle, co = Math.cos(angle), si = Math.sin(angle), t = 1 - co;
    const R = [t * x * x + co, t * x * y - si * z, t * x * z + si * y, t * x * y + si * z, t * y * y + co, t * y * z - si * x, t * x * z - si * y, t * y * z + si * x, t * z * z + co];
    for (let v = 0; v < V; ++v) {
      if (comp[v] !== c) continue;
      const px = verts[v * 3] - cx, py = verts[v * 3 + 1] - cy, pz = verts[v * 3 + 2] - cz;
      verts[v * 3] = R[0] * px + R[1] * py + R[2] * pz + cx; verts[v * 3 + 1] = R[3] * px + R[4] * py + R[5] * pz + cy; verts[v * 3 + 2] = R[6] * px + R[7] * py + R[8] * pz + cz;
    }
  }
}

/** The lips and the skin that rolls from them into the mouth (GNM leaves that lining unlabelled), per vertex. */
function mouthSkin(model, rest) {
  const V = model.numVertices, comp = model.componentId, region = model.regionId, out = new Uint8Array(V);
  if (!region) return out;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let v = 0; v < V; ++v) {
    if (comp[v] !== 0 || (region[v] !== 17 && region[v] !== 18)) continue;
    out[v] = 1;
    for (let k = 0; k < 3; ++k) { lo[k] = Math.min(lo[k], rest[v * 3 + k]); hi[k] = Math.max(hi[k], rest[v * 3 + k]); }
  }
  for (let v = 0; v < V; ++v) {
    if (comp[v] !== 0 || region[v] !== 255) continue;
    let inside = true;
    for (let k = 0; k < 3; ++k) if (rest[v * 3 + k] < lo[k] - 0.012 - (k === 2 ? 0.04 : 0) || rest[v * 3 + k] > hi[k] + 0.012) inside = false;
    if (inside) out[v] = 1;
  }
  return out;
}

/** The vertices within a few rings of skin that has a colour of its own: as far as the surface under the splats goes. */
function skinReach(model, fixed, rings = 6) {
  const V = model.numVertices, tri = model.triangles, comp = model.componentId, reach = Uint8Array.from(fixed);
  for (let pass = 0; pass < rings; ++pass) {
    const next = Uint8Array.from(reach);
    for (let t = 0; t < tri.length; t += 3) {
      const a = tri[t], b = tri[t + 1], c = tri[t + 2];
      if (comp[a] !== 0 || !(reach[a] || reach[b] || reach[c])) continue;
      next[a] = next[b] = next[c] = 1;
    }
    reach.set(next);
  }
  // Islands the photo did not reach, closed in by skin it did (the side of the nose that faced away, the hollow
  // beside it), belong to the surface too: left out, they are holes in the face as soon as the camera moves.
  // What stays out is the open rest: the back of the head, the neck.
  const label = new Int32Array(V).fill(-1), sizes = [];
  const next = new Map();
  for (let t = 0; t < tri.length; t += 3) for (let e = 0; e < 3; ++e) {
    const a = tri[t + e], b = tri[t + (e + 1) % 3];
    if (comp[a] !== 0 || comp[b] !== 0 || reach[a] || reach[b]) continue;
    (next.get(a) || next.set(a, []).get(a)).push(b); (next.get(b) || next.set(b, []).get(b)).push(a);
  }
  for (let v = 0; v < V; ++v) {
    if (comp[v] !== 0 || reach[v] || label[v] >= 0) continue;
    const id = sizes.length, stack = [v];
    let size = 0;
    label[v] = id;
    while (stack.length) {
      const u = stack.pop(); size++;
      for (const w of next.get(u) || []) if (label[w] < 0) { label[w] = id; stack.push(w); }
    }
    sizes.push(size);
  }
  for (let v = 0; v < V; ++v) if (label[v] >= 0 && sizes[label[v]] < 500) reach[v] = 1;
  return reach;
}

/**
 * Per Gaussian, how much of the skin it lies on has the clip's texture under it. Those Gaussians give way to the
 * texture: it holds the clip's own resolution, they hold what one reduced frame gave. The lips have no texture
 * (mapFrame leaves them out) and keep their Gaussians; so do hair and whatever hangs off the mesh.
 */
function splatYield(model, sections, coverage, bank, K, baseKey) {
  const V = model.numVertices, tri = model.triangles, comp = model.componentId, {flags, bind_idx: bi, bind_w: bw} = sections;
  let valid = new Float32Array(V);
  for (let v = 0; v < V; ++v) {
    if (comp[v] !== 0) continue;
    let sum = 0;
    for (let k = 0; k < K; ++k) sum += bank[(k * V + v) * 4 + 3] / 255;
    valid[v] = Math.max(bank[(baseKey * V + v) * 4 + 3] / 255, Math.min(1, sum * 0.7));
  }
  for (let pass = 0; pass < 2; ++pass) {                     // feathered, and never more than a neighbour without texture allows
    const acc = new Float32Array(V), cnt = new Float32Array(V);
    for (let t = 0; t < tri.length; t += 3) for (let e = 0; e < 3; ++e) {
      const a = tri[t + e], b = tri[t + (e + 1) % 3];
      if (comp[a] !== 0 || comp[b] !== 0) continue;
      acc[a] += valid[b]; cnt[a]++; acc[b] += valid[a]; cnt[b]++;
    }
    const next = new Float32Array(V);
    for (let v = 0; v < V; ++v) next[v] = cnt[v] ? Math.min(valid[v], acc[v] / cnt[v]) : 0;
    valid = next;
  }
  const n = flags.length, out = new Uint8Array(n);
  const relief0 = coverage ? coverage.on_mesh : n, relief1 = coverage ? coverage.on_mesh + coverage.relief : n;
  const end = coverage ? relief1 + coverage.under_layer + coverage.densified : n;
  let yielding = 0;
  for (let i = 0; i < end; ++i) {
    if (flags[i] !== 0 || (i >= relief0 && i < relief1)) continue;
    let y = 0, w = 0;
    for (let k = 0; k < 4; ++k) { const wk = bw[i * 4 + k], v = bi[i * 4 + k]; if (wk > 0) { w += wk; if (v < V) y += wk * valid[v]; } }
    if (w <= 0) continue;
    out[i] = Math.round(255 * Math.min(1, Math.max(0, (y / w - 0.3) / 0.5)));
    if (out[i] > 127) yielding++;
  }
  out.yielding = yielding;
  return out;
}

/** How much each vertex of the skin belongs to each region of the appearance bank: that of the Gaussians bound to it. */
function skinMembership(model, sections, coverage) {
  const V = model.numVertices, comp = model.componentId, tri = model.triangles, {flags, bind_idx: bi, bind_w: bw, bank_mem: bm} = sections;
  if (!bm) return null;
  const n = Math.min(flags.length, coverage ? coverage.on_mesh : flags.length);
  const mem = new Float32Array(V * 3), wsum = new Float32Array(V);
  for (let i = 0; i < n; ++i) {
    if (flags[i] !== 0) continue;
    for (let k = 0; k < 4; ++k) {
      const w = bw[i * 4 + k], v = bi[i * 4 + k];
      if (w <= 0 || v >= V || comp[v] !== 0) continue;
      for (let r = 0; r < 3; ++r) mem[v * 3 + r] += w * bm[i * 4 + r] / 255;
      wsum[v] += w;
    }
  }
  const known = new Uint8Array(V);
  for (let v = 0; v < V; ++v) if (wsum[v] > 0.05) { for (let r = 0; r < 3; ++r) mem[v * 3 + r] /= wsum[v]; known[v] = 1; }
  for (let pass = 0; pass < 6; ++pass) {                      // skin with no Gaussian of its own (inside a fold) goes with the skin next to it
    const add = new Float32Array(V * 4);
    for (let t = 0; t < tri.length; t += 3) for (let e = 0; e < 3; ++e) {
      const a = tri[t + e], b = tri[t + (e + 1) % 3];
      if (comp[a] !== 0 || comp[b] !== 0 || known[a] === known[b]) continue;
      const from = known[a] ? a : b, to = known[a] ? b : a;
      for (let r = 0; r < 3; ++r) add[to * 4 + r] += mem[from * 3 + r];
      add[to * 4 + 3]++;
    }
    for (let v = 0; v < V; ++v) if (add[v * 4 + 3] > 0) { for (let r = 0; r < 3; ++r) mem[v * 3 + r] = add[v * 4 + r] / add[v * 4 + 3]; known[v] = 1; }
  }
  return mem;
}

/** The skin under the Gaussians in the colours of the pose on stage (see skinmap.js). */
function updateSkinColours() {
  const skin = S.skin;
  if (!skin || !skin.bank || skin.avatar !== S.avatar?.id) return;
  if (!renderer.bankOn) { if (skin.shown !== 'rest') { renderer.setSkinUnder(skin.rest); skin.shown = 'rest'; } return; }
  renderer.setSkinUnder(blendSkin(skin, renderer.texSel || renderer.bankSel, renderer.texW || renderer.bankW, skin.out || (skin.out = new Float32Array(skin.V * 3))));
  skin.shown = 'bank';
}

/**
 * From the key frames mapped onto the mesh (bank: rgb and trust per vertex and key frame; the same frames are in
 * the renderer's texture) to the skin the stage draws: its colour at rest, eyes and mouth, how the regions of the
 * face follow the key frames, and which Gaussians give way.
 */
function finishSkinMap(skin, bank, K, baseKey, mouth, textured, own) {
  const m = S.model, V = m.numVertices;
  // own: the clip the avatar was made from. Its colours are brought to those of the Gaussians, and the photo's
  // own colours stay where the photo could be trusted. Another video has its own light: everything comes from it.
  skin.match = own ? matchColours(bank, K, V, baseKey, skin.rest0, skin.fixed0) : [[1, 0], [1, 0], [1, 0]];
  skin.rest = Float32Array.from(skin.rest0); skin.mem = Float32Array.from(skin.mem0);
  // Skin the photo could not be trusted at: its colour at rest is what the key frames that did see it agree on.
  const rest = skin.rest, fixed = own ? Uint8Array.from(skin.fixed0) : new Uint8Array(V);
  let gained = 0;
  for (let v = 0; v < V; ++v) {
    if (fixed[v] || m.componentId[v] !== 0) continue;
    let r = 0, g = 0, b = 0, w = 0;
    for (let k = 0; k < K; ++k) { const o = (k * V + v) * 4, t = bank[o + 3] / 255; r += t * bank[o]; g += t * bank[o + 1]; b += t * bank[o + 2]; w += t; }
    if (w < 1.5) continue;
    rest[v * 3] = r / w / 255; rest[v * 3 + 1] = g / w / 255; rest[v * 3 + 2] = b / w / 255; fixed[v] = 1; gained++;
  }
  fillSkin(m, rest, fixed);
  // The eyeballs: every frame shows the part its lids leave open, wherever the eye was looking. Together the key
  // frames cover white and iris well beyond what the one photo saw; that is what shows when the eye turns.
  const eyeFixed = new Uint8Array(V);
  let eyeSeen = 0, eyeAll = 0;
  for (let v = 0; v < V; ++v) {
    const c = m.componentId[v];
    if (c !== 1 && c !== 2) continue;
    eyeAll++;
    let r = 0, g = 0, b = 0, w = 0;
    for (let k = 0; k < K; ++k) { const o = (k * V + v) * 4, t = bank[o + 3] / 255; r += t * bank[o]; g += t * bank[o + 1]; b += t * bank[o + 2]; w += t; }
    if (w < 1.5) continue;
    rest[v * 3] = r / w / 255; rest[v * 3 + 1] = g / w / 255; rest[v * 3 + 2] = b / w / 255; eyeFixed[v] = 1; eyeSeen++;
  }
  skin.eyeSeen = eyeSeen; skin.eyeAll = eyeAll;
  if (eyeSeen > 60) { fillSkin(m, rest, eyeFixed, [1, 2]); renderer.eyeMapped = true; }
  // Teeth, gums and tongue the same way, with the lower face's mix of key frames. A part no frame ever showed
  // (often the lower teeth) keeps its shaded mesh: its colour is marked as missing.
  for (const part of [3, 4, 5]) {
    const partFixed = new Uint8Array(V);
    let got = 0;
    for (let v = 0; v < V; ++v) {
      if (m.componentId[v] !== part) continue;
      skin.mem[v * 3] = skin.mem[v * 3 + 1] = 0; skin.mem[v * 3 + 2] = 1;
      let r = 0, g = 0, b = 0, w = 0;
      for (let k = 0; k < K; ++k) { const o = (k * V + v) * 4, t = bank[o + 3] / 255; r += t * bank[o]; g += t * bank[o + 1]; b += t * bank[o + 2]; w += t; }
      if (w < 1) continue;
      rest[v * 3] = r / w / 255; rest[v * 3 + 1] = g / w / 255; rest[v * 3 + 2] = b / w / 255; partFixed[v] = 1; got++;
    }
    if (got >= 20) fillSkin(m, rest, partFixed, [part]);
    else for (let v = 0; v < V; ++v) if (m.componentId[v] === part) { rest[v * 3] = -1; rest[v * 3 + 1] = rest[v * 3 + 2] = 0; }
  }
  for (let v = 0; v < V; ++v) if (mouth[v]) { skin.mem[v * 3] = skin.mem[v * 3 + 1] = 0; skin.mem[v * 3 + 2] = 1; }     // lips and lining go with the lower face
  // The Gaussians follow the key frames only as far as each region moves the skin, and keep part of the base
  // frame's colour everywhere else. For a texture that is wrong: on the brow that part is the base frame's
  // eyebrow, carried to wherever the mesh put the brow, drawn half over the eyebrow the clip shows on this
  // frame. Wherever a region reaches at all, the skin's texture comes from the key frames alone, so that on a
  // key frame the picture is the clip's, one to one.
  for (let v = 0; v < V; ++v) {
    if (m.componentId[v] !== 0) continue;
    const sum = skin.mem[v * 3] + skin.mem[v * 3 + 1] + skin.mem[v * 3 + 2];
    if (sum < 0.03 || sum >= 1) continue;
    const k = Math.min(1, (sum - 0.03) / 0.09), scale = 1 + k * k * (3 - 2 * k) * (1 / sum - 1);
    for (let r = 0; r < 3; ++r) skin.mem[v * 3 + r] *= scale;
  }
  const reachOf = Uint8Array.from(fixed);
  for (let v = 0; v < V; ++v) if (skin.fixed0[v]) reachOf[v] = 1;
  skin.fixed = fixed;
  renderer.setSkinUnder(rest, skinReach(m, reachOf));      // skin that only other frames saw is now part of the surface
  skin.textured = textured && renderer.finishSkinTex(baseKey, skin.match, skin.mem, mouth);
  if (skin.textured) {
    const y = splatYield(m, S.avatar.sections, S.avatar.meta.fit?.coverage || S.avatar.info?.fit?.coverage, bank, K, baseKey);
    renderer.setSplatYield(y); skin.yielding = y.yielding;
  }
  skin.bank = bank; skin.K = K; skin.gained = gained;
}

/**
 * Another video of the same person as the skin's texture, with the expressions kept: the video is tracked by GNM
 * Prediction (take: its expressions, with the performer's own mesh and camera in take.driver), key frames spread
 * over the expressions it goes through are projected onto that mesh, and the stage shows, for whatever pose it is
 * in, the mix of those key frames whose expression comes closest. The wrinkles of a frown come from the frames of
 * the video in which the person frowns, whichever clip the avatar was made from.
 */
async function mapVideoTexture(take, url, name, say = () => {}) {
  const skin = S.skin, d = take?.driver, id = S.avatar?.id;
  if (!skin || !skin.mem0 || !S.bank) throw new Error('Só para projetos criados de um clipe com o GNM Prediction: é o tracking dele que diz que parte do rosto segue que expressão.');
  if (!d?.pose?.length || !d.identity) throw new Error('Este vídeo não trouxe a malha e a câmera do rastreamento.');
  if (skin.mapping) throw new Error('A textura do clipe ainda está sendo mapeada. Tente de novo em instantes.');
  skin.mapping = true;
  const alive = () => S.avatar?.id === id && S.skin === skin;
  const m = S.model, V = m.numVertices, F = take.frames.length, act = take.active, n0 = d.neutralExpression;
  const {meta, probes} = S.bank, R = meta.regions.length, P = meta.probes, D = P * 3;
  const clipVideo = document.createElement('video');
  clipVideo.muted = true; clipVideo.preload = 'auto'; clipVideo.playsInline = true;
  try {
    // what each frame's expression does to the probes of each region: the same measure the stage's pose is compared by
    const sum = new Float32Array(V * 3), holder = {model: m}, all = new Float64Array(F * R * D);
    for (let f = 0; f < F; ++f) {
      sum.fill(0);
      const e = take.frames[f].e;
      for (let k = 0; k < act.length; ++k) if (e[k]) HeadRig.prototype._accumulate.call(holder, sum, act[k], e[k]);
      for (let r = 0; r < R; ++r) for (let p = 0; p < P; ++p) { const v = probes[r * P + p] * 3, o = (f * R + r) * D + p * 3; all[o] = sum[v]; all[o + 1] = sum[v + 1]; all[o + 2] = sum[v + 2]; }
      if (f % 40 === 0) { say(`Lendo as expressões do vídeo: quadro ${f + 1} de ${F}`, 0.1 * f / F); await new Promise((r) => setTimeout(r, 0)); }
    }
    // key frames: each new one the frame furthest, in expression, from those already taken
    const K = Math.min(32, F), keys = [clamp(d.neutral ?? 0, 0, F - 1)], far = new Float64Array(F).fill(Infinity), W = R * D;
    while (keys.length < K) {
      const last = keys[keys.length - 1];
      let best = -1, bestD = -1;
      for (let f = 0; f < F; ++f) {
        let dist = 0;
        for (let i = 0; i < W; ++i) { const x = all[f * W + i] - all[last * W + i]; dist += x * x; }
        if (dist < far[f]) far[f] = dist;
        if (far[f] > bestD) { bestD = far[f]; best = f; }
      }
      if (best < 0 || bestD <= 1e-14) break;
      keys.push(best);
    }
    const Kn = keys.length, desc = new Float64Array(Kn * W);
    for (let k = 0; k < Kn; ++k) desc.set(all.subarray(keys[k] * W, (keys[k] + 1) * W), k * W);

    clipVideo.src = url;
    await new Promise((res, rej) => { clipVideo.onloadeddata = res; clipVideo.onerror = () => rej(new Error('Não consegui abrir esse vídeo no navegador.')); });
    const VW = clipVideo.videoWidth, VH = clipVideo.videoHeight;
    const canvas = document.createElement('canvas'); canvas.width = VW; canvas.height = VH;
    const ctx = canvas.getContext('2d', {willReadFrequently: true});
    // the performer's own head: this video's identity, on the same GNM model
    const sections = {template: m.template, triangles: m.triangles, quads: m.quads, template_joints: m.templateJoints,
      joint_parents: m.jointParents, skinning_weights: m.skinningWeights, joint_identity_basis: m.jointIdentityBasis,
      identity_basis: m.identityBasis, identity_scales: m.identityScales, expression_basis: m.expressionBasis,
      expression_scales: m.expressionScales, component_id: m.componentId, material_id: m.materialId, region_id: m.regionId,
      landmark_indices: m.landmarkIndices, landmark_weights: m.landmarkWeights};
    const dm = new m.constructor(m.meta, sections);
    dm.setIdentityVector(Float32Array.from(d.identity));
    const bank = new Uint8Array(Kn * V * 4), verts = new Float32Array(V * 3), scratch = {}, cam = new Float32Array(29);
    await ensureMannequin();
    for (let wait = 0; wait < 100 && S.mannequinLoading; ++wait) await new Promise((r) => setTimeout(r, 100));
    if (!alive()) return null;
    const textured = renderer.beginSkinTex(Kn, Math.max(VW, VH) > 2600 ? 2048 : 1024);
    const mouth = mouthSkin(m, S.rest), dsum = dm._exprSum, dholder = {model: dm};
    cam[25] = d.focal; cam[26] = d.focal_y ?? d.focal; cam[27] = d.centre?.[0] ?? d.width / 2; cam[28] = d.centre?.[1] ?? d.height / 2;
    for (let k = 0; k < Kn; ++k) {
      if (!alive()) return null;
      const f = keys[k];
      await new Promise((res) => { clipVideo.onseeked = res; clipVideo.currentTime = Math.min(f / take.fps + 0.012, clipVideo.duration - 1e-3); });
      ctx.drawImage(clipVideo, 0, 0, VW, VH);
      const image = ctx.getImageData(0, 0, VW, VH).data;
      dsum.fill(0);
      const e = take.frames[f].e;
      for (let j = 0; j < act.length; ++j) HeadRig.prototype._accumulate.call(dholder, dsum, act[j], e[j] + n0[j]);
      const g = d.gaze[f];
      dm.setJointRotation(2, -g[1], g[0], 0); dm.setJointRotation(3, -g[1], g[0], 0);
      dm.computeVertices(verts);
      const p = d.pose[f];
      for (let i = 0; i < 9; ++i) cam[13 + i] = p[i];
      cam[22] = p[9]; cam[23] = p[10]; cam[24] = p[11];
      const slice = bank.subarray(k * V * 4, (k + 1) * V * 4);
      mapFrame(m, verts, cam, [d.width, d.height], null, 0, image, VW, VH, slice, scratch, mouth);
      if (textured) { renderer.bakeSkinTex(k, canvas, scratch.px, scratch.py, VW, VH, slice); renderer.bakeEyeTex(k, scratch.px, scratch.py, VW, VH, slice, verts); }
      say(`Mapeando o vídeo na malha: quadro-chave ${k + 1} de ${Kn}`, 0.1 + 0.9 * (k + 1) / Kn);
      await new Promise((r) => setTimeout(r, 0));
    }
    if (!alive()) return null;
    finishSkinMap(skin, bank, Kn, 0, mouth, textured, false);
    skin.source = 'video'; skin.sourceName = name; skin.texDesc = desc; skin.texKeys = keys;
    if (S.rig) S.rig.dirty = true;
    updateSkinMix();
    return {keys: Kn, frames: F, textured: skin.textured};
  } finally {
    skin.mapping = false;
    clipVideo.removeAttribute('src'); clipVideo.load();
  }
}

const gzip = async (bytes) => new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer());
const gunzip = async (res) => new Uint8Array(await new Response(res.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());

/**
 * Keeps the texture made from another video with the project (avatars/<id>/textura_expressoes): the key frames as
 * they are in the renderer, what each did to the face, and the same per vertex. meta.json goes last: it is what
 * says the set is whole. Opening the project reads it back instead of asking for the video again.
 */
async function saveExpressionTexture(say = () => {}) {
  const skin = S.skin, st = renderer.skinTex, id = S.avatar.id;
  if (!skin || skin.source !== 'video' || !st || !skin.texDesc) return false;
  const stamp = Date.now().toString(36), K = skin.K;
  const put = (name, body) => api(`/api/avatars/${id}/exprtex/${name}`, {method: 'PUT', headers: {'Content-Type': 'application/octet-stream', 'X-Stamp': stamp}, body});
  for (let k = 0; k < K; ++k) {
    await put(`layer_${String(k).padStart(3, '0')}.bin.gz`, await gzip(renderer.readSkinLayer(k)));
    say(`Guardando a textura no projeto: quadro-chave ${k + 1} de ${K}`, (k + 1) / (K + 2));
  }
  await put('bank.bin.gz', await gzip(skin.bank));
  await put('desc.bin', new Uint8Array(skin.texDesc.buffer, skin.texDesc.byteOffset, skin.texDesc.byteLength));
  const {meta} = S.bank;
  await put('meta.json', JSON.stringify({version: 1, stamp, active: true, name: skin.sourceName || 'vídeo', K, size: st.size, vertices: skin.V,
    regions: meta.regions.length, probes: meta.probes, keys: skin.texKeys || [], saved: new Date().toISOString()}));
  skin.saved = true;
  return true;
}

/** The texture kept by saveExpressionTexture, back on the face. False when the project has none (or not a whole one). */
async function loadExpressionTexture() {
  const skin = S.skin, id = S.avatar?.id;
  if (!skin || !skin.mem0 || !S.bank || skin.mapping) return false;
  if (skin.bank) return true;                                // already on the face (the take was set again)
  let info;
  try { info = await (await fetch(`/api/avatars/${id}/exprtex/meta.json`)).json(); } catch (_) { return false; }
  const {meta} = S.bank, m = S.model, V = m.numVertices;
  if (!info || !info.active || info.version !== 1 || info.vertices !== V || info.regions !== meta.regions.length || info.probes !== meta.probes || !(info.K > 0)) return false;
  const alive = () => S.avatar?.id === id && S.skin === skin;
  skin.mapping = true;
  try {
    const K = info.K, get = (name) => api(`/api/avatars/${id}/exprtex/${name}`);
    const bank = await gunzip(await get('bank.bin.gz'));
    const desc = new Float64Array(await (await get('desc.bin')).arrayBuffer());
    if (bank.length !== K * V * 4 || desc.length !== K * meta.regions.length * meta.probes * 3) return false;
    await ensureMannequin();
    for (let wait = 0; wait < 100 && S.mannequinLoading; ++wait) await new Promise((r) => setTimeout(r, 100));
    if (!alive() || !renderer.beginSkinTex(K, info.size)) return false;
    for (let k = 0; k < K; ++k) {
      const bytes = await gunzip(await get(`layer_${String(k).padStart(3, '0')}.bin.gz`));
      if (!alive()) return false;
      if (!renderer.loadSkinLayer(k, bytes)) { renderer.dropSkinTex(); return false; }
      if (S.screen === 'project' && !TL.playing) setStatus(`Lendo a textura com expressões guardada no projeto: ${k + 1} de ${K}.`);
    }
    finishSkinMap(skin, bank, K, 0, mouthSkin(m, S.rest), true, false);
    skin.source = 'video'; skin.sourceName = info.name; skin.texDesc = desc; skin.texKeys = info.keys; skin.saved = true;
    if (S.rig) S.rig.dirty = true;
    updateSkinMix();
    syncTextureButtons();
    if (S.screen === 'project' && !TL.playing) setStatus(`Textura com expressões de ${info.name}: ${K} quadros-chave, guardada no projeto.`);
    return true;
  } catch (err) {
    console.warn('loadExpressionTexture', err);
    renderer.dropSkinTex();
    return false;
  } finally { skin.mapping = false; }
}

/** The face goes back to the project's own clip; the other video's texture stays on disk, marked as not in use. */
async function backToClipTexture() {
  const id = S.avatar.id;
  try {
    const info = await (await fetch(`/api/avatars/${id}/exprtex/meta.json`)).json();
    if (info && info.active) await api(`/api/avatars/${id}/exprtex/meta.json`, {method: 'PUT', headers: {'Content-Type': 'application/octet-stream', 'X-Stamp': info.stamp || ''}, body: JSON.stringify({...info, active: false})});
  } catch (_) { /* none kept */ }
  await mapClipTexture(true);
  syncTextureButtons();
}

/** Step 3, "Textura com expressões de outro vídeo": pick the video, track it (a video already tracked is read at once), map it. */
async function pickExpressionVideo() {
  const input = document.createElement('input');
  input.type = 'file'; input.accept = 'video/*';
  input.onchange = async () => {
    const file = input.files?.[0];
    if (!file || !S.avatar) return;
    const note = $('note'), began = performance.now(), job = `tex-${Date.now().toString(36)}`;
    const say = (label, fraction) => { note.className = 'note center'; note.hidden = false; note.innerHTML = progressHtml(label, file.name, fraction ?? null, (performance.now() - began) / 1000); };
    const done = (html) => { note.className = 'note'; note.hidden = false; note.innerHTML = `${html}<div class="row"><button class="btn" id="noteClose">Fechar</button></div>`; $('noteClose').onclick = () => showNote(); };
    const url = URL.createObjectURL(file);
    let finished = false;
    S.busy = true;
    try {
      if (!S.status?.gnmPrediction) throw new Error('O vídeo é rastreado pelo GNM Prediction, que ainda não está instalado. Instale em Configurações.');
      say('Enviando o vídeo para o GNM Prediction');
      (async () => {
        while (!finished) {
          try { const res = await fetch(`/api/jobs/${job}`); if (res.ok && !finished) { const j = await res.json(); say(`${j.label}${j.total ? ` (${Math.min(j.done + 1, j.total)} de ${j.total})` : ''}`, j.fraction); } } catch (_) { /* keep waiting */ }
          await new Promise((r) => setTimeout(r, 700));
        }
      })();
      const probe = document.createElement('video');
      probe.preload = 'metadata'; probe.src = url;
      await new Promise((res) => { probe.onloadedmetadata = res; probe.onerror = res; });
      const form = new FormData();
      form.append('video', file, file.name); form.append('duration', String(probe.duration || 0)); form.append('job', job);
      const take = await (await api('/api/driver/gnm', {method: 'POST', body: form})).json();
      finished = true;
      S.busy = false;
      const r = await mapVideoTexture(take, url, file.name, say);
      let kept = false;
      if (r && r.textured) { try { kept = await saveExpressionTexture(say); } catch (err) { console.warn('saveExpressionTexture', err); } }
      if (r) done(`<h3>Textura com expressões</h3><p>O rosto agora veste <b>${file.name}</b>: ${r.keys} quadros-chave escolhidos entre ${r.frames}, cada um na expressão em que foi filmado. Mexa nos controles ou reproduza: as rugas vêm do quadro do vídeo com a expressão mais próxima.</p>` +
        `<p>Para gravar o resultado: <b>Exportar a textura animada</b>, nesta mesma etapa. ${kept ? 'A textura ficou guardada no projeto: ao reabrir, ela volta sozinha.' : 'Não consegui guardar a textura no projeto: ao reabrir, escolha o vídeo de novo.'}</p>`);
      else showNote();
      syncTextureButtons();
    } catch (err) {
      finished = true;
      done(`<p class="error">${err.message}</p>`);
    } finally { finished = true; S.busy = false; URL.revokeObjectURL(url); }
  };
  input.click();
}

function syncTextureButtons() {
  const skin = S.skin, mapped = !!(skin && skin.bank && renderer.skinTex);
  $('texAnimBtn').disabled = !mapped;
  $('texAnimBtn').title = mapped ? '' : 'A textura do vídeo ainda não foi mapeada na malha deste projeto';
  $('texExprBtn').disabled = !(skin && skin.mem0 && S.bank);
  $('texExprBtn').title = $('texExprBtn').disabled ? 'Só para projetos criados de um clipe com o GNM Prediction' : '';
  $('texBackBtn').hidden = !(skin && skin.source === 'video');
}

/**
 * "Exportar a textura animada": the skin's texture in GNM's UV layout, one picture per frame of the timeline, as
 * the stage mixes it for the expression of each frame. Encoded on the server like the other videos.
 */
async function exportTextureVideo() {
  if (!S.rig || S.busy || !renderer.skinTex) return;
  const {say, done} = exportNote();
  const fps = TL.take?.fps || 30, frames = Math.max(1, Math.round(TL.duration * fps));
  const job = `tex-${Date.now().toString(36)}`, began = performance.now(), keep = TL.t, size = renderer.skinTex.size;
  stopPlayback();
  S.busy = true;
  try {
    const wide = size * 2, out = document.createElement('canvas'); out.width = wide; out.height = size;
    const ctx = out.getContext('2d'), img = ctx.createImageData(wide, size);
    let batch = new FormData(), inBatch = 0, poster = null;
    for (let f = 0; f < frames; ++f) {
      TL.t = Math.min(f / fps, TL.duration);
      applyTimeline();
      if (S.rig.dirty) evaluatePose();
      const px = renderer.renderSkinUV();
      for (let y = 0; y < size; ++y) img.data.set(px.subarray((size - 1 - y) * wide * 4, (size - y) * wide * 4), y * wide * 4);   // the picture's first row is the top of the map
      ctx.putImageData(img, 0, 0);
      const jpg = await new Promise((res) => out.toBlob(res, 'image/jpeg', 0.96));
      if (!poster) poster = jpg;
      batch.append('frames', jpg, `${String(f).padStart(6, '0')}.jpg`);
      if (++inBatch === 12 || f === frames - 1) {
        batch.append('job', job);
        await api('/api/exports/frames', {method: 'POST', body: batch});
        batch = new FormData(); inBatch = 0;
        say(progressHtml('Gravando a textura animada, quadro a quadro', `quadro ${f + 1} de ${frames} · mapa de ${wide} × ${size} px`, (f + 1) / frames, (performance.now() - began) / 1000));
        await new Promise(requestAnimationFrame);
      }
    }
    const form = new FormData();
    form.append('job', job); form.append('fps', String(fps)); form.append('name', `${S.avatar.id}_textura_animada`);
    const r = await (await api('/api/exports/encode', {method: 'POST', body: form})).json();
    if (r.video) saveFromUrl(r.url, `${S.avatar.id}_textura_animada.mp4`);
    // the head made to wear it: one material, its UVs in this texture's layout, and the script that opens both in Blender
    let mesh = null;
    try {
      say(progressHtml('Gravando a malha que veste a textura animada', 'glTF com a animação, um material só e o script do Blender', null, (performance.now() - began) / 1000));
      const g = new FormData();
      g.append('poster', poster, 'poster.jpg'); g.append('movie', r.video ? `${S.avatar.id}_textura_animada.mp4` : ''); g.append('frames', String(r.frames));
      mesh = await (await api(`/api/avatars/${S.avatar.id}/export/animated-texture-glb`, {method: 'POST', body: g})).json();
    } catch (err) { console.warn('animated-texture-glb', err); }
    done(`<h3>Textura animada exportada</h3><p>${r.frames} quadros a ${r.fps} fps = <b>${r.seconds} s</b>, um quadro por quadro da linha do tempo (${wide} × ${size} px). Metade esquerda: a pele no layout UV do GNM. Metade direita: olhos, dentes com gengiva e língua, como o clipe os mostrou.</p>` +
      `<p>${r.video ? 'O vídeo foi baixado e também está em' : 'Sem codificador de vídeo instalado: os quadros estão em'} <b>${r.path}</b></p>` +
      (mesh ? `<p><b>No Blender:</b> Scripting &gt; Open &gt; <b>${mesh.script}</b> &gt; Run Script. Ele abre <b>${mesh.glb.split(/[\\/]/).pop()}</b> (a malha animada com um material só, já nas coordenadas desta textura) e liga o vídeo nela.</p>` +
        '<p>Esta textura só serve nessa malha. A malha do botão "Exportar para o Blender com a textura" usa outro layout (só a pele) e nela olhos e boca ficam errados.</p>'
        : '<p class="error">Não consegui gravar a malha para esta textura. Sem ela, olhos e boca ficam errados no Blender: a malha comum usa outro layout.</p>'));
  } catch (err) {
    done(`<p class="error">${err.message}</p>`);
  } finally {
    TL.t = keep; applyTimeline();
    S.busy = false;
  }
}

/**
 * Projects the key frames of the avatar's own clip onto the tracked mesh (skinmap.js), in the background, on a
 * video element of its own: the clip on screen and the timeline are not touched. Runs once per project a session.
 */
/** Key frames for the eyes alone, on top of a project's own: see mapClipTexture. Returns {frames: the added frames,
    desc: what every key frame (the project's, then the added) does to the probes of each region, or null when the
    project's own already cover the eyes}. */
function eyeKeys(take, keys) {
  const none = {frames: [], desc: null};
  if (!S.bank || !take?.frames?.length) return none;
  const {meta, probes} = S.bank, R = meta.regions.length, P = meta.probes, D = P * 3, W = R * D, F = take.frames.length, act = take.active;
  const eyes = meta.regions.map((name, r) => (/eye/.test(name) ? r : -1)).filter((r) => r >= 0);
  if (!eyes.length) return none;
  const m = S.model, sum = new Float32Array(m.numVertices * 3), holder = {model: m}, all = new Float64Array(F * W);
  for (let f = 0; f < F; ++f) {
    sum.fill(0);
    const e = take.frames[f].e;
    for (let k = 0; k < act.length; ++k) if (e[k]) HeadRig.prototype._accumulate.call(holder, sum, act[k], e[k]);
    for (let r = 0; r < R; ++r) for (let p = 0; p < P; ++p) { const v = probes[r * P + p] * 3, o = (f * R + r) * D + p * 3; all[o] = sum[v]; all[o + 1] = sum[v + 1]; all[o + 2] = sum[v + 2]; }
  }
  const dist = (a, b, r) => { let d = 0; const oa = (a * R + r) * D, ob = (b * R + r) * D; for (let i = 0; i < D; ++i) { const x = all[oa + i] - all[ob + i]; d += x * x; } return Math.sqrt(d / P); };
  const chosen = [...keys], added = [];
  for (const r of eyes) {
    for (let turn = 0; turn < 2; ++turn) {
      let best = -1, bestD = 0;
      const nearest = new Float64Array(F);
      for (let f = 0; f < F; ++f) {
        let d = Infinity;
        for (const k of chosen) d = Math.min(d, dist(f, k, r));
        nearest[f] = d;
        if (d > bestD) { bestD = d; best = f; }
      }
      const usual = [...nearest].sort((a, b) => a - b)[Math.floor(F / 2)];
      // Worth a key frame of its own: the lid's probes are, on average, over 0.6 mm from where any key frame has
      // them, and clearly further than frames usually are.
      if (best < 0 || bestD < 0.0006 || bestD < 3 * usual) break;
      chosen.push(best); added.push(best);
    }
  }
  if (!added.length) return none;
  const desc = new Float64Array(chosen.length * W);
  chosen.forEach((f, k) => desc.set(all.subarray(f * W, (f + 1) * W), k * W));
  return {frames: added, desc};
}

async function mapClipTexture(again = false) {
  const skin = S.skin, take = TL.take, clip = take?.clip, id = S.avatar?.id;
  const keys = S.bank?.meta.sourceFrames || S.avatar?.info?.fit?.bank?.sourceFrames;
  if (!skin || (skin.bank && !again) || skin.mapping || !clip?.cameras?.length || clip.cameras[0].length < 29 || !keys?.length || !skin.mem) return;
  if (keys.length !== S.bank.meta.frames || keys.some((f) => f >= take.frames.length)) return;
  skin.mapping = true;
  const began = performance.now();
  const alive = () => S.avatar?.id === id && S.skin === skin && TL.take === take;
  const m = S.model, V = m.numVertices, fps = take.fps;
  // The key frames were chosen for the whole face, and a blink is a small thing in a whole face: often none of them
  // has the eyes closed, and then a closed lid has no picture of its own and comes out as a smooth guess. So each
  // eye gets key frames of its own as well: the frames where that eye is furthest, in pose, from every key frame
  // there is (eyeKeys). The skin then picks among all of them by its own measure (texDesc), as a texture from
  // another video does; the Gaussians keep the project's key frames.
  const extra = eyeKeys(take, keys);
  const allKeys = keys.concat(extra.frames), K = allKeys.length;
  const clipVideo = document.createElement('video');
  clipVideo.muted = true; clipVideo.preload = 'auto'; clipVideo.playsInline = true;
  try {
    clipVideo.src = `/api/avatars/${id}/clip?map=1`;
    await new Promise((res, rej) => { clipVideo.onloadeddata = res; clipVideo.onerror = () => rej(new Error('clip')); });
        const W = clipVideo.videoWidth, H = clipVideo.videoHeight;
    const canvas = document.createElement('canvas'); canvas.width = W; canvas.height = H;
    const ctx = canvas.getContext('2d', {willReadFrequently: true});
    const bank = new Uint8Array(K * V * 4), verts = new Float32Array(V * 3), scratch = {};
    const eyeVerts = new Float32Array(V * 3), eyeSlice = new Uint8Array(V * 4), eyeScratch = {};
    // The same frames also go, pixel for pixel, into a texture in GNM's UV layout (the renderer's skin texture):
    // the vertices alone hold one colour every millimetre or two, the texture holds the clip's own resolution.
    await ensureMannequin();
    for (let wait = 0; wait < 100 && S.mannequinLoading; ++wait) await new Promise((r) => setTimeout(r, 100));
    if (!alive()) return;
    const textured = renderer.beginSkinTex(K, Math.max(W, H) > 2600 ? 2048 : 1024);
    const mouth = mouthSkin(m, S.rest);
    const refined = S.refine && S.refine.take === take ? S.refine : null;
    let seen = 0;
    for (let k = 0; k < K; ++k) {
      if (!alive()) return;
      let f = allKeys[k];
      // The frame the browser really hands over, where it tells: a decoder may stop one frame short of a seek, and a
      // mesh of one frame under the picture of another paints lids and outlines in the wrong place.
      let shown = null;
      const told = clipVideo.requestVideoFrameCallback ? new Promise((res) => { clipVideo.requestVideoFrameCallback((_, meta) => { shown = meta.mediaTime; res(); }); setTimeout(res, 400); }) : null;
      await new Promise((res) => { clipVideo.onseeked = res; clipVideo.currentTime = Math.min((f + 0.5) / fps, clipVideo.duration - 1e-3); });
      if (told) await told;
      if (!alive()) return;
      if (shown != null) { const g = clamp(Math.round(shown * fps), 0, take.frames.length - 1); if (g !== f) { f = g; skin.moved = (skin.moved || 0) + 1; } skin.told = (skin.told || 0) + 1; }
      ctx.drawImage(clipVideo, 0, 0, W, H);
      const image = ctx.getImageData(0, 0, W, H).data;
      // the mesh as it was on that frame; the rig goes straight back to the frame on stage, within this same task
      applySample(S.rig, take.active, take.frames[f], null, 0, {expression: true, head: true, gaze: true});
      S.rig.compute(verts);
      applyTimeline(); S.rig.dirty = true;
      const cam = (refined ? refined.cams : clip.cameras)[f];
      const slice = bank.subarray(k * V * 4, (k + 1) * V * 4);
      seen += mapFrame(m, verts, cam, [clip.width, clip.height], refined?.px || null, f * V, image, W, H, slice, scratch, mouth);
      if (textured) {
        renderer.bakeSkinTex(k, canvas, scratch.px, scratch.py, W, H, slice);
        // The eyeballs once more, each turned as GNM Prediction fitted it on this frame (clip.eyes), not by the
        // stage's gaze, which is counted from the base frame for the sake of the Gaussians. Posed this way the
        // iris of the mesh is under the iris the frame shows, and that is how the exported head turns its eyes.
        const turned = clip.eyes?.[f];
        if (turned && turned.length >= 6) {
          applySample(S.rig, take.active, take.frames[f], null, 0, {expression: true, head: true, gaze: false});
          S.rig.compute(eyeVerts);
          applyTimeline(); S.rig.dirty = true;
          turnEyeballs(m, eyeVerts, turned);
          mapFrame(m, eyeVerts, cam, [clip.width, clip.height], refined?.px || null, f * V, image, W, H, eyeSlice, eyeScratch, mouth);
          renderer.bakeEyeTex(k, eyeScratch.px, eyeScratch.py, W, H, eyeSlice, eyeVerts);
        } else renderer.bakeEyeTex(k, scratch.px, scratch.py, W, H, slice, verts);
      }
      if (S.screen === 'project' && onOwnClip() && !TL.playing) setStatus(`Mapeando a textura do vídeo na malha: quadro-chave ${k + 1} de ${K}.`);
      await new Promise((r) => setTimeout(r, 0));
    }
    if (!alive()) return;
    const baseKey = Math.max(0, keys.indexOf(S.avatar.info?.fit?.base ?? keys[0]));
    finishSkinMap(skin, bank, K, baseKey, mouth, textured, true);
    skin.source = 'clip'; skin.texDesc = extra.desc; skin.texKeys = allKeys; skin.eyeKeys = extra.frames;
    if (!extra.desc) renderer.texSel = renderer.texW = null;
    skin.ms = Math.round(performance.now() - began); skin.seen = Math.round(seen / K);
    updateSkinMix();
    syncTextureButtons();
    if (S.screen === 'project' && onOwnClip() && !TL.playing) setStatus(`Textura do vídeo mapeada na malha: ${K} quadros-chave.`);
  } catch (err) {
    console.warn('mapClipTexture', err);
  } finally {
    skin.mapping = false;
    clipVideo.removeAttribute('src'); clipVideo.load();
  }
}

/**
 * Gaussians on skin the photo cannot be trusted at are thinned out by that trust: the smooth skin under them
 * shows instead of a colour that belongs to something else.
 */
function fadeUntrusted(model, sections, trust, reach, skin, coverage) {
  const V = model.numVertices, {rgba, flags, bind_idx: bi, bind_w: bw} = sections;
  const relief0 = coverage ? coverage.on_mesh : Infinity, relief1 = coverage ? coverage.on_mesh + coverage.relief : Infinity;
  let faded = 0;
  for (let i = 0, n = flags.length; i < n; ++i) {
    if (flags[i] !== 0) continue;                            // eyes, mouth, hair and the made-up back of the head are not skin
    let t = 0, w = 0, cr = 0, cg = 0, cb = 0;                // where there is no skin under them, they stay as they are
    for (let k = 0; k < 4; ++k) {
      const wk = bw[i * 4 + k], v = bi[i * 4 + k];
      if (wk <= 0 || v >= V) continue;
      t += wk * (reach[v] ? trust[v] : 1); w += wk;
      cr += wk * skin[v * 3]; cg += wk * skin[v * 3 + 1]; cb += wk * skin[v * 3 + 2];
    }
    if (w < 0.6) continue;
    t /= w;
    if (t > 0.98) continue;
    if (i >= relief0 && i < relief1) {
      // What hangs off the outline of the mesh is hair and beard, which must stay, or a fringe of the backdrop the
      // matte let through, which must go. Hair is dark; a fringe is neither dark nor the colour of the head beside it.
      const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2], sum = r + g + b + 1e-3, ref = cr + cg + cb + 1e-6;
      const off = Math.abs(r / sum - cr / ref) + Math.abs(g / sum - cg / ref) + Math.abs(b / sum - cb / ref);
      if (sum < 135 || off < 0.12) continue;
    }
    // all or nothing, within a narrow band: half-faded Gaussians along an outline read as loose specks
    const k = Math.min(1, Math.max(0, (t - 0.35) / 0.3));
    rgba[i * 4 + 3] = Math.round(rgba[i * 4 + 3] * k * k * (3 - 2 * k)); faded++;
  }
  return faded;
}

/**
 * For the vertices around the mouth, the colour of the avatar's own skin next to each one (its photographed Gaussians,
 * not the synthetic ones). The lips and their lining are drawn as mesh under the splats; under a light from the side
 * one lip colour for the whole mouth shows as a pale stain on the dark side, the local colour does not.
 */
function localLipColours(model, rest, sections, fallback) {
  const V = model.numVertices, comp = model.componentId, region = model.regionId, pos = sections.pos, rgba = sections.rgba, flags = sections.flags;
  if (!pos || !rgba || !flags || !region) return null;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let v = 0; v < V; ++v) {
    if (comp[v] !== 0 || (region[v] !== 17 && region[v] !== 18)) continue;
    for (let k = 0; k < 3; ++k) { lo[k] = Math.min(lo[k], rest[v * 3 + k]); hi[k] = Math.max(hi[k], rest[v * 3 + k]); }
  }
  if (!isFinite(lo[0])) return null;
  const pad = 0.02, cell = 0.004, reach = 0.012;
  for (let k = 0; k < 3; ++k) { lo[k] -= pad; hi[k] += pad; }
  lo[2] -= 0.03;                                             // the lining runs back into the mouth
  const nx = Math.ceil((hi[0] - lo[0]) / cell), ny = Math.ceil((hi[1] - lo[1]) / cell), nz = Math.ceil((hi[2] - lo[2]) / cell);
  const grid = new Map();
  for (let i = 0, n = flags.length; i < n; ++i) {
    if (flags[i] !== 0 || rgba[i * 4 + 3] < 128) continue;   // photographed skin only, and solid enough to have a colour
    const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
    if (x < lo[0] || x > hi[0] || y < lo[1] || y > hi[1] || z < lo[2] || z > hi[2]) continue;
    const key = (Math.floor((x - lo[0]) / cell) * ny + Math.floor((y - lo[1]) / cell)) * nz + Math.floor((z - lo[2]) / cell);
    let list = grid.get(key);
    if (!list) grid.set(key, list = []);
    list.push(i);
  }
  const out = new Float32Array(V * 3), fb = fallback || [0.6, 0.3, 0.3], span = Math.ceil(reach / cell);
  for (let v = 0; v < V; ++v) {
    const x = rest[v * 3], y = rest[v * 3 + 1], z = rest[v * 3 + 2];
    out[v * 3] = fb[0]; out[v * 3 + 1] = fb[1]; out[v * 3 + 2] = fb[2];
    if (comp[v] !== 0 || x < lo[0] || x > hi[0] || y < lo[1] || y > hi[1] || z < lo[2] || z > hi[2]) continue;
    const cx = Math.floor((x - lo[0]) / cell), cy = Math.floor((y - lo[1]) / cell), cz = Math.floor((z - lo[2]) / cell);
    let r = 0, g = 0, b = 0, w = 0;
    for (let ix = cx - span; ix <= cx + span; ++ix) for (let iy = cy - span; iy <= cy + span; ++iy) for (let iz = cz - span; iz <= cz + span; ++iz) {
      if (ix < 0 || iy < 0 || iz < 0 || ix >= nx || iy >= ny || iz >= nz) continue;
      const list = grid.get((ix * ny + iy) * nz + iz);
      if (!list) continue;
      for (const i of list) {
        const dx = pos[i * 3] - x, dy = pos[i * 3 + 1] - y, dz = pos[i * 3 + 2] - z, d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > reach * reach) continue;
        const k = 1 / (d2 + 4e-6);                           // the nearest skin counts most
        r += rgba[i * 4] * k; g += rgba[i * 4 + 1] * k; b += rgba[i * 4 + 2] * k; w += k;
      }
    }
    if (w > 0) { out[v * 3] = r / w / 255; out[v * 3 + 1] = g / w / 255; out[v * 3 + 2] = b / w / 255; }
  }
  return out;
}

/**
 * Avatars built before the lip fix gave the lips one colour for the whole mouth: the paint on their inner margin, and
 * the samples that fill what the camera saw edge-on at the corners. On a face lit from the side that colour is the lit
 * half's, and on the dark half it shows as a pale stain right beside the mouth. Here each of those Gaussians takes the
 * colour of the photographed skin next to it. Returns how many were repainted.
 */
function repairLipSeam(model, rest, sections, coverage) {
  const V = model.numVertices, comp = model.componentId, region = model.regionId;
  const pos = sections.pos, rgba = sections.rgba, flags = sections.flags, bi = sections.bind_idx, bw = sections.bind_w;
  if (!pos || !rgba || !flags || !region) return 0;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let v = 0; v < V; ++v) {
    if (comp[v] !== 0 || (region[v] !== 17 && region[v] !== 18)) continue;
    for (let k = 0; k < 3; ++k) { lo[k] = Math.min(lo[k], rest[v * 3 + k]); hi[k] = Math.max(hi[k], rest[v * 3 + k]); }
  }
  if (!isFinite(lo[0])) return 0;
  for (let k = 0; k < 3; ++k) { lo[k] -= 0.015; hi[k] += 0.015; }
  // The file holds the photographed pixels first, then the relief, the under-layer and the fill samples.
  const photographed = coverage ? coverage.on_mesh : Infinity;
  const fill0 = coverage ? coverage.on_mesh + coverage.relief + coverage.under_layer : -1, fill1 = coverage ? fill0 + coverage.densified : -1;
  const inside = [], count = new Map();
  for (let i = 0, n = flags.length; i < n; ++i) {
    if (flags[i] !== 0) continue;
    const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
    if (x < lo[0] || x > hi[0] || y < lo[1] || y > hi[1] || z < lo[2] || z > hi[2]) continue;
    inside.push(i);
    const key = (rgba[i * 4] << 16) | (rgba[i * 4 + 1] << 8) | rgba[i * 4 + 2];
    count.set(key, (count.get(key) || 0) + 1);
  }
  let top = -1, most = 0, second = 0;
  for (const [key, n] of count) { if (n > most) { second = most; most = n; top = key; } else if (n > second) second = n; }
  if (most < 300 || most < 4 * second) top = -1;             // no paint: photographed colours do not repeat like that
  const isPaint = (i) => top >= 0 && ((rgba[i * 4] << 16) | (rgba[i * 4 + 1] << 8) | rgba[i * 4 + 2]) === top;
  const byMouth = (i) => {                                   // bound to the lips or to the skin that rolls into the mouth
    if (!bi || !bw) return false;
    let best = 0, v = -1;
    for (let k = 0; k < 4; ++k) if (bw[i * 4 + k] > best) { best = bw[i * 4 + k]; v = bi[i * 4 + k]; }
    return v >= 0 && v < V && comp[v] === 0 && (region[v] === 17 || region[v] === 18 || region[v] === 255);
  };
  const cell = 0.003, ny = Math.ceil((hi[1] - lo[1]) / cell) + 1, nz = Math.ceil((hi[2] - lo[2]) / cell) + 1;
  const grid = new Map(), paint = [], fill = [];
  for (const i of inside) {
    if (isPaint(i)) { paint.push(i); continue; }
    if (i >= fill0 && i < fill1) { if (byMouth(i)) fill.push(i); continue; }
    if (i >= photographed) continue;                         // the reference is what the camera photographed
    const key = (Math.floor((pos[i * 3] - lo[0]) / cell) * ny + Math.floor((pos[i * 3 + 1] - lo[1]) / cell)) * nz + Math.floor((pos[i * 3 + 2] - lo[2]) / cell);
    let list = grid.get(key);
    if (!list) grid.set(key, list = []);
    list.push(i);
  }
  const nearby = (i, out) => {                               // the photographed skin next to Gaussian i: 3 mm, then 6, then 12
    const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
    const cx = Math.floor((x - lo[0]) / cell), cy = Math.floor((y - lo[1]) / cell), cz = Math.floor((z - lo[2]) / cell);
    for (const span of [1, 2, 4]) {
      let r = 0, g = 0, b = 0, w = 0;
      const reach = span * cell;
      for (let ix = cx - span; ix <= cx + span; ++ix) for (let iy = cy - span; iy <= cy + span; ++iy) for (let iz = cz - span; iz <= cz + span; ++iz) {
        const list = grid.get((ix * ny + iy) * nz + iz);
        if (!list) continue;
        for (const j of list) {
          const dx = pos[j * 3] - x, dy = pos[j * 3 + 1] - y, dz = pos[j * 3 + 2] - z, d2 = dx * dx + dy * dy + dz * dz;
          if (d2 > reach * reach) continue;
          const k = 1 / (d2 + 1e-6);
          r += rgba[j * 4] * k; g += rgba[j * 4 + 1] * k; b += rgba[j * 4 + 2] * k; w += k;
        }
      }
      if (w > 0) { out[0] = r / w; out[1] = g / w; out[2] = b / w; return true; }
    }
    return false;
  };
  const changes = [], c = [0, 0, 0];
  for (const i of paint) if (nearby(i, c)) changes.push(i, Math.round(c[0]), Math.round(c[1]), Math.round(c[2]));
  for (const i of fill) {                                    // only where the fill is clearly paler than the skin beside it
    if (!nearby(i, c)) continue;
    const own = rgba[i * 4] + rgba[i * 4 + 1] + rgba[i * 4 + 2], ref = c[0] + c[1] + c[2];
    if (own > 1.3 * ref + 12) changes.push(i, Math.round(c[0] * 0.95), Math.round(c[1] * 0.95), Math.round(c[2] * 0.95));
  }
  for (let k = 0; k < changes.length; k += 4) { const i = changes[k]; rgba[i * 4] = changes[k + 1]; rgba[i * 4 + 1] = changes[k + 2]; rgba[i * 4 + 2] = changes[k + 3]; }
  return changes.length / 4;
}

function evaluatePose() {
  S.rig.compute(S.verts);
  S.deformer.update(S.verts);
  renderer.uploadPalette();
  S.rig.headRotation(renderer.headRot);
  renderer.updateMesh(S.verts);
  if (S.bank) updateBank();
  updateSkinMix();
  if (S.lids) renderer.eyeFade = S.lids.map(lidFade);
  S.poseVersion++;
}

/** Upper/lower lid vertices per eye, to fade the eyeball splats out as the lid closes over them. */
function lidProbes() {
  const pairs = [[1164, 1183], [7406, 7311]];              // GNM vertices: middle of the upper and lower lid, left eye and right eye
  return pairs.map(([up, lo]) => {
    const d = [0, 1, 2].map((k) => S.rest[up * 3 + k] - S.rest[lo * 3 + k]);
    const a0 = Math.hypot(...d) || 1e-4;
    return {up, lo, a0};
  });
}

function lidFade(p) {
  if (!p) return 0;
  const v = S.verts;
  const a = Math.hypot(v[p.up * 3] - v[p.lo * 3], v[p.up * 3 + 1] - v[p.lo * 3 + 1], v[p.up * 3 + 2] - v[p.lo * 3 + 2]);
  const closure = clamp(1 - a / p.a0, 0, 1);
  return smoothstep(clamp((closure - 0.62) / 0.28, 0, 1));
}

/** Renders one frame and resolves once it was drawn with a fresh sort. */
function renderSorted(view, proj, mode) {
  return new Promise((resolve) => {
    renderer.onSorted = () => { renderer.onSorted = null; renderer.render(view, proj, mode); resolve(); };
    renderer.sortWanted = false;
    renderer.requestSort(view);
    if (renderer.sortWanted) { /* a sort was in flight; ours is queued behind it */ }
  });
}

// ----------------------------------------------------------------------------
// Notes (empty state, registration)

function showNote(error) {
  const note = $('note');
  note.className = 'note';
  if (!S.avatar) {
    note.hidden = !error;
    if (error) { note.innerHTML = `<p class="error">${error}</p><div class="row"><button class="btn" id="noteClose">Fechar</button></div>`; $('noteClose').onclick = () => { note.hidden = true; }; }
    return;
  }
  if (!S.avatar.meta.registered) {
    note.innerHTML = `<h3>.ply importado, sem malha</h3>
      <p>Este splat aparece como veio: ainda não está preso à malha do GNM, então as etapas Rastrear, Refinar, Textura e Animar não valem para ele. Para um rosto animável, crie o projeto de um vídeo ou de uma foto.</p>
      <div class="row"><button class="btn" id="noteFlip">Virar de ponta-cabeça</button><button class="btn" id="noteClose">Fechar</button></div>
      ${error ? `<p class="error">${error}</p>` : ''}`;
    note.hidden = false;
    $('noteFlip').onclick = () => { camera.upSign *= -1; camera.version++; };
    $('noteClose').onclick = () => { note.hidden = true; };
    return;
  }
  note.hidden = true;
}

async function createDemo() {
  $('note').innerHTML = '<p>Gerando a cabeça de demonstração…</p>';
  try {
    const meta = await (await api('/api/avatars/demo', {method: 'POST'})).json();
    await refreshAvatars();
    await loadAvatar(meta.id);
  } catch (err) { showNote(err.message); }
}

async function importPly(file) {
  if (!file) return;
  const note = $('note');
  note.className = 'note center'; note.hidden = false;
  note.innerHTML = `<p>Importando ${file.name} (${(file.size / 1e6).toFixed(0)} MB)…</p>`;
  try {
    const form = new FormData();
    form.append('file', file); form.append('name', file.name.replace(/\.ply$/i, ''));
    const meta = await (await api('/api/avatars', {method: 'POST', body: form})).json();
    await refreshAvatars();
    await loadAvatar(meta.id);
  } catch (err) {
    showNote(`Não consegui importar: ${err.message}`);
  }
}

/** Portrait avatar from one photo: landmarks are found here, the splat is built on the server. */
/**
 * Avatar from a clip of one person going through expressions. The page decodes the frames, finds the face
 * in each and sends both; the server builds the avatar from the calmest frame and the appearance bank from
 * the rest. The clip's own performance comes back as a take.
 */
const minSec = (seconds) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;

/** One block for a long job: what is being done, how far along, and for how long. */
function progressHtml(title, detail, fraction, seconds, warning = '') {
  const pct = Math.round(100 * Math.min(Math.max(fraction, 0), 1));
  return `<h3>${title}</h3><p class="progress-line"><span>${detail}</span><span>${pct}% · ${minSec(seconds)}</span></p>` +
    `<div class="progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><i style="width:${pct}%"></i></div>` +
    (warning ? `<p class="error">${warning}</p>` : '');
}

/**
 * Sends the frames of a clip to the server and shows what the server is doing while it works: the step,
 * the frame within the step, one bar for the whole job, and the time. The server is asked every half
 * second; if it stops answering, or stops advancing, the note says for how long.
 */
async function submitClip(form, found, say, waiting = 'Enviando os quadros ao servidor') {
  const job = `clip-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
  form.append('job', job);
  const began = performance.now();
  let last = null, lastAnswer = performance.now(), finished = false;
  const draw = () => {
    if (finished) return;
    const seconds = (performance.now() - began) / 1000, silent = (performance.now() - lastAnswer) / 1000;
    if (!last) { say(progressHtml(waiting, `${found} quadros`, 0, seconds, silent > 20 ? `Sem resposta do servidor há ${Math.round(silent)} s. Veja se o Facial continua aberto.` : '')); return; }
    const detail = last.total ? `quadro ${Math.min(last.done + 1, last.total)} de ${last.total}` : 'em andamento';
    const warning = silent > 6 ? `Sem resposta do servidor há ${Math.round(silent)} s. Veja se o Facial continua aberto.`
      : last.idle > 45 ? `Esta etapa não avança há ${Math.round(last.idle)} s.` : '';
    say(progressHtml(last.step ? `Etapa ${last.step} de ${last.steps}: ${last.label}` : last.label, detail, last.fraction, seconds, warning));
  };
  const poll = async () => {
    while (!finished) {
      try {
        const res = await fetch(`/api/jobs/${job}`);
        if (res.ok) { last = await res.json(); lastAnswer = performance.now(); } else if (res.status === 404) lastAnswer = performance.now();
      } catch (_) { /* the warning in draw() covers a server that stopped answering */ }
      draw();
      await new Promise((r) => setTimeout(r, 500));
    }
  };
  draw();
  poll();
  try {
    return await (await api('/api/avatars/clip', {method: 'POST', body: form})).json();
  } finally {
    finished = true;
  }
}

/** A shot with several people: finds the faces, lets the person choose who to track, and makes one project per
    character, all of the same clip and grouped under the shot's name. The server tracks as many at the same time as
    the machine's processor allows. Returns false when only one face was found (the caller goes on as usual). */
async function createPeople(form, found, say, done) {
  const began = performance.now();
  const frames = new FormData();
  for (const f of form.getAll('frames')) frames.append('frames', f, f.name);
  const ticking = setInterval(() => say(progressHtml('Procurando os rostos do plano', `${found} quadros`, 0, (performance.now() - began) / 1000)), 500);
  let faces;
  try { faces = await (await api('/api/faces', {method: 'POST', body: frames})).json(); } finally { clearInterval(ticking); }
  if (faces.people.length < 2) return false;
  const chosen = await new Promise((resolve) => {
    say(`<h3>Encontrei ${faces.people.length} rostos neste plano</h3><p>Escolha quem rastrear. Cada pessoa vira um personagem do mesmo projeto, com a sua malha e a sua cor.</p>` +
      `<div class="people-pick">` + faces.people.map((q) => `<button class="person" data-person="${q.id}" aria-pressed="true" style="--who:${q.colour}"><img src="${q.picture}" alt=""><b>${q.label}</b></button>`).join('') + `</div>` +
      `<div class="row"><button class="btn primary" id="peopleGo">Rastrear os escolhidos</button><button class="btn" id="peopleNo">Cancelar</button></div>`);
    const note = $('note');
    note.className = 'note';
    for (const b of note.querySelectorAll('.person')) b.onclick = () => b.setAttribute('aria-pressed', String(b.getAttribute('aria-pressed') !== 'true'));
    $('peopleNo').onclick = () => resolve([]);
    $('peopleGo').onclick = () => resolve([...note.querySelectorAll('.person[aria-pressed="true"]')].map((b) => Number(b.dataset.person)));
  });
  if (!chosen.length) { showNote(); return true; }
  const people = faces.people.filter((q) => chosen.includes(q.id));
  const blocks = {};
  const draw = () => say(`<h3>Rastreando ${people.length} personagens</h3><p>${faces.fitSlots > 1 ? `Até ${faces.fitSlots} ao mesmo tempo nesta máquina.` : 'Um de cada vez nesta máquina.'}</p>` +
    people.map((q) => `<div class="person-job" style="--who:${q.colour}"><b>${q.label}</b>${blocks[q.id] || '<p>Na fila…</p>'}</div>`).join(''));
  const group = form.get('name');
  const results = await Promise.allSettled(people.map((q) => {
    const one = new FormData();
    for (const key of ['fps', 'name']) one.append(key, form.get(key));
    one.append('video', form.get('video'), form.get('video').name);
    one.append('faces', faces.token); one.append('person', String(q.id)); one.append('group', group);
    return submitClip(one, found, (html) => { blocks[q.id] = html; draw(); }, 'Na fila do rastreamento');
  }));
  const made = results.filter((r) => r.status === 'fulfilled').map((r) => r.value);
  const failed = results.map((r, i) => (r.status === 'rejected' ? `${people[i].label}: ${r.reason.message}` : null)).filter(Boolean);
  await refreshAvatars();
  if (made.length) {
    const first = made[0];
    await loadAvatar(first.id);
    try { setTake(await (await api(`/api/avatars/${first.id}/takes/${first.take}`)).json()); } catch { /* usable without it */ }
    $('optClipMesh').checked = true;
    await showAvatarClip(true);
  }
  done(`<h3>${made.length} personagens rastreados</h3><p>Todos do mesmo clipe, pelo GNM Prediction. Troque de personagem nos botões P1, P2… ao lado do nome do projeto. ` +
    `Em <b>Exportar › Vídeo do tracking</b> há a opção com todos juntos, cada malha na sua cor.</p>` +
    (failed.length ? `<p class="error">Não deu certo para: ${failed.map(escHtml).join('; ')}</p>` : ''));
  return true;
}

async function createFromClip(file, many = false) {
  if (!file) return;
  const note = $('note');
  const say = (html) => { note.className = 'note center'; note.hidden = false; note.innerHTML = html; };
  const done = (html) => { say(`${html}<div class="row"><button class="btn" id="noteClose">Fechar</button></div>`); note.className = 'note'; $('noteClose').onclick = () => showNote(); };
  const clip = document.createElement('video');
  clip.muted = true; clip.playsInline = true; clip.preload = 'auto';
  const url = URL.createObjectURL(file);
  try {
    say('<p>Abrindo o clipe…</p>');
    // The server finds and follows the face itself with Google's GNM Prediction (GLR, 729 points); the page only
    // hands over the frames.
    if (!S.status?.gnmPrediction) throw new Error('O clipe é rastreado pelo GNM Prediction, que ainda não está instalado. Instale em Configurações.');
    clip.src = url;
    await new Promise((res, rej) => { clip.onloadeddata = res; clip.onerror = () => rej(new Error('Não consegui abrir esse vídeo.')); });
    // One frame of the project for each frame of the clip, at the clip's own rate (clipfps.js); 24 when the browser
    // cannot tell. A long clip is read every n-th frame so that at most 300 are tracked.
    const fps = (await measureFps(clip)) || 24, maxFrames = 300;
    const count = Math.max(1, Math.round(clip.duration * fps)), stride = Math.ceil(count / maxFrames);
    const longest = Number(S.settings?.avatar_size) || 1280;  // Configurações: 1280, or 1920 to keep a Full HD clip whole
    const scale = Math.min(1, longest / Math.max(clip.videoWidth, clip.videoHeight));
    const c = document.createElement('canvas');
    c.width = Math.round(clip.videoWidth * scale); c.height = Math.round(clip.videoHeight * scale);
    const ctx = c.getContext('2d');
    const seek = (t) => new Promise((res) => { clip.onseeked = res; clip.currentTime = t; });
    const form = new FormData();
    const began = performance.now();
    let found = 0, n = 0;
    for (let f = 0; f < count; f += stride, ++n) {
      await seek(Math.min((f + 0.5) / fps, clip.duration - 1e-3));   // the middle of the frame: its start can land on the one before
      ctx.drawImage(clip, 0, 0, c.width, c.height);
      found++;
      form.append('frames', await new Promise((res) => c.toBlob(res, 'image/jpeg', 0.93)), `f${String(n).padStart(4, '0')}.jpg`);
      if (n % 4 === 0) {
        const total = Math.ceil(count / stride);
        say(progressHtml('Lendo os quadros do clipe', `quadro ${n + 1} de ${total}`, (n + 1) / total, (performance.now() - began) / 1000));
        await new Promise(requestAnimationFrame);
      }
    }
    if (found < 8) throw new Error('O clipe tem menos de 8 quadros.');
    form.append('fps', String(fps / stride));
    form.append('name', file.name.replace(/\.[^.]+$/, ''));
    form.append('video', file, file.name);                 // kept with the avatar, to check the mesh against it
    if (many && await createPeople(form, found, say, done)) return;
    const meta = await submitClip(form, found, say);
    await refreshAvatars();
    await loadAvatar(meta.id);
    try { setTake(await (await api(`/api/avatars/${meta.id}/takes/${meta.take}`)).json()); } catch { /* the avatar is usable without it */ }
    $('optClipMesh').checked = true;
    await showAvatarClip(true);
    const r = meta.fit;
    const by = `Rastreado pelo <b>GNM Prediction</b> do Google (GLR + GMR + Fitter)` +
        (r.gnm?.landmark_residual_px ? `: os 729 pontos ficam a ${r.gnm.landmark_residual_px.median.toFixed(1)} px da malha (mediana)` : '') + '. ';
    done(`<h3>Projeto criado do clipe</h3><p>${by}${r.tracked} de ${r.frames} quadros com rosto; quadro base ${r.base}; resíduo mediano ${r.residual_mm.median.toFixed(2)} mm. ` +
      `Banco de expressões: ${r.bank.frames} quadros-chave em ${r.bank.gaussians.toLocaleString(NUMBER_LOCALE[getLang()])} gaussianos. ` +
      `A atuação do clipe está na linha do tempo; a caixa <b>Rugas por expressão</b> liga e desliga o banco.</p>` +
      (r.matte === 'colour' ? '<p class="error">O modelo de recorte não foi baixado: reabra o Studio com internet e recrie.</p>' : ''));
  } catch (err) {
    if (S.avatar) done(`<p class="error">${err.message}</p>`); else showNote(err.message);
  } finally {
    URL.revokeObjectURL(url);
  }
}

// Avatar from a fit GNM Prediction already made (gnm_prediction\out\<name>): the prediction is not run again,
// the server reads the frames from the video the fit was made on.
/** A project from a video GNM Prediction already tracked on this machine: nothing is tracked again. */
async function createFromFit(f, name) {
  const note = $('note');
  const say = (html) => { note.className = 'note center'; note.hidden = false; note.innerHTML = html; };
  const done = (html) => { say(`${html}<div class="row"><button class="btn" id="noteClose">Fechar</button></div>`); note.className = 'note'; $('noteClose').onclick = () => showNote(); };
  {
    try {
      const form = new FormData();
      form.append('ready', f.name);
      form.append('name', name || f.name);
      const meta = await submitClip(form, f.frames, say, 'Lendo o ajuste pronto e os quadros do vídeo');
      await refreshAvatars();
      await loadAvatar(meta.id);
      try { setTake(await (await api(`/api/avatars/${meta.id}/takes/${meta.take}`)).json()); } catch { /* usable without it */ }
      $('optClipMesh').checked = true;
      await showAvatarClip(true);
      const r = meta.fit;
      done(`<h3>Projeto criado do tracking pronto</h3><p>Tracking <b>${f.name}</b> do GNM Prediction, sem rastrear de novo: ${r.frames} quadros, quadro base ${r.base}` +
        (r.gnm && r.gnm.landmark_residual_px ? `, os 729 pontos a ${r.gnm.landmark_residual_px.median.toFixed(1)} px da malha (mediana)` : '') +
        `. A malha está sobre o vídeo à esquerda; a atuação do clipe está na linha do tempo.</p>`);
    } catch (err) { done(`<p class="error">${err.message}</p>`); }
  }
}

// The two exports of a clip avatar's tracking; both are made by the server from what the avatar already holds.
function exportNote() {
  const note = $('note');
  const say = (html) => { note.className = 'note center'; note.hidden = false; note.innerHTML = html; };
  const done = (html) => { say(`${html}<div class="row"><button class="btn" id="noteClose">Fechar</button></div>`); note.className = 'note'; $('noteClose').onclick = () => showNote(); };
  return {say, done};
}

function saveFromUrl(url, name) {
  const a = document.createElement('a');
  a.href = url; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
}

// The tracking as a video: the whole head or the face alone, on 50 % grey or over the clip itself.
function exportTracking() {
  const {done} = exportNote();
  if (!S.avatar) return done('<p class="error">Abra antes um avatar criado de um clipe.</p>');
  done(`<h3>Vídeo do tracking</h3><p>A malha do GNM Prediction em azul, pela câmera do clipe, com a mesma duração e fps. Escolha o que desenhar e sobre o quê.</p>` +
    `<div class="choices">` +
    `<button class="choice" data-part="face" data-bg="clip"><b>Só o rosto, sobre o clipe</b><small>A máscara do rosto por cima do vídeo, na resolução do clipe. Olhos e boca ficam abertos: aparece o que foi filmado.</small></button>` +
    `<button class="choice" data-part="face" data-bg="grey"><b>Só o rosto, em cinza 50%</b><small>A mesma máscara sozinha, sem crânio, nuca, pescoço, olhos e dentes.</small></button>` +
    `<button class="choice" data-part="head" data-bg="clip"><b>Cabeça inteira, sobre o clipe</b><small>A cabeça toda com os olhos, por cima do vídeo.</small></button>` +
    `<button class="choice" data-part="head" data-bg="grey"><b>Cabeça inteira, em cinza 50%</b><small>A cabeça toda com os olhos, sozinha. É o passe de controle de sempre.</small></button>` +
    (S.group ? `<button class="choice" data-part="head" data-bg="clip" data-all="1"><b>Todos os personagens, sobre o clipe</b><small>As ${S.group.cast.length} cabeças do plano num vídeo só, cada malha na sua cor.</small></button>` +
      `<button class="choice" data-part="head" data-bg="grey" data-all="1"><b>Todos os personagens, em cinza 50%</b><small>As mesmas malhas coloridas, sem o vídeo por baixo.</small></button>` : '') +
    `</div>`);
  for (const b of $('note').querySelectorAll('.choice')) b.onclick = () => runTrackingExport(b.dataset.part, b.dataset.bg, !!b.dataset.all);
}

async function runTrackingExport(part, background, everyone = false) {
  const {say, done} = exportNote();
  const job = `exp-${Date.now().toString(36)}`, began = performance.now();
  const what = everyone ? 'todos os personagens' : part === 'face' ? 'só o rosto' : 'cabeça inteira', where = background === 'clip' ? 'sobre o clipe' : 'em cinza 50%';
  let finished = false;
  (async () => {
    while (!finished) {
      try {
        const res = await fetch(`/api/jobs/${job}`);
        if (res.ok && !finished) {
          const j = await res.json();
          say(progressHtml(`Etapa ${j.step || 1} de ${j.steps}: ${j.label}`, j.total ? `quadro ${Math.min(j.done + 1, j.total)} de ${j.total}` : 'em andamento', j.fraction, (performance.now() - began) / 1000));
        }
      } catch (_) { /* keep waiting */ }
      await new Promise((r) => setTimeout(r, 500));
    }
  })();
  say(progressHtml('Preparando o vídeo do tracking', `${what}, ${where}`, 0, 0));
  try {
    const form = new FormData();
    form.append('job', job); form.append('part', part); form.append('background', background);
    const r = await (await api(everyone ? `/api/groups/${S.group.id}/export/tracking` : `/api/avatars/${S.avatar.id}/export/tracking`, {method: 'POST', body: form})).json();
    finished = true;
    if (r.video) saveFromUrl(r.url, r.file || `${S.avatar.id}_tracking.mp4`);
    done(`<h3>Tracking exportado</h3><p>${r.frames} quadros, ${r.width}×${r.height}, ${r.fps} fps: ${what}, ${where}, no mesmo enquadramento do clipe.</p>` +
      `<p>${r.video ? 'O vídeo foi baixado e também está em' : 'Sem codificador de vídeo instalado: os quadros PNG estão em'} <b>${r.path}</b></p>`);
  } catch (err) { finished = true; done(`<p class="error">${err.message}</p>`); }
}

// "Pele limpa de outro vídeo": a clip of the same person becomes a skin texture, put on this avatar's mesh
// and composed over this avatar's clip with the light of the scene. The other clip is one already fitted by
// GNM Prediction (no waiting) or a new video (the fit takes many minutes; its progress is shown).
// ----------------------------------------------------------------------------
// Texture: the avatar's map of the face (server/skin.py)

const escHtml = (t) => String(t).replace(/[&<>"]/g, (ch) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[ch]));

/** Asks /api/jobs/{job} while a long request runs; returns what stops the asking. */
function pollJob(job, show) {
  let on = true;
  const began = performance.now();
  (async () => {
    while (on) {
      try {
        const res = await fetch(`/api/jobs/${job}`);
        if (res.ok && on) show(await res.json(), (performance.now() - began) / 1000);
      } catch (_) { /* keep waiting */ }
      await new Promise((r) => setTimeout(r, 600));
    }
  })();
  return () => { on = false; };
}

const jobLine = (j, seconds) => progressHtml(j.steps > 1 ? `Etapa ${j.step || 1} de ${j.steps}: ${j.label}` : j.label,
  j.total ? `${Math.min(j.done + 1, j.total)} de ${j.total}` : 'em andamento', j.fraction, seconds);

function textureSummary(t) {
  if (!t) return 'Este avatar ainda não tem textura (o mapa do rosto).';
  const from = t.kind === 'clip' ? 'do clipe deste avatar' : t.kind === 'video' ? `do vídeo ${t.source}` : `da imagem ${t.source}`;
  return `Textura atual: ${from}` + (t.size ? ` · ${t.size} × ${t.size}` : '') + (t.seen_pct != null ? ` · ${t.seen_pct}% da pele vista pela câmera` : '') + '.';
}

/** Reads which texture the open avatar has and puts the menus in step with it. */
async function loadTexture() {
  const id = S.avatar?.id;
  S.texture = null;
  renderer.setSkinMap(null); S.skinMapFor = null;
  let can = {};
  if (id && S.avatar.meta.registered) {
    try {
      can = await (await api(`/api/avatars/${id}/texture/info`)).json();
      if (S.avatar?.id === id && can.texture) S.texture = can.texture;
    } catch (_) { /* no texture then */ }
  }
  if (S.avatar?.id !== id) return;
  const has = !!S.texture, any = !!S.avatar?.meta.registered, own = !!(can.tracked && can.clip);
  $('texInfo').textContent = !S.avatar ? 'Abra um avatar.' : !any ? 'Um .ply importado não tem malha: sem malha não há mapa do rosto.' : textureSummary(S.texture);
  $('texOwnBtn').disabled = !own; $('texVideoBtn').disabled = !any; $('texImageBtn').disabled = !any;
  $('texOwnBtn').title = own ? '' : 'Só para avatares criados de um clipe com o GNM Prediction, com o clipe guardado';
  for (const b of ['texViewBtn', 'exportMapBtn']) $(b).disabled = !has;
  $('exportTexGlbBtn').disabled = !has || !can.tracked;
  $('exportCleanBtn').disabled = !has || !own;
  if (S.mode === 'texture') { if (has) ensureSkinMap(); else setMode('splat'); }
}

/** The texture on the viewport's mesh (Mostrar > Textura). */
async function ensureSkinMap() {
  const id = S.avatar?.id, key = `${id}:${S.texture?.created}`;
  if (!S.texture || S.skinMapFor === key) return;
  S.skinMapFor = key;
  try {
    const blob = await (await api(`/api/avatars/${id}/texture?preview=1&t=${S.texture.created}`)).blob();
    const image = await createImageBitmap(blob);
    if (S.avatar?.id !== id) return;
    renderer.setSkinMap(image);
    if (S.rig) S.rig.dirty = true;
  } catch (err) { S.skinMapFor = null; console.warn(`textura: ${err.message}`); }
}

function showTextureHint() {
  const {done} = exportNote();
  done('<h3>Este avatar ainda não tem textura</h3><p>A vista <b>Textura</b> mostra a malha com o mapa do rosto. Crie um no menu <b>Textura</b>: ' +
    'do próprio clipe do avatar, de outro vídeo da mesma pessoa, ou de uma imagem.</p>');
}

/** Makes the avatar's texture. kind: 'clip' (its own clip), 'video' ({ready} or {file}), 'image' ({file}). */
async function makeTexture(kind, source = {}) {
  const {say, done} = exportNote();
  if (!S.avatar) return done('<p class="error">Abra antes um avatar.</p>');
  const id = S.avatar.id, job = `tex-${Date.now().toString(36)}`;
  const stop = kind === 'image' ? () => {} : pollJob(job, (j, seconds) => say(jobLine(j, seconds)));
  say(progressHtml(source.file ? 'Enviando o arquivo ao servidor' : 'Preparando', source.file ? escHtml(source.file.name) : kind === 'clip' ? 'o clipe deste avatar' : escHtml(source.ready || ''), 0, 0));
  try {
    const form = new FormData();
    form.append('source', kind); form.append('job', job);
    if (source.ready) form.append('ready', source.ready);
    if (source.file) form.append('file', source.file, source.file.name);
    const r = await (await api(`/api/avatars/${id}/texture`, {method: 'POST', body: form})).json();
    stop();
    if (S.avatar?.id === id) await loadTexture();
    showTexture(`<h3>Textura pronta</h3>` + (r.notes || []).map((n) => `<p class="hint">${escHtml(n)}</p>`).join(''));
  } catch (err) { stop(); done(`<p class="error">${err.message}</p>`); }
}

/** The window of the map of the face: the picture, where it came from, and what to do with it. */
function showTexture(head = '<h3>Mapa do rosto</h3>') {
  const {done} = exportNote();
  const t = S.texture;
  if (!S.avatar || !t) return done('<h3>Este avatar ainda não tem textura</h3><p>Crie uma no menu <b>Textura</b>.</p>');
  const low = t.seen_pct != null && t.seen_pct < 35
    ? `<p>Só ${t.seen_pct}% da pele aparece neste vídeo; o que a câmera não viu fica numa cor lisa de pele, sem detalhe. Um vídeo em que a cabeça gira de um perfil ao outro cobre bem mais: use <b>Fazer a textura com outro vídeo</b>.</p>` : '';
  done(`${head}<div class="tex-view"><img alt="Mapa do rosto no layout UV do GNM" src="/api/avatars/${S.avatar.id}/texture?preview=1&t=${t.created}">` +
    `<div><p>${escHtml(textureSummary(t))}</p>${low}` +
    `<p>Está guardada no avatar. Daqui em diante:</p>` +
    `<div class="row"><button class="btn" id="texSee">Ver na malha</button><button class="btn" id="texExport">Exportar o mapa (PNG)</button></div>` +
    `<p class="hint">Em <b>Exportar</b> estão também o clipe com a textura aplicada e a malha com a textura para o Blender.</p></div></div>`);
  $('texSee').onclick = () => { showNote(); setMode('texture'); };
  $('texExport').onclick = () => exportMap();
}

/** Another video as the source of the texture: one the GNM Prediction already tracked, or a new file. */
async function pickTextureVideo() {
  const {done} = exportNote();
  if (!S.avatar) return done('<p class="error">Abra antes um avatar.</p>');
  let fits = [];
  try { fits = (await (await api('/api/gnm/fits')).json()).filter((f) => !f.error && f.video && f.input_found); } catch (_) { /* only the file picker then */ }
  const rows = fits.map((f, i) => `<button class="choice" data-fit="${i}"><b>${escHtml(f.name)}</b><small>Já rastreado: ${f.frames} quadros, ${f.width} × ${f.height}. Um ou dois minutos.</small></button>`).join('');
  done(`<h3>Fazer a textura com outro vídeo</h3><p>Um vídeo da mesma pessoa com o rosto como você quer que fique, de preferência girando a cabeça de um perfil ao outro, com luz suave. ` +
    `A pele dele vira o mapa do rosto de <b>${escHtml(S.avatar.meta.name || S.avatar.id)}</b>.</p>` +
    `<div class="choices">${rows}` +
    `<button class="choice" id="skinPick"><b>Escolher um arquivo de vídeo…</b><small>Um vídeo novo é rastreado antes pelo GNM Prediction: alguns minutos na GPU.</small></button></div>`);
  $('note').querySelectorAll('[data-fit]').forEach((b) => { b.onclick = () => makeTexture('video', {ready: fits[+b.dataset.fit].name}); });
  $('skinPick').onclick = () => { $('skinFile').value = ''; $('skinFile').onchange = () => { if ($('skinFile').files[0]) makeTexture('video', {file: $('skinFile').files[0]}); }; $('skinFile').click(); };
}

async function exportMap() {
  const {say, done} = exportNote();
  if (!S.avatar) return done('<p class="error">Abra antes um avatar.</p>');
  say('<p>Exportando o mapa do rosto…</p>');
  try {
    const r = await (await api(`/api/avatars/${S.avatar.id}/texture/export`, {method: 'POST'})).json();
    saveFromUrl(`/api/exports/${encodeURIComponent(r.file)}`, r.file);
    done(`<h3>Mapa do rosto exportado</h3><p><b>${escHtml(r.path)}</b> — também foi baixado. É a textura da pele no layout UV do GNM` +
      `${r.info?.size ? ` (${r.info.size} × ${r.info.size})` : ''}; olhos, dentes e língua têm mapas próprios e não entram.</p>` +
      `<p><b>Guia UV:</b> ${escHtml(r.guide)} — a grade da malha em PNG transparente, para pôr por cima do mapa no Photoshop e saber onde fica cada parte do rosto. ` +
      `<a href="/api/exports/${encodeURIComponent(r.guide_file)}" download>Baixar a guia</a>.</p>` +
      `<p>Retocou o mapa? Traga de volta em <b>Textura › Usar uma imagem como textura</b>.</p>`);
  } catch (err) { done(`<p class="error">${err.message}</p>`); }
}

async function exportTexturedMesh() {
  const {say, done} = exportNote();
  if (!S.avatar) return done('<p class="error">Abra antes um avatar criado de um clipe.</p>');
  say('<p>Montando a malha animada com a textura para o Blender…</p>');
  try {
    const r = await (await api(`/api/avatars/${S.avatar.id}/texture/glb`, {method: 'POST'})).json();
    saveFromUrl(`/api/exports/${encodeURIComponent(r.file)}`, r.file);
    done(`<h3>Malha com a textura exportada</h3><p><b>${escHtml(r.glb)}</b> (${r.megabytes} MB, ${r.frames} quadros${r.refined ? ', tracking refinado' : ''}) — também foi baixada.</p>` +
      `<p><b>Direto no enquadramento do clipe:</b> no Blender, aba <b>Scripting › Open</b>, abra <b>${escHtml(r.script)}</b> e clique em <b>Run Script</b>.</p>`);
  } catch (err) { done(`<p class="error">${err.message}</p>`); }
}

/** The texture over the avatar's own clip: asks which way, then composes. */
function exportComposite() {
  const {say, done} = exportNote();
  if (!S.avatar) return done('<p class="error">Abra antes um avatar criado de um clipe.</p>');
  done(`<h3>Clipe com a textura aplicada</h3><p>A textura vai sobre o clipe deste avatar, com a luz medida no próprio clipe. Contorno, cabelo, olhos e lábios ficam como foram filmados.</p>` +
    `<div class="choices">` +
    `<button class="choice" id="compBlood"><b>Só onde há sangue</b><small>Rosto limpo: a textura entra só sobre o sangue; o resto da pele continua a do clipe, com toda a definição.</small></button>` +
    `<button class="choice" id="compWhole"><b>Rosto inteiro</b><small>Troca toda a pele do rosto pela textura: para uma pele pintada ou retocada no mapa.</small></button>` +
    `</div>`);
  const go = async (whole) => {
    const id = S.avatar.id, job = `comp-${Date.now().toString(36)}`;
    const stop = pollJob(job, (j, seconds) => say(jobLine(j, seconds)));
    say(progressHtml('Preparando', 'a malha com a textura', 0, 0));
    try {
      const form = new FormData();
      form.append('whole', whole ? '1' : '0'); form.append('job', job);
      const r = await (await api(`/api/avatars/${id}/texture/composite`, {method: 'POST', body: form})).json();
      stop();
      saveFromUrl(`/api/exports/${encodeURIComponent(r.file)}`, r.file);
      done(`<h3>Clipe com a textura pronto</h3><p><b>${escHtml(r.video)}</b> — também foi baixado.</p>` +
        `<p><b>Sem compressão</b>, para finalizar: a mesma sequência em PNG, na pasta <b>${escHtml(r.stills)}</b>. O MP4 suaviza os poros; os PNG não.</p>` +
        (r.notes || []).map((n) => `<p class="hint">${escHtml(n)}</p>`).join(''));
    } catch (err) { stop(); done(`<p class="error">${err.message}</p>`); }
  };
  $('compBlood').onclick = () => go(false);
  $('compWhole').onclick = () => go(true);
}

// ----------------------------------------------------------------------------
// Configurações: the tracker's install and where it runs

function openSettings() { showScreen('settings'); }

function renderSettings() {
  const st = S.settings || {}, inst = st.install || {}, on = !!st.gnmPrediction, busy = !!S.installing;
  $('gnmState').innerHTML = on
    ? `<b>Instalado.</b> É o único rastreador do Facial: foto, clipe e vídeo que dirige passam por ele.` + (inst.networks_mb > 500 ? ` Redes baixadas: ${(inst.networks_mb / 1000).toFixed(1)} GB.` : ' <b>As redes ainda não foram baixadas</b> (cerca de 2 GB): o botão abaixo baixa e testa; senão, elas vêm no primeiro rastreamento.')
    : `<b>Ainda não instalado.</b> Sem ele o Facial não rastreia. A instalação é feita aqui mesmo: baixa o GNM Prediction do Google e as redes (cerca de 2 GB) e leva alguns minutos.`;
  $('gnmInstallBtn').textContent = busy ? 'Instalando…' : on ? 'Verificar ou reparar a instalação' : 'Instalar o GNM Prediction';
  $('gnmInstallBtn').disabled = busy;
  $('gnmInstallBtn').classList.toggle('primary', !on);
  const dev = st.gnm_device || 'gpu';
  for (const b of $('deviceSel').children) b.setAttribute('aria-checked', String(b.dataset.device === dev));
  for (const b of $('sizeSel').children) b.setAttribute('aria-checked', String(b.dataset.size === String(st.avatar_size || '1280')));
  $('deviceNote').innerHTML = dev === 'gpu'
    ? 'As redes do GNM Prediction (GLR e GMR) rodam na <b>placa de vídeo</b>. Se a GPU não puder ser usada, o rastreamento para e avisa, em vez de seguir por horas em CPU. A otimização final (Fitter) usa o processador nos dois modos: o JAX não tem versão para GPU no Windows.'
    : 'Tudo no <b>processador</b>: funciona sem placa de vídeo, mas as redes ficam mais de cem vezes mais lentas (segundos por quadro, em vez de milissegundos).';
  $('deviceTestBtn').disabled = !on || busy || !!S.testing;
  $('trackDevice').textContent = on ? `O GNM Prediction roda em ${dev.toUpperCase()}. A escolha fica em Configurações.` : 'O GNM Prediction ainda não está instalado. Instale em Configurações.';
  syncPills();
}

async function loadSettings() {
  try { S.settings = await (await api('/api/settings')).json(); } catch (_) { S.settings = S.settings || {}; }
  if (S.status) S.status.gnmPrediction = !!S.settings.gnmPrediction;
  syncLanguage();
  renderSettings();
}

// The characters of a shot with several people, as buttons beside the project's name: P1, P2… each in its colour.
async function syncPeople() {
  const box = $('peopleSel');
  const id = S.avatar?.id;
  let list = S.projects || [];
  if (id && !list.some((p) => p.id === id)) { try { list = S.projects = await (await api('/api/projects')).json(); } catch (_) { /* no list, no buttons */ } }
  const me = list.find((p) => p.id === id);
  const cast = me?.group ? list.filter((p) => p.group?.id === me.group.id).sort((a, b) => a.group.person - b.group.person) : [];
  S.group = me?.group ? {...me.group, cast} : null;
  box.hidden = cast.length < 2;
  box.innerHTML = cast.map((q) => `<button role="radio" aria-checked="${q.id === id}" data-id="${escHtml(q.id)}" style="--who:${q.group.colour}">${escHtml(q.group.label)}</button>`).join('');
  for (const b of box.children) b.onclick = () => { if (b.dataset.id !== S.avatar?.id) loadAvatar(b.dataset.id).then(() => { if (S.avatar?.id === b.dataset.id) enterProject(); }).catch((err) => showNote(err.message)); };
}

// Face control with H3, through Tela (server/tela.py): the GNM head on stage is the guide, a frame of the clip is the
// person, and MiniMax-H3 draws the person in that expression. The head stays on stage, with its sliders and handles;
// the panel shows the guide that was sent and the picture that came back.
const H3_STATE = {kind: 'image', prompts: {}, args: null, side: 640, from: null, to: null, photo: null, guide: {}, result: {}};

async function guidePicture(side = 1024) {
  const c = $('view'), was = {handles: S.handles, bg: renderer.background, wire: renderer.showWire, mode: S.mode};
  try {
    if (S.mode !== 'mannequin') setMode('mannequin');        // Google's blue head: what the Face Motion LoRA was shown
    await ensureMannequin();
    while (S.mannequinLoading) await new Promise((r) => setTimeout(r, 60));
    S.handles = false; renderer.background = MANNEQUIN_PAPER; renderer.showWire = false;
    S.rig.dirty = true;
    evaluatePose();
    const m = currentMatrices();
    await renderSorted(m.view, m.proj, 'mesh');
    // The whole stage when it is locked to the clip's camera (the guide then lines up with the clip's frame), else as seen.
    const r = S.clipRect || {x: 0, y: 0, w: c.width, h: c.height};
    const k = Math.min(1, side / Math.max(r.w, r.h)), out = document.createElement('canvas');
    out.width = Math.max(256, Math.round(r.w * k / 32) * 32); out.height = Math.max(256, Math.round(r.h * k / 32) * 32);
    out.getContext('2d').drawImage(c, r.x, r.y, r.w, r.h, 0, 0, out.width, out.height);
    return {blob: await new Promise((res) => out.toBlob(res, 'image/png')), url: out.toDataURL('image/jpeg', 0.85), width: out.width, height: out.height};
  } finally {
    S.handles = was.handles; renderer.background = was.bg; renderer.showWire = was.wire;
    if (S.mode !== was.mode) setMode(was.mode);
    renderStage();
  }
}

async function openH3() {
  const {say, done} = exportNote();
  if (!S.avatar || !S.rig) return done('<p class="error">Abra antes um avatar.</p>');
  let st;
  try { st = await (await api('/api/tela')).json(); } catch (err) { return done(`<p class="error">${escHtml(err.message)}</p>`); }
  if (!st.installed || !st.models || !st.faceLora) {
    done(`<h3>Controle facial com H3</h3><p>Usa o <b>Tela</b>, um programa que roda o MiniMax-H3 sozinho, sem ComfyUI. Ele ainda não está completo nesta máquina:</p>` +
      `<ul class="h3-need"><li class="${st.installed ? 'ok' : ''}">${st.installed ? 'Programa instalado' : 'Falta o programa'}</li><li class="${st.models ? 'ok' : ''}">${st.models ? 'H3 baixado' : 'Falta baixar o H3'}</li>` +
      `<li class="${st.faceLora ? 'ok' : ''}">${st.faceLora ? 'LoRA de Face Motion baixado' : 'Falta o LoRA de Face Motion'}</li></ul>` +
      `<p>A instalação roda o instalador oficial do Tela (github.com/sfumato-ai/tela) dentro da pasta do Facial e baixa os pesos: dezenas de GB, uma vez só.</p>` +
      `<div class="row"><button class="btn primary" id="telaInstall">Instalar o Tela e o H3</button></div>`);
    $('telaInstall').onclick = async () => {
      const job = `tela-${Date.now().toString(36)}`, began = performance.now();
      let finished = false;
      (async () => { while (!finished) { try { const r = await fetch(`/api/jobs/${job}`); if (r.ok && !finished) { const j = await r.json(); say(progressHtml(`Etapa ${j.step || 1} de ${j.steps}: ${j.label}`, 'em andamento', j.fraction, (performance.now() - began) / 1000)); } } catch (_) { /* keep waiting */ } await new Promise((r) => setTimeout(r, 1000)); } })();
      say(progressHtml('Instalando o Tela', 'em andamento', 0, 0));
      try {
        const form = new FormData(); form.append('job', job);
        await api('/api/tela/install', {method: 'POST', body: form});
        finished = true; openH3();
      } catch (err) { finished = true; done(`<p class="error"><b>A instalação parou:</b> ${escHtml(err.message)}</p>`); }
    };
    return;
  }
  const H3 = H3_STATE, fps = TL.take?.fps || 30, last = Math.max(0, Math.round(TL.duration * fps) - 1), most = Math.round(10 * fps);
  const keep = () => {
    if (!$('h3Prompt')) return;
    H3.prompts[H3.kind] = $('h3Prompt').value; H3.args = $('h3Args').value; H3.side = +$('h3Side').value;
    if ($('h3From')) { H3.from = +$('h3From').value || 0; H3.to = +$('h3To').value || 0; }
  };
  const shown = (x) => !x ? '<div class="h3-empty"></div>' : x.video ? `<video src="${x.url}" controls loop muted playsinline></video>` : `<img src="${x.url}" alt="">`;
  const draw = (note) => {
    const video = H3.kind === 'video', res = H3.result[H3.kind], to = clamp(H3.to ?? last, 0, last), from = clamp(H3.from ?? 0, 0, to);
    done(`<h3>Controle facial com H3</h3>` +
      `<div class="seg h3-kind" role="radiogroup"><button role="radio" aria-checked="${!video}" data-kind="image">Imagem</button><button role="radio" aria-checked="${video}" data-kind="video">Vídeo</button></div>` +
      `<p>${video ? 'Mude a atuação na linha do tempo (controles, alças, poses marcadas) e gere: o H3 refaz o trecho com a pessoa fazendo o que a cabeça azul faz. O enquadramento é o que está na tela.'
                  : 'Mexa a cabeça com os controles e as alças e gere: o H3 redesenha a pessoa do clipe nessa expressão.'}</p>` +
      `<div class="h3-pair"><figure>${shown(H3.guide[H3.kind])}<figcaption>Guia: a cabeça do GNM</figcaption></figure>` +
      `<figure>${shown(res)}<figcaption>${res ? `H3, em ${Math.round(res.seconds)} s` : 'Resultado do H3'}</figcaption></figure></div>` +
      (video ? `<div class="h3-range"><label>Do quadro <input id="h3From" type="number" min="0" max="${last}" value="${from}"></label><label>ao <input id="h3To" type="number" min="0" max="${last}" value="${to}"></label><span>no máximo ${most} quadros (10 s)</span></div>` : '') +
      `<div class="h3-range"><span>${H3.photo ? `Pessoa: <b>${escHtml(H3.photo.name)}</b>` : 'Pessoa: o quadro do clipe que está na tela'}</span><button class="btn small" id="h3Pick">${H3.photo ? 'Voltar ao clipe' : 'Usar outra foto'}</button>` +
      `<label>Lado maior <select id="h3Side">${[512, 640, 768, 1024].map((v) => `<option${v === H3.side ? ' selected' : ''}>${v}</option>`).join('')}</select></label></div>` +
      `<label class="h3-field">Pedido ao H3<textarea id="h3Prompt" rows="${video ? 6 : 3}" data-i18n="off" spellcheck="false">${escHtml(H3.prompts[H3.kind] ?? (video ? st.videoPrompt : st.prompt))}</textarea></label>` +
      `<label class="h3-field">Argumentos extras do Tela (opcional)<input id="h3Args" data-i18n="off" spellcheck="false" value="${escHtml(H3.args ?? st.args)}"></label>` +
      (note ? `<p class="error">${note}</p>` : '') +
      `<div class="row"><button class="btn primary" id="h3Go">${video ? 'Gerar o vídeo com o H3' : 'Gerar com o H3'}</button>${res ? `<a class="btn" href="${res.url}" download="${escHtml(res.file)}">Baixar</a>` : ''}</div>`);
    $('note').classList.add('h3');                            // to the side, so the head being posed stays in view
    $('h3Go').onclick = generate;
    for (const k of document.querySelectorAll('.h3-kind button')) k.onclick = () => { keep(); H3.kind = k.dataset.kind; draw(); };
    $('h3Pick').onclick = () => { keep(); if (H3.photo) { H3.photo = null; draw(); } else $('h3Photo').click(); };
  };
  $('h3Photo').onchange = (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) { keep(); H3.photo = f; draw(); } };
  const generate = async () => {
    keep();
    const video = H3.kind === 'video', began = performance.now(), form = new FormData();
    let ticking = null;
    try {
      const frame = $('driverFrame');
      if (H3.photo) form.append('ref', H3.photo, H3.photo.name);
      else if (frame && frame.width > 8 && S.clipSource) form.append('ref', await new Promise((res) => frame.toBlob(res, 'image/png')), 'ref.png');
      let guide;
      if (video) {
        guide = await guideVideo(H3.from ?? 0, H3.to ?? last, H3.side, say);
        H3.guide.video = {url: guide.url, video: true};
        form.append('guide', guide.file); form.append('frames', String(guide.frames));
      } else {
        guide = await guidePicture(H3.side);
        H3.guide.image = {url: guide.url};
        form.append('guide', guide.blob, 'guide.png');
      }
      form.append('avatar', S.avatar.id); form.append('width', String(guide.width)); form.append('height', String(guide.height));
      form.append('prompt', H3.prompts[H3.kind] ?? ''); form.append('args', H3.args ?? '');
      ticking = setInterval(() => say(progressHtml(video ? 'O H3 está gerando o vídeo' : 'O H3 está desenhando', 'o Tela carrega o modelo a cada pedido nesta versão', 0, (performance.now() - began) / 1000)), 500);
      H3.result[H3.kind] = await (await api(video ? '/api/tela/video' : '/api/tela/render', {method: 'POST', body: form})).json();
      clearInterval(ticking); draw();
    } catch (err) { clearInterval(ticking); draw(escHtml(err.message)); }
  };
  draw();
}

/** The take from frame `from` to `to`, played by the blue head and recorded as exports/<project>_h3_guia.mp4. */
async function guideVideo(from, to, side, say) {
  const c = $('view'), fps = TL.take?.fps || 30, last = Math.max(0, Math.round(TL.duration * fps) - 1);
  from = clamp(Math.round(from), 0, last); to = clamp(Math.round(to), from, Math.min(last, from + Math.round(10 * fps) - 1));
  const count = to - from + 1, job = `h3g-${Date.now().toString(36)}`, began = performance.now();
  if (count < 2) throw new Error('O trecho precisa de pelo menos 2 quadros: abra uma tomada na linha do tempo.');
  const was = {handles: S.handles, bg: renderer.background, wire: renderer.showWire, mode: S.mode, t: TL.t};
  stopPlayback();
  S.busy = true;
  try {
    if (S.mode !== 'mannequin') setMode('mannequin');
    await ensureMannequin();
    while (S.mannequinLoading) await new Promise((r) => setTimeout(r, 60));
    S.handles = false; renderer.background = MANNEQUIN_PAPER; renderer.showWire = false;
    const out = document.createElement('canvas'), ctx = out.getContext('2d');
    let batch = new FormData(), inBatch = 0;
    for (let f = from; f <= to; ++f) {
      TL.t = Math.min(f / fps, TL.duration);
      applyTimeline();
      S.rig.dirty = true;
      evaluatePose();
      const m = currentMatrices();
      await renderSorted(m.view, m.proj, 'mesh');
      const r = S.clipRect || {x: 0, y: 0, w: c.width, h: c.height};
      if (f === from) { const k = Math.min(1, side / Math.max(r.w, r.h)); out.width = Math.max(256, Math.round(r.w * k / 32) * 32); out.height = Math.max(256, Math.round(r.h * k / 32) * 32); }
      ctx.drawImage(c, r.x, r.y, r.w, r.h, 0, 0, out.width, out.height);
      batch.append('frames', await new Promise((res) => out.toBlob(res, 'image/jpeg', 0.95)), `${String(f - from).padStart(6, '0')}.jpg`);
      if (++inBatch === 12 || f === to) {
        batch.append('job', job);
        await api('/api/exports/frames', {method: 'POST', body: batch});
        batch = new FormData(); inBatch = 0;
        say(progressHtml('Gravando a guia para o H3', `quadro ${f - from + 1} de ${count}`, (f - from + 1) / count, (performance.now() - began) / 1000));
        await new Promise(requestAnimationFrame);
      }
    }
    const form = new FormData();
    form.append('job', job); form.append('fps', String(fps)); form.append('name', `${S.avatar.id}_h3_guia`);
    const r = await (await api('/api/exports/encode', {method: 'POST', body: form})).json();
    if (!r.video) throw new Error('Sem codificador de vídeo instalado: não há como montar a guia.');
    return {file: r.file, url: `${r.url}?t=${Date.now()}`, width: out.width, height: out.height, frames: count};
  } finally {
    S.handles = was.handles; renderer.background = was.bg; renderer.showWire = was.wire;
    TL.t = was.t; applyTimeline();
    S.busy = false;
    if (S.mode !== was.mode) setMode(was.mode);
    renderStage();
  }
}

// Speech from audio: the mouth of the mesh follows a recording (lipsync.js reads it from the sound). The take goes to
// the timeline like any other, and the audio plays along with it.
const SPEECH = {audio: null, url: null, take: null};

async function speakFromAudio(file) {
  if (!file || !S.rig) return;
  const {say, done} = exportNote();
  try {
    say('<p>Lendo o áudio…</p>');
    const {samples, rate} = await decodeAudio(file);
    if (samples.length < rate * 0.3) throw new Error('O áudio é curto demais.');
    const fps = 24;
    const speech = analyseSpeech(samples, rate, fps);
    const take = await (await api('/api/speech/take', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({fps, name: file.name.replace(/\.[^.]+$/, ''), frames: speech.frames})})).json();
    stopPlayback();
    S.rig.resetAuthored();
    setTake(take);
    applyTimeline();
    if (SPEECH.url) URL.revokeObjectURL(SPEECH.url);
    SPEECH.url = URL.createObjectURL(file);
    SPEECH.audio = new Audio(SPEECH.url);
    SPEECH.take = take;
    const closed = (speech.kinds.match(/P+/g) || []).length;
    done(`<h3>Fala pronta</h3><p><b>${escHtml(file.name)}</b>: ${speech.seconds.toFixed(1)} s, ${take.frames.length} quadros na linha do tempo, ${closed} fechamentos de lábios. ` +
      `Reproduza: o áudio toca junto. A boca é lida do som (vogais pela ressonância, "s", "ch", "f" pelo chiado, "p", "b", "m" pelo silêncio e pelo que vem em volta), sem dicionário.</p>` +
      `<p>É a primeira versão: acerta melhor em voz limpa, sem música nem outra pessoa falando por cima.</p>`);
  } catch (err) { done(`<p class="error">Não consegui ler a fala deste áudio: ${escHtml(err.message || String(err))}</p>`); }
}

// The audio of a speech take follows the timeline: plays while it plays, from where it is.
function syncSpeechAudio() {
  const a = SPEECH.audio;
  if (a) {
    const mine = TL.take === SPEECH.take && TL.playing;
    if (mine && a.paused) { a.currentTime = Math.min(TL.t, Math.max(0, (a.duration || TL.t) - 0.01)); a.play().catch(() => {}); }
    else if (!mine && !a.paused) a.pause();
    else if (mine && Math.abs(a.currentTime - TL.t) > 0.2) a.currentTime = TL.t;
  }
  requestAnimationFrame(syncSpeechAudio);
}
requestAnimationFrame(syncSpeechAudio);

// The interface language: Configurações keeps it in settings.json ("auto" follows the browser), i18n.js applies it.
function syncLanguage() {
  const saved = S.settings?.language;
  const want = saved && saved !== 'auto' ? saved : null;
  if (want && want !== getLang()) setLang(want);
  const now = getLang();
  for (const b of $('langSel').children) b.setAttribute('aria-checked', String(b.dataset.lang === now));
  $('langPick').value = now;
}

async function chooseLanguage(lang) {
  setLang(lang);
  S.settings = {...(S.settings || {}), language: lang};
  syncLanguage();
  try { await api('/api/settings', {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({language: lang})}); } catch (err) { console.warn('language', err); }
}

async function setAvatarSize(size) {
  try { await api('/api/settings', {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({avatar_size: size})}); } catch (err) { console.warn(err); }
  await loadSettings();
}

async function setDevice(device) {
  try {
    await api('/api/settings', {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({gnm_device: device})});
    $('deviceTestOut').textContent = '';
  } catch (err) { $('deviceTestOut').textContent = err.message; }
  await loadSettings();
}

async function testDevice() {
  const dev = S.settings?.gnm_device || 'gpu', out = $('deviceTestOut');
  S.testing = true; renderSettings();
  out.textContent = `Carregando as redes em ${dev.toUpperCase()} e medindo…` + (dev === 'cpu' ? ' Em CPU isso leva perto de um minuto.' : '');
  try {
    const form = new FormData();
    form.append('device', dev);
    const r = await (await api('/api/gnm/test', {method: 'POST', body: form})).json();
    out.innerHTML = deviceVerdict(r);
  } catch (err) { out.textContent = `O teste não rodou: ${err.message}`; }
  S.testing = false; renderSettings();
}

function deviceVerdict(r) {
  if (!r.ok && /^não consegui baixar/.test(r.error || '')) return `<b>Faltam as redes:</b> ${escHtml(r.error)}.`;
  if (!r.ok) return `<b>Não funcionou em ${escHtml((r.device || '').toUpperCase())}:</b> ${escHtml(r.error || 'as redes não rodaram')}.`;
  const ms = `GLR ${r.glr_ms} ms e GMR ${r.gmr_ms} ms por imagem`;
  if (r.device === 'gpu' && r.really === 'cpu') return `<b>A GPU não está sendo usada:</b> as redes carregaram, mas rodam na velocidade de CPU (${ms}). Um rastreamento em GPU vai parar com este aviso; escolha CPU se quiser rodar assim mesmo.`;
  return `<b>${r.device === 'gpu' ? 'GPU funcionando' : 'CPU'}:</b> ${ms}.` + (r.fitter ? ` Fitter: ${escHtml(r.fitter.replace('jax ', 'JAX em '))}.` : '');
}

/** Installs (or checks and repairs) GNM Prediction from here, showing each step and what the tools print. */
async function installGnm() {
  if (S.installing) return;
  S.installing = true; renderSettings(); openSettings();
  const bar = $('gnmInstallBar'), step = $('gnmInstallStep'), logEl = $('gnmInstallLog'), job = `inst-${Date.now().toString(36)}`;
  bar.hidden = false; logEl.hidden = false; logEl.textContent = ''; step.textContent = 'Começando…';
  const stop = pollJob(job, (j, seconds) => {
    bar.firstElementChild.style.width = `${Math.round(100 * j.fraction)}%`;
    step.textContent = `Etapa ${j.step || 1} de ${j.steps}: ${j.label} · ${minSec(seconds)}`;
    if (j.log) { logEl.textContent = j.log.join('\n'); logEl.scrollTop = logEl.scrollHeight; }
  });
  try {
    const form = new FormData();
    form.append('job', job);
    const r = await (await api('/api/gnm/install', {method: 'POST', body: form})).json();
    stop();
    bar.firstElementChild.style.width = '100%';
    step.innerHTML = `<b>GNM Prediction instalado e testado.</b> ${r.test ? deviceVerdict(r.test) : ''}`;
    logEl.hidden = true;
  } catch (err) {
    stop();
    step.innerHTML = `<b>A instalação parou:</b> ${escHtml(err.message)}`;
  }
  S.installing = false;
  bar.hidden = true;
  await loadSettings();
  loadRefine();
}

async function exportBlender() {
  const {say, done} = exportNote();
  if (!S.avatar) return done('<p class="error">Abra antes um avatar criado de um clipe.</p>');
  say('<p>Montando a malha animada para o Blender…</p>');
  try {
    const r = await (await api(`/api/avatars/${S.avatar.id}/export/blender`, {method: 'POST'})).json();
    saveFromUrl(r.url, `${S.avatar.id}_gnm.glb`);
    const aspect = (r.focal_px.y / r.focal_px.x).toFixed(4);
    done(`<h3>Malha animada exportada</h3><p><b>${r.path}</b> (${r.megabytes} MB): ${r.frames} quadros a ${r.fps} fps, ${r.shape_keys} shape keys e o movimento da cabeça com keyframe em cada quadro` +
      `${r.eyes ? ', os olhos com o olhar do ajuste' : ''}, e a câmera do ajuste.</p>` +
      `<p><b>Jeito direto, já no enquadramento do clipe:</b> no Blender, aba <b>Scripting › Open</b>, abra <b>${r.script}</b> e clique em <b>Run Script</b>. ` +
      `Ele importa a malha, acerta fps (${r.fps}) e resolução (${r.width} × ${r.height}), olha pela câmera do ajuste` +
      `${r.background ? ', põe o clipe de fundo na câmera' : ''} e deixa o fundo do render em cinza 50%.</p>` +
      `<p>À mão: File › Import › glTF 2.0, com o Frame Rate em ${r.fps} antes de importar; câmera <b>GNM_camera</b>; Aspect X = ${aspect}.</p>`);
  } catch (err) { done(`<p class="error">${err.message}</p>`); }
}

async function createFromPhoto(file) {
  if (!file) return;
  const note = $('note');
  const say = (html) => { note.className = 'note center'; note.hidden = false; note.innerHTML = html; };
  say('<p>Abrindo a foto…</p>');
  try {
    if (!S.status?.gnmPrediction) throw new Error('O rosto é ajustado pelo GNM Prediction, que ainda não está instalado. Instale em Configurações.');
    say('<p>GNM Prediction ajustando a cabeça à foto (GLR, GMR e Fitter do Google) e criando o retrato. Leva perto de um minuto…</p>');
    const form = new FormData();
    form.append('file', file);
    form.append('name', file.name.replace(/\.[^.]+$/, ''));
    const meta = await (await api('/api/avatars/photo', {method: 'POST', body: form})).json();
    await refreshAvatars();
    await loadAvatar(meta.id);
    if (meta.fit?.matte === 'colour') {
      say('<h3>Recorte por cor</h3><p>O modelo de recorte não está instalado, então a pessoa foi separada do fundo só pela cor. Isso só funciona com fundo liso: em fotos comuns somem rosto e cabelo. O modelo (<b>isnet-general-use.onnx</b>) é baixado quando o Studio abre com internet; reabra o Studio e recrie o avatar.</p><div class="row"><button class="btn" id="noteClose">Entendi</button></div>');
      note.className = 'note';
      $('noteClose').onclick = () => showNote();
    }
  } catch (err) {
    if (S.avatar) { say(`<p class="error">${err.message}</p><div class="row"><button class="btn" id="noteClose">Fechar</button></div>`); $('noteClose').onclick = () => showNote(); }
    else showNote(err.message);
  }
}

// ----------------------------------------------------------------------------
// Control panel

const FACE_SLIDERS = [
  {label: 'Mandíbula', pos: ['jawOpen']},
  {label: 'Sorriso', pos: ['smileL', 'smileR'], sided: true},
  {label: 'Cantos para baixo', pos: ['frownL', 'frownR'], sided: true},
  {label: 'Esticar os lábios', pos: ['stretchL', 'stretchR'], sided: true},
  {label: 'Bico', pos: ['pucker']},
  {label: 'Boca em O', pos: ['funnel']},
  {label: 'Lábio superior', pos: ['upperLipUp']},
  {label: 'Lábio inferior', pos: ['lowerLipDown']},
  {label: 'Pressionar os lábios', pos: ['lipsPress']},
  {label: 'Boca para o lado', pos: ['mouthLeft'], neg: ['mouthRight']},
  {label: 'Sobrancelhas', pos: ['browUpL', 'browUpR'], neg: ['browDownL', 'browDownR'], sided: true},
  {label: 'Franzir a testa', pos: ['browKnitL', 'browKnitR'], sided: true},
  {label: 'Pálpebras', pos: ['blinkL', 'blinkR'], neg: ['eyeWideL', 'eyeWideR'], sided: true},
  {label: 'Apertar os olhos', pos: ['squintL', 'squintR'], sided: true},
  {label: 'Nariz', pos: ['sneerL', 'sneerR'], sided: true},
  {label: 'Bochechas', pos: ['cheekPuffL', 'cheekPuffR'], sided: true},
];

function addSlider(parent, {label, min, max, step = 0.01, get, set, fmt}) {
  const id = `s${S.refreshers.length}`;
  const el = document.createElement('div');
  el.className = 'slider';
  el.innerHTML = `<label for="${id}">${label}</label><output></output><input id="${id}" type="range" min="${min}" max="${max}" step="${step}">`;
  const input = el.querySelector('input'), out = el.querySelector('output');
  const paint = (v) => {
    const zero = clamp((0 - min) / (max - min), 0, 1) * 100, pos = ((v - min) / (max - min)) * 100;
    input.style.setProperty('--fill-a', `${Math.min(zero, pos)}%`);
    input.style.setProperty('--fill-b', `${Math.max(zero, pos)}%`);
    out.textContent = fmt(v);
    el.classList.toggle('on', Math.abs(v) > 1e-3);
  };
  input.addEventListener('input', () => { const v = +input.value; set(v); paint(v); S.rigTouched = true; });
  const refresh = () => { const v = get(); if (document.activeElement !== input) input.value = v; paint(v); };
  S.refreshers.push(refresh);
  parent.append(el);
  return refresh;
}

const pct = (v) => `${Math.round(v * 100)}%`;
const deg = (v) => `${v.toFixed(1)}°`;

function sideIndexes(spec) {
  if (!spec.sided || S.side === 'both') return spec.pos.map((_, i) => i);
  return [S.side === 'L' ? 0 : 1];
}

function buildPanel() {
  const face = $('pane-face');
  for (const spec of FACE_SLIDERS) {
    addSlider(face, {
      label: spec.label, min: spec.neg ? -1 : 0, max: 1, fmt: pct,
      get: () => {
        if (!S.rig) return 0;
        const idx = sideIndexes(spec);
        let v = 0;
        for (const i of idx) v += S.rig.getControl(spec.pos[i]) - (spec.neg ? S.rig.getControl(spec.neg[i]) : 0);
        return v / idx.length;
      },
      set: (v) => {
        if (!S.rig) return;
        for (const i of sideIndexes(spec)) {
          S.rig.setControl(spec.pos[i], Math.max(v, 0));
          if (spec.neg) S.rig.setControl(spec.neg[i], Math.max(-v, 0));
        }
        clearPresets();
      },
    });
  }
  const rigProp = (obj, key, lo, hi, label, parent) => addSlider(parent, {
    label, min: lo, max: hi, step: 0.1, fmt: deg,
    get: () => (S.rig ? S.rig[obj][key] : 0),
    set: (v) => { if (S.rig) { S.rig[obj][key] = v; S.rig.dirty = true; movePad(); } },
  });
  rigProp('gaze', 'x', -30, 30, 'Horizontal', $('gazeSliders'));
  rigProp('gaze', 'y', -25, 25, 'Vertical', $('gazeSliders'));
  rigProp('head', 'yaw', -50, 50, 'Girar', $('pane-head'));
  rigProp('head', 'pitch', -35, 35, 'Inclinar para frente', $('pane-head'));
  rigProp('head', 'roll', -30, 30, 'Tombar para o lado', $('pane-head'));
  const cam = $('cameraSliders');
  addSlider(cam, {label: 'Giro', min: -180, max: 180, step: 0.1, fmt: deg, get: () => (((camera.yaw / DEG + 180) % 360) + 360) % 360 - 180,
    set: (v) => { camera.yaw = v * DEG; camera.version++; }});
  addSlider(cam, {label: 'Altura', min: -80, max: 80, step: 0.1, fmt: deg, get: () => camera.pitch / DEG,
    set: (v) => { camera.pitch = v * DEG; camera.version++; }});

  // Presets
  const grid = $('presets');
  const rest = document.createElement('button');
  rest.className = 'preset'; rest.dataset.preset = ''; rest.innerHTML = '<span>Repouso</span>';
  grid.append(rest);
  for (const name of Object.keys(S.sem.presets || {})) {
    const b = document.createElement('button');
    b.className = 'preset'; b.dataset.preset = name;
    b.innerHTML = `<span>${PRESET_LABELS[name] || name}</span>`;
    grid.append(b);
  }
  grid.addEventListener('click', (e) => {
    const b = e.target.closest('.preset');
    if (b && S.rig) goToPreset(b.dataset.preset);
  });

  // Gaze pad
  const pad = $('gazePad');
  const drag = (e) => {
    if (!S.rig) return;
    const r = pad.getBoundingClientRect();
    S.rig.gaze.x = clamp(((e.clientX - r.left) / r.width) * 2 - 1, -1, 1) * 30;
    S.rig.gaze.y = -clamp(((e.clientY - r.top) / r.height) * 2 - 1, -1, 1) * 25;
    S.rig.dirty = true; syncPanel(true);
  };
  pad.addEventListener('pointerdown', (e) => { pad.setPointerCapture(e.pointerId); drag(e); });
  pad.addEventListener('pointermove', (e) => { if (e.buttons) drag(e); });
}

const PRESET_LABELS = {Smile: 'Sorriso', Grin: 'Riso', Open: 'Boca aberta', Surprise: 'Surpresa', Round: 'Boca em O',
  Pucker: 'Bico', Frown: 'Triste', Scrunch: 'Careta', Squint: 'Olhos apertados', Snarl: 'Rosnado', Disgust: 'Nojo',
  Raise: 'Sobrancelhas', Knit: 'Testa franzida', Blink: 'Olhos fechados', Wink: 'Piscadela'};

function movePad() {
  if (!S.rig) return;
  $('gazeDot').style.left = `${50 + (S.rig.gaze.x / 30) * 46}%`;
  $('gazeDot').style.top = `${50 - (S.rig.gaze.y / 25) * 44}%`;
}

function syncPanel() {
  for (const r of S.refreshers) r();
  movePad();
  S.panelStale = false;
  const active = S.rig ? S.rig.presetNames.find((n, i) => S.rig.presetWeights[i] > 0.5) : null;
  const authored = S.rig && (S.rig.weights.some((w) => Math.abs(w) > 1e-3));
  for (const b of $('presets').children) {
    const on = b.dataset.preset ? b.dataset.preset === active : !active && !authored;
    b.setAttribute('aria-pressed', String(on));
  }
}

function clearPresets() {
  if (S.rig && S.rig.presetWeights.some((w) => w !== 0)) { S.rig.presetWeights.fill(0); S.rig.dirty = true; }
  S.panelStale = true;
}

let tween = null;
function goToPreset(name) {
  const rig = S.rig;
  const from = rig.snapshot();
  const to = {w: new Array(rig.weights.length).fill(0), p: new Array(rig.presetWeights.length).fill(0), head: {...rig.head}, gaze: {...rig.gaze}};
  const i = rig.presetNames.indexOf(name);
  if (i >= 0 && !(rig.presetWeights[i] > 0.5)) to.p[i] = 1;
  const start = performance.now();
  cancelAnimationFrame(tween);
  const step = (now) => {
    const t = clamp((now - start) / 240, 0, 1);
    rig.applyBlend(from, to, smoothstep(t));
    S.panelStale = true;
    if (t < 1) tween = requestAnimationFrame(step); else syncPanel();
  };
  tween = requestAnimationFrame(step);
}

function updateFacts() {
  const m = S.avatar?.meta;
  if (!m) return;
  const st = m.stats || {}, fit = S.avatar.info.fit || m.fit || {};
  const rows = [['Gaussianas', m.numGaussians.toLocaleString(NUMBER_LOCALE[getLang()])]];
  if (m.registered) {
    rows.push(['Presas à malha', (st.near ?? 0).toLocaleString(NUMBER_LOCALE[getLang()])], ['Presas ao grafo (cabelo, roupa)', (st.far ?? 0).toLocaleString(NUMBER_LOCALE[getLang()])],
      ['Sintéticas', (st.synthetic ?? 0).toLocaleString(NUMBER_LOCALE[getLang()])]);
    if (fit.residual_mm) rows.push(['Resíduo dos pontos do rosto', `${fit.residual_mm.median.toFixed(1)} mm (mediana)`]);
    if (fit.dense?.dense_rms_mm != null) rows.push(['Malha × superfície do splat', `${fit.dense.dense_rms_mm.toFixed(2)} mm rms`]);
  }
  $('facts').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
}

async function makeThumbnails() {
  const rig = S.rig;
  if (!rig) return;
  const c = $('view');
  const saved = rig.snapshot(), cam = {yaw: camera.yaw, pitch: camera.pitch, distance: camera.distance, target: camera.target.slice()};
  const w = c.width, h = c.height;
  renderer.resize(144, 180);
  renderer.background = PAPER;
  camera.yaw = 0; camera.pitch = 0; camera.distance = 0.8; camera.target = [cam.target[0], cam.target[1] - 0.022, cam.target[2]];
  const m = camera.matrices(144 / 180);
  for (const b of $('presets').children) {
    rig.weights.fill(0); rig.presetWeights.fill(0);
    const i = rig.presetNames.indexOf(b.dataset.preset);
    if (i >= 0) rig.presetWeights[i] = 1;
    rig.dirty = true;
    evaluatePose();
    await renderSorted(m.view, m.proj, 'splat');
    b.style.backgroundImage = `url(${c.toDataURL('image/jpeg', 0.82)})`;
  }
  renderer.background = null;
  renderer.resize(w, h);
  Object.assign(camera, cam); camera.version++;
  rig.applySnapshot(saved);
  evaluatePose();
}

// ----------------------------------------------------------------------------
// Handles (drag points on the face)

const HANDLES = [
  {vertex: 1544, controls: ['browUpL', 'browDownL', 'browKnitL'], pairs: [['browUpL', 'browDownL']]},
  {vertex: 7672, controls: ['browUpR', 'browDownR', 'browKnitR'], pairs: [['browUpR', 'browDownR']]},
  {vertex: 1164, controls: ['blinkL', 'eyeWideL'], pairs: [['blinkL', 'eyeWideL']]},
  {vertex: 7406, controls: ['blinkR', 'eyeWideR'], pairs: [['blinkR', 'eyeWideR']]},
  {vertex: 1411, controls: ['squintL', 'cheekPuffL']},
  {vertex: 7539, controls: ['squintR', 'cheekPuffR']},
  {vertex: 3986, controls: ['sneerL']},
  {vertex: 11298, controls: ['sneerR']},
  {vertex: 4570, controls: ['smileL', 'frownL', 'stretchL', 'pucker'], pairs: [['smileL', 'frownL']]},
  {vertex: 11284, controls: ['smileR', 'frownR', 'stretchR', 'pucker'], pairs: [['smileR', 'frownR']]},
  {vertex: 12272, controls: ['upperLipUp', 'mouthLeft', 'mouthRight'], pairs: [['mouthLeft', 'mouthRight']]},
  {vertex: 12257, controls: ['jawOpen', 'mouthLeft', 'mouthRight'], pairs: [['mouthLeft', 'mouthRight']]},
];

const mirrorName = (n) => n.replace(/(L|R)$/, (s) => (s === 'L' ? 'R' : 'L')).replace(/(Left|Right)$/, (s) => (s === 'Left' ? 'Right' : 'Left'));

function buildHandles() {
  const layer = $('handles');
  layer.innerHTML = '';
  S.handleEls = [];
  if (!S.rig) return;
  for (const h of HANDLES) {
    const vertex = h.vertex;                               // the GNM vertex the handle sits on
    const el = document.createElement('div');
    el.className = 'handle';
    layer.append(el);
    const item = {...h, vertex, el};
    S.handleEls.push(item);
    let last = null;
    el.addEventListener('pointerdown', (e) => { el.setPointerCapture(e.pointerId); el.classList.add('drag'); last = [e.clientX, e.clientY]; e.preventDefault(); });
    el.addEventListener('pointermove', (e) => {
      if (!last) return;
      dragHandle(item, e.clientX - last[0], e.clientY - last[1]);
      last = [e.clientX, e.clientY];
    });
    const end = () => { last = null; el.classList.remove('drag'); syncPanel(); };
    el.addEventListener('pointerup', end); el.addEventListener('pointercancel', end);
  }
}

function placeHandles(viewProj) {
  const layer = $('handles');
  const show = S.handles && S.rig && S.mode !== 'mesh' || (S.handles && S.rig && S.mode === 'mesh');
  layer.style.display = show ? '' : 'none';
  if (!show || !S.handleEls) return;
  const w = layer.clientWidth, h = layer.clientHeight;
  const eye = camera.eye();
  for (const it of S.handleEls) {
    const x = S.verts[it.vertex * 3], y = S.verts[it.vertex * 3 + 1], z = S.verts[it.vertex * 3 + 2];
    const p = project(viewProj, x, y, z, w, h);
    // Hide handles on the far side of the head.
    const facing = (eye[0] - x) * (x - camera.target[0]) + (eye[2] - z) * (z - camera.target[2] + 0.05) > -0.01;
    if (!p || !facing) { it.el.style.display = 'none'; continue; }
    it.el.style.display = '';
    it.el.style.transform = `translate(${p[0]}px, ${p[1]}px)`;
    it.screen = p;
  }
}

/** Direct manipulation: the least change of this handle's controls that moves its point with the mouse. */
function dragHandle(it, dx, dy) {
  const rig = S.rig;
  if (!rig || (!dx && !dy)) return;
  const layer = $('handles');
  const w = layer.clientWidth, h = layer.clientHeight;
  const {viewProj} = currentMatrices();
  const R = S.model.getJointWorldRotation(1);
  const v = it.vertex * 3;
  const base = project(viewProj, S.verts[v], S.verts[v + 1], S.verts[v + 2], w, h);
  if (!base) return;
  const J = [];
  for (const name of it.controls) {
    const f = rig.controlField(name);
    const fx = f[v], fy = f[v + 1], fz = f[v + 2];
    const wx = R[0] * fx + R[1] * fy + R[2] * fz, wy = R[3] * fx + R[4] * fy + R[5] * fz, wz = R[6] * fx + R[7] * fy + R[8] * fz;
    const p = project(viewProj, S.verts[v] + wx, S.verts[v + 1] + wy, S.verts[v + 2] + wz, w, h);
    J.push(p ? [p[0] - base[0], p[1] - base[1]] : [0, 0]);
  }
  // dw = J^T (J J^T + lambda I)^-1 d
  let a = 0, b = 0, c = 0;
  for (const j of J) { a += j[0] * j[0]; b += j[0] * j[1]; c += j[1] * j[1]; }
  const lam = 0.03 * (a + c) + 1e-6;
  a += lam; c += lam;
  const det = a * c - b * b;
  const ux = (c * dx - b * dy) / det, uy = (a * dy - b * dx) / det;
  it.controls.forEach((name, i) => {
    const dw = J[i][0] * ux + J[i][1] * uy;
    nudge(name, dw);
    if (S.mirror && mirrorName(name) !== name && !it.controls.includes(mirrorName(name))) nudge(mirrorName(name), dw);
  });
  for (const [p, n] of it.pairs || []) {
    for (const pair of S.mirror ? [[p, n], [mirrorName(p), mirrorName(n)]] : [[p, n]]) {
      const m = Math.min(rig.getControl(pair[0]), rig.getControl(pair[1]));
      if (m > 0) { rig.setControl(pair[0], rig.getControl(pair[0]) - m); rig.setControl(pair[1], rig.getControl(pair[1]) - m); }
    }
  }
  clearPresets();
}

function nudge(name, dw) {
  if (S.rig.indexOf(name) === undefined) return;
  S.rig.setControl(name, clamp(S.rig.getControl(name) + dw, 0, 1.15));
}

// ----------------------------------------------------------------------------
// Another video -> take, tracked by GNM Prediction on the server

function setStatus(text, live = false) {
  const el = $('driverStatus');
  el.textContent = text; el.classList.toggle('live', live);
}

function sourceOpened(kind) {
  S.live = kind;
  $('driverEmpty').hidden = true;
  $('stopBtn').hidden = false;
  $('trackAllBtn').disabled = !S.videoFile;
}

async function openVideo(file) {
  if (!file) return;
  closeSource();
  setStatus('Abrindo o vídeo…');
  video.srcObject = null;
  video.src = URL.createObjectURL(file);
  video.loop = false;
  await new Promise((res, rej) => { video.onloadeddata = res; video.onerror = () => rej(new Error('formato não suportado pelo navegador')); }).catch((e) => setStatus(`Não consegui abrir o vídeo: ${e.message}`));
  if (!video.videoWidth) return;
  S.videoFile = file; S.videoName = file.name;
  sourceOpened('video');
  TL.duration = video.duration; TL.t = 0; TL.take = null; TL.dirty = true;
  loadRefine();
  setStatus(S.status?.gnmPrediction
    ? 'Vídeo aberto. "Rastrear com o GNM Prediction" acha e segue o rosto nele e grava uma tomada que dirige o avatar.'
    : 'Vídeo aberto. O rastreio é do GNM Prediction, que ainda não está instalado: instale em Configurações.');
}

function closeSource() {
  if (video.srcObject) { for (const t of video.srcObject.getTracks()) t.stop(); video.srcObject = null; }
  if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute('src'); video.load(); }
  S.live = null; S.clipSource = null; S.clipDrawn = null; S.videoFile = null; $('driverFrame').hidden = true;
  $('optClipMesh').checked = false;
  $('trackAllBtn').disabled = true;
  $('stopBtn').hidden = true; $('driverEmpty').hidden = false;
  OV.clear();
  if (S.rig && !TL.take) S.rig.clearTracked();
  setStatus('');
}

/**
 * Tracks the open video with GNM Prediction (server/driver.py): the server fits one identity to the clip and
 * the expression, head pose and gaze of every frame. What comes back is a take, measured from the clip's
 * calmest frame, that drives the avatar; the performer's own mesh is drawn over the video.
 */
async function trackWholeVideo() {
  if (S.live !== 'video' || S.tracking || onOwnClip() || !S.videoFile) return;
  if (!S.status?.gnmPrediction) { setStatus('O rastreio é do GNM Prediction, que ainda não está instalado: instale em Configurações.'); openSettings(); return; }
  stopPlayback();
  S.tracking = true;
  const btn = $('trackAllBtn'), file = S.videoFile, job = `drv-${Date.now().toString(36)}`, began = performance.now();
  btn.disabled = true;
  const clock = () => { const s = Math.round((performance.now() - began) / 1000); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; };
  let finished = false;
  (async () => {
    while (!finished) {
      try {
        const res = await fetch(`/api/jobs/${job}`);
        if (res.ok && !finished) {
          const j = await res.json();
          setStatus(`${j.label}${j.total ? ` (${Math.min(j.done + 1, j.total)} de ${j.total})` : ''} · ${Math.round(j.fraction * 100)}% · ${clock()}`, true);
        }
      } catch (_) { /* keep waiting */ }
      await new Promise((r) => setTimeout(r, 700));
    }
  })();
  try {
    setStatus('Enviando o vídeo para o GNM Prediction…', true);
    const form = new FormData();
    form.append('video', file, file.name);
    form.append('duration', String(video.duration || 0));
    form.append('job', job);
    const take = await (await api('/api/driver/gnm', {method: 'POST', body: form})).json();
    finished = true;
    if (S.videoFile !== file) return;                      // another video was opened meanwhile
    take.name = S.videoName || 'video';
    setTake(take);
    TL.duration = take.frames.length / take.fps; TL.t = 0; video.currentTime = 0;
    const r = take.report;
    setStatus(`Rastreado pelo GNM Prediction: ${r.frames} quadros, os 729 pontos a ${r.median_px} px da malha (mediana)` +
      `${r.notes?.some((n) => n.includes('reaproveitado')) ? '; ajuste já existente deste vídeo reaproveitado' : ` em ${clock()}`}. Quadro neutro: ${take.driver.neutral}.`);
  } catch (err) {
    finished = true;
    setStatus(`O GNM Prediction não conseguiu rastrear este vídeo: ${err.message}`);
  } finally {
    S.tracking = false;
    btn.disabled = !S.videoFile;
  }
}

/**
 * Turns "the avatar's mesh over its own clip" on or off. On: the clip the avatar was made from plays in the
 * capture pane, tied to the timeline, with the mesh of the stage drawn over it through the camera each
 * frame was fitted with. Where the wire leaves the face, the tracking is off there.
 */
// One at a time: opening an avatar and creating one both ask for the clip.
let clipQueue = Promise.resolve();
function showAvatarClip(on) {
  clipQueue = clipQueue.then(() => showAvatarClipNow(on));
  return clipQueue;
}

async function showAvatarClipNow(on) {
  const box = $('optClipMesh');
  S.clipDrawn = null;
  if (!on) { OV.clear(); return; }
  try {
    if (!S.avatar || !S.avatar.meta.bank) throw new Error('Esta opção é para avatares criados de um clipe.');
    if (!TL.take?.clip) {
      const take = await (await api(`/api/avatars/${S.avatar.id}/takes/${S.avatar.meta.take || 'clipe'}`)).json();
      if (!take.clip) throw new Error('Este avatar foi criado antes de a câmera de cada quadro ser guardada. Crie-o de novo com "De um clipe".');
      setTake(take);
    }
    if (S.clipSource !== S.avatar.id) {
      const id = S.avatar.id;
      closeSource();
      video.srcObject = null; video.loop = false;
      video.src = `/api/avatars/${id}/clip`;
      await new Promise((res, rej) => { video.onloadeddata = res; video.onerror = () => rej(new Error('O clipe deste avatar não está guardado. Abra o mesmo vídeo em "Abrir vídeo" e marque a opção de novo.')); });
      sourceOpened('video');
      $('trackAllBtn').disabled = true;                    // the avatar's own clip is already tracked; the button is for another video
      S.clipSource = id; S.videoName = TL.take.name;
      TL.duration = TL.take.frames.length / TL.take.fps; TL.t = 0; TL.dirty = true;
      video.currentTime = 0;
      requestAnimationFrame(applyTimeline);
    }
    box.checked = true;
    setStatus('O clipe do avatar com a malha dele por cima. Reproduza ou arraste a linha do tempo: onde o aramado sai do rosto, o encaixe está errado.');
  } catch (err) {
    box.checked = false;
    setStatus(err.message);
  }
}

/** The mesh of the stage, in its current pose, over the avatar's clip. */
function drawAvatarOnClip() {
  const clip = TL.take.clip, m = S.model;
  if (video.seeking || !video.videoWidth) return;          // wait for the frame: never the wire of one frame over the picture of another
  const i = onOwnClip() ? clipFrameIndex() : clamp(Math.round(TL.t * TL.take.fps), 0, clip.cameras.length - 1), cam = clipCams()[i];
  if (!cam) return;
  const fine = refineOn() ? S.refine.px : null;            // what the refinement adds on the frame beyond its pose, 1/64 px
  if (onOwnClip() && Math.round(TL.t * TL.take.fps) !== i) {  // the pose on the stage is of another frame: bring it to the one on screen
    TL.t = i / TL.take.fps; applyTimeline();
    if (S.rig.dirty) evaluatePose();
  }
  const k = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
  const W = Math.round(video.videoWidth * k), H = Math.round(video.videoHeight * k);
  const stamp = `${i}:${S.poseVersion}:${W}:${refineOn() ? 'r' : 'g'}:${OV.mode}`;
  if (S.clipDrawn === stamp) return;
  S.clipDrawn = stamp;
  if (OV.mode === 'off') { OV.clear(); return; }
  if (!S.clipWire || S.clipWire.model !== m) {
    const nose = [];
    for (let v = 0; v < m.numVertices; ++v) if (m.componentId[v] === 0 && m.regionId[v] === 10) nose.push(v);
    S.clipWire = {model: m, nose, xy: new Float32Array(m.numVertices * 2), depth: new Float32Array(m.numVertices)};
  }
  const {nose, xy, depth} = S.clipWire, V = S.verts, s = cam[9], tx = cam[10], ty = cam[11], tz = cam[12];
  const persp = cam.length >= 29;                           // GNM Prediction's camera: X = Rm p + T, pixel = f X / X_z + c
  const sx = W / clip.width, sy = H / clip.height;          // the cameras are in the pixels of the frames that were fitted
  let mean = 0;
  for (let v = 0; v < m.numVertices; ++v) {
    if (persp) {
      const px = V[v * 3], py = V[v * 3 + 1], pz = V[v * 3 + 2];
      const X = cam[13] * px + cam[14] * py + cam[15] * pz + cam[22];
      const Y = cam[16] * px + cam[17] * py + cam[18] * pz + cam[23];
      const Z = Math.max(cam[19] * px + cam[20] * py + cam[21] * pz + cam[24], 1e-6);
      xy[v * 2] = (cam[25] * X / Z + cam[27]) * sx;
      xy[v * 2 + 1] = (cam[26] * Y / Z + cam[28]) * sy;
      if (fine) {
        const k = (i * m.numVertices + v) * 2;
        xy[v * 2] += fine[k] / 64 * sx; xy[v * 2 + 1] += fine[k + 1] / 64 * sy;
      }
      depth[v] = Z;                                          // distance from the camera
    } else {
      const x = V[v * 3] - tx, y = V[v * 3 + 1] - ty, z = V[v * 3 + 2] - tz;               // q = (p - t) R / s
      xy[v * 2] = (x * cam[0] + y * cam[3] + z * cam[6]) / s * H;
      xy[v * 2 + 1] = -(x * cam[1] + y * cam[4] + z * cam[7]) / s * H;
      depth[v] = x * cam[2] + y * cam[5] + z * cam[8];
    }
    mean += depth[v];
  }
  mean /= m.numVertices;
  let scale = persp ? cam[25] * sx / Math.max(mean, 1e-6) : H / s;
  if (!persp) {                                             // the old cameras do not say which way they look: the nose does
    let front = 0;
    for (const v of nose) front += depth[v] - mean;
    if (front >= 0) for (let v = 0; v < m.numVertices; ++v) depth[v] = -depth[v];
  }
  OV.draw(meshSets(m, true), xy, depth, W, H, scale);
}

/** The performer's own fitted mesh, drawn over the video: the fit to judge before any Gaussian is involved. */
function drawDriverMesh() {
  if (TL.take?.clip && $('optClipMesh').checked && S.live === 'video' && S.rig) { drawAvatarOnClip(); return; }
  const d = TL.take?.driver;
  if (!d || !$('optMesh').checked || S.live !== 'video') return;
  const m = S.model;
  if (!S.driverModel || S.driverModel.take !== TL.take) {
    const sections = {template: m.template, triangles: m.triangles, quads: m.quads, template_joints: m.templateJoints,
      joint_parents: m.jointParents, skinning_weights: m.skinningWeights, joint_identity_basis: m.jointIdentityBasis,
      identity_basis: m.identityBasis, identity_scales: m.identityScales, expression_basis: m.expressionBasis,
      expression_scales: m.expressionScales, component_id: m.componentId, material_id: m.materialId, region_id: m.regionId,
      landmark_indices: m.landmarkIndices, landmark_weights: m.landmarkWeights};
    const dm = new m.constructor(m.meta, sections);
    dm.setIdentityVector(Float32Array.from(d.identity));
    S.driverModel = {take: TL.take, model: dm, verts: new Float32Array(m.numVertices * 3),
      cam: new Float32Array(m.numVertices * 3), xy: new Float32Array(m.numVertices * 2), z: new Float32Array(m.numVertices)};
  }
  const {model: dm, verts, cam, xy, z} = S.driverModel;
  const i = clamp(Math.round(TL.t * TL.take.fps), 0, TL.take.frames.length - 1);
  if (S.driverModel.frame !== i) {
    const sum = dm._exprSum, act = TL.take.active, e = TL.take.frames[i].e, n0 = d.neutralExpression;
    sum.fill(0);
    const holder = {model: dm};                              // the rig's own sum: only the vertices each component moves
    for (let k = 0; k < act.length; ++k) HeadRig.prototype._accumulate.call(holder, sum, act[k], e[k] + n0[k]);
    const g = d.gaze[i];
    dm.setJointRotation(2, -g[1], g[0], 0); dm.setJointRotation(3, -g[1], g[0], 0);
    dm.computeVertices(verts);
    const p = d.pose[i];
    for (let v = 0; v < verts.length; v += 3) {
      const x = verts[v], y = verts[v + 1], z = verts[v + 2];
      cam[v] = p[0] * x + p[1] * y + p[2] * z + p[9];
      cam[v + 1] = p[3] * x + p[4] * y + p[5] * z + p[10];
      cam[v + 2] = p[6] * x + p[7] * y + p[8] * z + p[11];
    }
    S.driverModel.frame = i;
  }
  if (OV.mode === 'off') { OV.clear(); return; }
  const f = d.focal, fy = d.focal_y ?? d.focal, cx = d.centre?.[0] ?? d.width / 2, cy = d.centre?.[1] ?? d.height / 2;
  let mean = 0;
  for (let v = 0, n = m.numVertices; v < n; ++v) {
    const Z = Math.max(cam[v * 3 + 2], 1e-6);
    xy[v * 2] = f * cam[v * 3] / Z + cx; xy[v * 2 + 1] = fy * cam[v * 3 + 1] / Z + cy;
    z[v] = Z; mean += Z;
  }
  OV.draw(meshSets(m, false), xy, z, d.width, d.height, f / Math.max(mean / m.numVertices, 1e-6));
}

/** Zero-phase smoothing of an offline take: the per-frame solve already lags by its own filter. */
function smoothTake(frames) {
  const n = frames.length, k = [0.25, 0.5, 0.25];
  const blur = (get, set) => {
    const src = frames.map(get);
    for (let i = 0; i < n; ++i) {
      const a = src[Math.max(i - 1, 0)], b = src[i], c = src[Math.min(i + 1, n - 1)];
      if (a == null || b == null || c == null) continue;
      set(frames[i], Array.isArray(b) ? b.map((v, d) => k[0] * a[d] + k[1] * v + k[2] * c[d]) : k[0] * a + k[1] * b + k[2] * c);
    }
  };
  blur((f) => f.h, (f, v) => { f.h = v; });
  blur((f) => f.g, (f, v) => { f.g = v; });
}

// ----------------------------------------------------------------------------
// Refined tracking (tools/refine_track.py): the GNM track locked to the clip's own motion. The take carries
// the refined pose of every frame (clip.refine.pose); what is left per vertex comes as pixels on the frame.

const refineOn = () => !!(S.refine && S.refine.take === TL.take && $('optRefine').checked);
const clipCams = () => (refineOn() ? S.refine.cams : TL.take?.clip?.cameras) || [];

async function loadRefine() {
  const take = TL.take, clip = take?.clip, r = clip?.refine;
  const gnmClip = clip?.cameras?.[0]?.length >= 29;
  S.refine = null;
  if (gnmClip && r?.pose?.length === clip.cameras.length && S.avatar) {
    const cams = clip.cameras.map((c, i) => { const d = c.slice(); for (let k = 0; k < 12; ++k) d[13 + k] = r.pose[i][k]; return d; });
    let px = null;
    try {
      px = new Int16Array(await (await api(`/api/avatars/${S.avatar.id}/refine/px`)).arrayBuffer());
      if (px.length !== cams.length * S.model.numVertices * 2) px = null;
    } catch (_) { /* the pose alone still helps */ }
    if (TL.take === take) S.refine = {take, cams, px};
  }
  if (TL.take !== take) return;
  loadExpressionTexture().then((kept) => { if (!kept && TL.take === take) mapClipTexture(); });   // the texture kept with the project, else the clip's own (with the refined cameras when there are any)
  $('optRefine').disabled = !S.refine; $('optRefine').checked = !!S.refine;
  // A clip avatar from an old version of the Studio has no GNM tracking to refine. Say so, and offer the way
  // out, instead of just not showing the button.
  const gnm = !!S.status?.gnmPrediction, old = !!clip?.cameras?.length && !gnmClip;
  $('refineBtn').hidden = !gnmClip || !gnm;
  $('refineLabel').textContent = S.refine ? 'Refazer o refino pela imagem' : 'Refinar o tracking pela imagem';
  $('trackNote').textContent = gnmClip ? (S.refine ? `Refinado: a malha tremia ${r.tremble_before_px.toFixed(1)} px por quadro contra a imagem, agora ${r.tremble_after_px.toFixed(1)} px.` : '')
    : old ? 'Este avatar é de uma versão antiga do Studio e não tem o tracking do GNM Prediction.'
    : S.avatar ? 'Este avatar não veio de um clipe: não há tracking de vídeo para refinar.' : 'Abra um avatar criado de um clipe.';
  $('unrefineBtn').hidden = !S.refine;
  $('retrackBtn').hidden = !clip?.cameras?.length || !gnm;      // any project made from a clip can be tracked again, into a new project
  $('refineInfo').textContent = S.refine
    ? `Tracking refinado: a malha tremia ${r.tremble_before_px.toFixed(1)} px por quadro contra a imagem, agora ${r.tremble_after_px.toFixed(1)} px.`
    : gnmClip ? (gnm ? 'Tracking como o GNM Prediction ajustou, sem refino pela imagem.'
                     : 'Tracking do GNM Prediction. O refino pela imagem precisa do GNM Prediction instalado (Configurações).')
    : old ? 'Este avatar é de uma versão antiga do Studio e não tem o tracking do GNM Prediction: não há o que refinar.' +
            (gnm ? ' Na etapa Rastrear dá para rastrear o mesmo clipe de novo, num projeto novo.' : ' Instale o GNM Prediction em Configurações para rastrear de novo.')
    : '';
  S.clipDrawn = null;
}

/** The avatar's own clip, tracked again by GNM Prediction: a new avatar, made the way "De um clipe" makes one. */
async function retrackWithGnm() {
  if (!S.avatar) return;
  const id = S.avatar.id, name = (S.avatar.meta.name || id).replace(/[\\/:*?"<>|]+/g, ' ').trim() || id;
  const {say, done} = exportNote();
  try {
    say('<p>Buscando o clipe guardado neste avatar…</p>');
    const res = await api(`/api/avatars/${id}/clip`);
    const blob = await res.blob();
    const ext = /webm/.test(blob.type) ? 'webm' : /quicktime/.test(blob.type) ? 'mov' : 'mp4';
    await createFromClip(new File([blob], `${name}.${ext}`, {type: blob.type || 'video/mp4'}));
  } catch (err) { done(`<p class="error">${err.message}</p>`); }
}

async function refineTracking(undo = false) {
  const {say, done} = exportNote();
  if (!S.avatar || !TL.take?.clip) return done('<p class="error">Abra antes um avatar criado de um clipe.</p>');
  const esc = (t) => String(t).replace(/[&<>"]/g, (ch) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[ch]));
  const id = S.avatar.id, take = TL.take, job = `ref-${Date.now().toString(36)}`, began = performance.now();
  let finished = false;
  (async () => {
    while (!finished && !undo) {
      try {
        const res = await fetch(`/api/jobs/${job}`);
        if (res.ok && !finished) {
          const j = await res.json();
          say(progressHtml(j.label, j.total ? `passo ${Math.min(j.done + 1, j.total)} de ${j.total}` : 'em andamento', j.fraction, (performance.now() - began) / 1000));
        }
      } catch (_) { /* keep waiting */ }
      await new Promise((r) => setTimeout(r, 500));
    }
  })();
  try {
    let r = null;
    if (undo) {
      await api(`/api/avatars/${id}/refine`, {method: 'DELETE'});
    } else {
      say(progressHtml('Refinando o tracking', 'medindo o movimento real da imagem, quadro a quadro', 0, 0));
      const form = new FormData();
      form.append('job', job);
      r = await (await api(`/api/avatars/${id}/refine`, {method: 'POST', body: form})).json();
    }
    finished = true;
    const fresh = await (await api(`/api/avatars/${id}/takes/${S.avatar.meta.take || 'clipe'}`)).json();
    if (TL.take === take && S.avatar.id === id) {
      if (fresh.clip?.refine) take.clip.refine = fresh.clip.refine; else delete take.clip.refine;
      await loadRefine();
    }
    done(undo ? '<h3>Refino desfeito</h3><p>O tracking voltou a ser exatamente o que o GNM Prediction ajustou.</p>'
      : `<h3>Tracking refinado</h3><p>A malha tremia <b>${r.tremble_before_px.toFixed(2)} px</b> por quadro contra o movimento real da pele; agora <b>${r.tremble_after_px.toFixed(2)} px</b> (em pixels do clipe, ${r.frames} quadros).</p>` +
        `<p>A pose da cabeça foi corrigida em ${r.pose_turn_deg.toFixed(2)}° e ${r.pose_shift_mm.toFixed(2)} mm por quadro (mediana); o que sobra por vértice, ${r.beyond_pose_px.toFixed(2)} px, fica como ajuste fino.</p>` +
        (r.frame_shift ? `<p><b>O clipe guardado estava ${Math.abs(r.frame_shift)} quadro fora de passo com o tracking</b>; o refino usou o quadro certo.</p>` : '') +
        '<p>Vídeo de tracking, Blender e pele limpa passam a usar o tracking refinado. Em "Clipe deste avatar", desmarque "Usar o tracking refinado" para comparar.</p>' +
        (r.notes?.length ? `<p class="hint">${r.notes.map(esc).join('<br>')}</p>` : ''));
  } catch (err) { finished = true; done(`<p class="error">${err.message}</p>`); }
}

// ----------------------------------------------------------------------------
// Timeline

function setTake(take) {
  if (take.clip?.eyes && take.frames[0] && take.frames[0].g == null) addClipGaze(take, S.avatar?.info?.fit?.base ?? S.avatar?.meta.fit?.base ?? -1);
  TL.take = take;
  loadRefine();
  TL.duration = take.video && isFinite(video.duration) ? video.duration : take.frames.length / take.fps;
  TL.t = 0; TL.dirty = true;
  $('clearTakeBtn').hidden = false;
  requestAnimationFrame(applyTimeline);                      // the readout (time, frame count) follows the new take at once
  api(`/api/avatars/${S.avatar.id}/takes/ultima`, {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(take)}).catch(() => {});
}

function saveKeys() {
  if (!S.avatar) return;
  api(`/api/avatars/${S.avatar.id}/takes/poses`, {method: 'PUT', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({names: S.rig.controlNames, presets: S.rig.presetNames, keys: TL.keys})}).catch(() => {});
}

async function loadKeys() {
  try {
    const names = await (await api(`/api/avatars/${S.avatar.id}/takes`)).json();
    if (!names.includes('poses')) return;
    const doc = await (await fetch(`/api/avatars/${S.avatar.id}/takes/poses`)).json();
    if (doc.keys && JSON.stringify(doc.names) === JSON.stringify(S.rig.controlNames) && JSON.stringify(doc.presets) === JSON.stringify(S.rig.presetNames)) {
      TL.keys = doc.keys;
      if (TL.keys.length && !TL.take) TL.duration = Math.max(10, Math.ceil(TL.keys[TL.keys.length - 1].t + 2));
      TL.dirty = true;
    }
  } catch (_) { /* no keys saved yet */ }
}

const videoSlaved = () => S.live === 'video' && video.readyState >= 2;

function play() {
  if (TL.playing || !S.rig) return;
  if (TL.t >= TL.duration - 1e-3) TL.t = 0;
  TL.playing = true;
  if (videoSlaved()) { video.currentTime = TL.t; video.play().catch(() => {}); }
  $('playBtn').innerHTML = '<svg viewBox="0 0 20 20"><path d="M5 3.5h3.5v13H5zM11.5 3.5H15v13h-3.5z"/></svg>';
  $('playBtn').setAttribute('aria-label', 'Pausar');
}

function stopPlayback() {
  TL.playing = false;
  if (videoSlaved()) video.pause();
  $('playBtn').innerHTML = '<svg viewBox="0 0 20 20"><path d="M6 3.5v13l11-6.5z"/></svg>';
  $('playBtn').setAttribute('aria-label', 'Reproduzir');
  if (S.exporting) finishExport();
}

/** One frame forward or back (or `by` frames), on the frames of the take when there is one. */
function stepFrame(by) {
  if (TL.playing) stopPlayback();
  const fps = TL.take?.fps || TL.fps, last = Math.max(0, Math.round(TL.duration * fps) - (TL.take ? 1 : 0));
  seekTo(clamp(Math.round(TL.t * fps) + by, 0, last) / fps);
}

function seekTo(t) {
  TL.t = clamp(t, 0, TL.duration);
  if (onOwnClip()) {                                          // whole frames, and the video in the middle of the frame
    const k = clamp(Math.round(TL.t * TL.take.fps), 0, TL.take.frames.length - 1);
    TL.t = k / TL.take.fps;
    S.clipMediaTime = null;
    // The middle, where the frame was read when the clip was tracked. A clip of 23.976 fps tracked on a 24 fps
    // grid starts its frame k a little after k / 24: a seek to the start of the slot showed frame k - 1 from the
    // 25th frame on, and the timeline then fell back one frame from where it was put.
    video.currentTime = Math.min((k + 0.5) / TL.take.fps, video.duration - 1e-3);
  } else if (videoSlaved()) video.currentTime = Math.min(TL.t, video.duration - 1e-3);
  TL.dirty = true;
  applyTimeline();
}

// While the avatar's own clip is on the left, everything is locked to the frame the video is actually
// showing: the timeline sits on whole frames of the take, the expression is that frame's (never a blend of
// two), and the camera is that frame's. Otherwise the wire runs half a frame ahead of the picture, which
// reads as loose tracking.
const onOwnClip = () => !!(S.clipSource && S.avatar && S.clipSource === S.avatar.id && TL.take?.clip);

function clipFrameIndex() {
  const fps = TL.take.fps, n = TL.take.frames.length;
  // what the browser says is on screen is the start of a frame; the playhead is anywhere inside one
  const told = S.clipMediaTime != null && !video.seeking;
  return clamp(told ? Math.round(S.clipMediaTime * fps) : Math.floor(video.currentTime * fps + 1e-4), 0, n - 1);
}

function watchClipFrames() {                                  // the presentation time of the frame on screen, where the browser tells
  if (!video.requestVideoFrameCallback) return;
  const tick = (now, meta) => {
    S.clipMediaTime = meta.mediaTime; S.clipDrawn = null;
    // The frame of the clip, the mesh over it and the avatar beside it all go to the screen in this same turn.
    // The browser shows a video frame by itself, and the stage's own loop only comes round on the next screen
    // refresh or the one after: the avatar ran that much behind the picture. So the frame is drawn here, on a
    // canvas over the video, together with the avatar posed for exactly that frame.
    const own = S.avatar && S.screen === 'project' && !S.tracking && !S.busy && !S.exporting && onOwnClip();
    const shown = $('driverFrame');
    if (own) {
      try {
        if (shown.width !== video.videoWidth || shown.height !== video.videoHeight) { shown.width = video.videoWidth; shown.height = video.videoHeight; }
        shown.getContext('2d').drawImage(video, 0, 0, shown.width, shown.height);
        shown.hidden = false;
        const t = clipFrameIndex() / TL.take.fps;
        if (Math.abs(TL.t - t) > 1e-6) { TL.t = t; applyTimeline(); TL.dirty = true; }
        if (S.rig && S.rig.dirty) evaluatePose();
        drawDriverMesh();
        renderStage();
      } catch (_) { shown.hidden = true; /* the stage's loop draws it */ }
    } else if (!shown.hidden) shown.hidden = true;
    video.requestVideoFrameCallback(tick);
  };
  video.requestVideoFrameCallback(tick);
}

function advanceTimeline(dt) {
  if (TL.playing) {
    if (videoSlaved()) {
      TL.t = onOwnClip() ? clipFrameIndex() / TL.take.fps : video.currentTime;
      if (video.ended) { if (TL.loop && !S.exporting) { video.currentTime = 0; video.play().catch(() => {}); } else { stopPlayback(); } }
    } else {
      TL.t += dt;
      if (TL.t >= TL.duration) { if (TL.loop && !S.exporting) TL.t %= TL.duration; else { TL.t = TL.duration; stopPlayback(); } }
    }
    applyTimeline();
  }
}

function applyTimeline() {
  const rig = S.rig;
  if (!rig) return;
  if (TL.take) {
    const fr = TL.take.frames;
    let x = clamp(TL.t * TL.take.fps, 0, fr.length - 1);
    if (onOwnClip()) x = Math.round(x);                       // the frame on screen, not a blend with the next
    const i = Math.floor(x);
    applySample(rig, TL.take.active, fr[i], fr[Math.min(i + 1, fr.length - 1)], x - i, S.takeUse);
  }
  const bw = TL.take?.neutralBase || S.mode === 'mannequin' ? 0 : 1;
  if ((rig.bindWeight ?? 1) !== bw) { rig.bindWeight = bw; rig.dirty = true; }
  const keys = TL.keys;
  if (keys.length && (TL.playing || TL.scrubbing)) {
    let i = 0;
    while (i < keys.length - 1 && keys[i + 1].t <= TL.t) i++;
    const a = keys[i], b = keys[Math.min(i + 1, keys.length - 1)];
    const span = b.t - a.t;
    rig.applyBlend(a.s, b.s, span > 1e-6 ? smoothstep(clamp((TL.t - a.t) / span, 0, 1)) : 0);
    S.panelStale = true;
  }
  const shown = TL.take?.fps || TL.fps;                      // frames of the take when there is one, so "quadro 13" is the clip's frame 13
  const f = Math.round(TL.t * shown), n = Math.round(TL.duration * shown);
  $('frameOut').textContent = `Quadro ${f} / ${n}`;
  $('timeOut').textContent = `${clock(TL.t)} / ${clock(TL.duration)}`;
}

const clock = (t) => `${String(Math.floor(t / 60)).padStart(2, '0')}:${(t % 60).toFixed(2).padStart(5, '0')}`;

function setKey() {
  if (!S.rig) return;
  const snap = S.rig.snapshot();
  const near = TL.keys.find((k) => Math.abs(k.t - TL.t) < 0.5 / TL.fps);
  if (near) near.s = snap; else TL.keys.push({t: +TL.t.toFixed(4), s: snap});
  TL.keys.sort((a, b) => a.t - b.t);
  if (!TL.take && TL.t > TL.duration - 1) TL.duration = Math.ceil(TL.t + 2);
  TL.dirty = true;
  saveKeys();
}

function deleteKey() {
  if (!TL.keys.length) return;
  let best = 0;
  TL.keys.forEach((k, i) => { if (Math.abs(k.t - TL.t) < Math.abs(TL.keys[best].t - TL.t)) best = i; });
  TL.keys.splice(best, 1);
  TL.dirty = true;
  saveKeys();
}

function drawTimeline() {
  const c = $('timeline');
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr);
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  const X = (t) => (t / Math.max(TL.duration, 1e-6)) * w;
  // Frames: a ruler along the top, a mark per frame where they fit, numbered every so many
  const fps = TL.take?.fps || TL.fps, frames = Math.max(1, Math.round(TL.duration * fps)), pxf = w / frames, ruler = 16 * dpr;
  const steps = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000];
  const label = steps.find((s) => s * pxf >= 46 * dpr) || 10000;                 // numbers at least 46 px apart
  const minor = pxf >= 5 * dpr ? 1 : steps.find((s) => s * pxf >= 5 * dpr && label % s === 0) || label;
  ctx.font = `${10 * dpr}px ui-sans-serif, system-ui, sans-serif`; ctx.textBaseline = 'top';
  for (let f = 0; f <= frames; f += minor) {
    const x = Math.round((f / frames) * w), major = f % label === 0;
    ctx.fillStyle = major ? '#5d616b' : '#34373e';
    ctx.fillRect(Math.min(x, w - 1), 0, 1, major ? ruler : 6 * dpr);
    if (major && x < w - 14 * dpr) { ctx.fillStyle = '#9a9ca4'; ctx.fillText(String(f), x + 3 * dpr, 3 * dpr); }
  }
  ctx.fillStyle = '#2c2f35';
  ctx.fillRect(0, ruler, w, 1);
  // Take: mouth opening (filled) and blink (line), so the performance is readable at a glance.
  if (TL.take) {
    const fr = TL.take.frames, n = fr.length;
    const curve = (get, color, fill) => {
      ctx.beginPath();
      for (let x = 0; x <= w; x += 2) {
        const v = clamp(get(fr[Math.min(n - 1, Math.floor((x / w) * n))]), 0, 1);
        const y = h - 9 * dpr - v * (h - 16 * dpr - ruler);
        x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      if (fill) { ctx.lineTo(w, h - 9 * dpr); ctx.lineTo(0, h - 9 * dpr); ctx.closePath(); ctx.fillStyle = color; ctx.fill(); } else { ctx.strokeStyle = color; ctx.lineWidth = dpr; ctx.stroke(); }
    };
    const jawK = TL.take.active.indexOf(TL.take.active.find((k) => k >= 200));
    curve((s) => (s.c?.jawOpen || 0) + Math.abs(s.e[jawK] || 0) * 0.25, 'rgba(147,164,255,.28)', true);
    curve((s) => Math.max(s.c?.blinkL || 0, s.c?.blinkR || 0) * 0.6, 'rgba(255,178,56,.75)', false);
  }
  // Pose keys
  ctx.fillStyle = '#e9e7e2';
  for (const k of TL.keys) {
    const x = X(k.t), y = ruler + 9 * dpr, r = 4.5 * dpr;
    ctx.beginPath(); ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); ctx.fill();
  }
  // Playhead, with the number of the frame it is on
  const px = Math.round(X(TL.t)), now = String(Math.round(TL.t * fps)), tw = ctx.measureText(now).width + 8 * dpr;
  ctx.fillStyle = '#93a4ff';
  ctx.fillRect(px - dpr, 0, 2 * dpr, h);
  const bx = Math.min(Math.max(px - tw / 2, 0), w - tw);
  ctx.fillRect(bx, 0, tw, ruler);
  ctx.fillStyle = '#16171a';
  ctx.fillText(now, bx + 4 * dpr, 3 * dpr);
  TL.dirty = false;
}

// ----------------------------------------------------------------------------
// Export

// "Vídeo do que está na tela": the timeline rendered frame by frame (never in real time, so a heavy avatar
// that draws at 10 frames a second still gives a smooth video of exactly the timeline's length), sent to
// the server and encoded there. With the clip's camera on, only the clip's frame is kept, at its size.
async function exportVideo() {
  if (!S.rig || S.busy) return;
  const {say, done} = exportNote();
  const fps = TL.take?.fps || 30, frames = Math.max(1, Math.round(TL.duration * fps));
  const c = $('view'), job = `vid-${Date.now().toString(36)}`, began = performance.now();
  const mode = S.avatar.meta.registered ? (S.mode === 'mannequin' || S.mode === 'texture' ? 'mesh' : S.mode) : 'splat';
  const keep = {handles: S.handles, t: TL.t, background: renderer.background, wire: renderer.showWire};
  stopPlayback();
  S.busy = true;
  try {
    S.handles = false; renderer.background = S.mode === 'mannequin' ? MANNEQUIN_PAPER : PAPER; renderer.showWire = false;
    const out = document.createElement('canvas'), ctx = out.getContext('2d');
    let batch = new FormData(), inBatch = 0;
    for (let f = 0; f < frames; ++f) {
      TL.t = Math.min(f / fps, TL.duration);
      applyTimeline();
      if (S.rig.dirty) evaluatePose();
      const m = currentMatrices();
      await renderSorted(m.view, m.proj, mode);
      const r = S.clipRect || {x: 0, y: 0, w: c.width, h: c.height}, clip = S.clipRect && TL.take?.clip;
      const W = (clip ? clip.width : r.w) & ~1, H = (clip ? clip.height : r.h) & ~1;
      if (out.width !== W || out.height !== H) { out.width = W; out.height = H; }
      ctx.drawImage(c, r.x, r.y, r.w, r.h, 0, 0, W, H);
      batch.append('frames', await new Promise((res) => out.toBlob(res, 'image/jpeg', 0.95)), `${String(f).padStart(6, '0')}.jpg`);
      if (++inBatch === 12 || f === frames - 1) {
        batch.append('job', job);
        await api('/api/exports/frames', {method: 'POST', body: batch});
        batch = new FormData(); inBatch = 0;
        say(progressHtml('Gravando o vídeo, quadro a quadro', `quadro ${f + 1} de ${frames} · ${(frames / fps).toFixed(1)} s de vídeo a ${fps} fps`, (f + 1) / frames, (performance.now() - began) / 1000));
        await new Promise(requestAnimationFrame);
      }
    }
    const form = new FormData();
    form.append('job', job); form.append('fps', String(fps));
    const tag = (TL.take?.script ? '_roteiro' : '') + (S.mode === 'proxy' ? '_proxy' : S.mode === 'texture' ? '_textura' : S.mode === 'mesh' ? '_malha' : S.mode === 'mannequin' ? '_manequim' : S.mode === 'wire' ? '_avatar_malha' : '_avatar') + (S.clipRect ? '_camera_clipe' : '');
    form.append('name', `${S.avatar.id}${tag}`);
    const r = await (await api('/api/exports/encode', {method: 'POST', body: form})).json();
    if (r.video) saveFromUrl(r.url, `${S.avatar.id}${tag}.mp4`);
    done(`<h3>Vídeo exportado</h3><p>${r.frames} quadros a ${r.fps} fps = <b>${r.seconds} s</b>, a duração da linha do tempo.</p>` +
      `<p>${r.video ? 'O vídeo foi baixado e também está em' : 'Sem codificador de vídeo instalado: os quadros estão em'} <b>${r.path}</b></p>`);
  } catch (err) {
    done(`<p class="error">${err.message}</p>`);
  } finally {
    S.handles = keep.handles; renderer.background = keep.background; renderer.showWire = keep.wire;
    TL.t = keep.t; applyTimeline();
    S.busy = false;
  }
}

function finishExport() { /* the old real-time recorder is gone; exportVideo renders frame by frame */ }

// ----------------------------------------------------------------------------
// Chrome wiring

/**
 * Appearance bank: per region of the face, the three key frames of the avatar's clip whose expression is
 * closest to the one shown now. An expression is the displacement it gives the region's probe vertices.
 */
const BANK_CANDIDATES = 6;

/**
 * Picks, for each region of the face, the key frames of the appearance bank to show and how much of each.
 *
 * The current expression is rebuilt, where the region's probe vertices are concerned, as a mix of at most
 * three key frames with weights that are positive and sum to one: the mix whose displacement comes
 * closest to the current one. Halfway between a relaxed key frame and a frowning one that is half of
 * each, a quarter of the way it is a quarter, so a wrinkle deepens in step with the movement that causes
 * it. (Weighting by distance alone, as before, kept the nearer key frame almost pure until the midpoint
 * and then swapped: a quick dissolve instead of a wrinkle forming.)
 */
function updateBank() {
  const {meta, desc, probes} = S.bank;
  mixKeys(desc, meta.frames, renderer.bankSel, renderer.bankW);
}

/** For each region of the face: the key frames (of `desc`, K of them) to show for the pose on stage, and how much of each. */
function mixKeys(desc, K, sel, weight) {
  const {meta, probes} = S.bank, R = meta.regions.length, P = meta.probes;
  const disp = S.model._exprSum, D = P * 3, M = Math.min(BANK_CANDIDATES, K);
  const x = mixKeys.x || (mixKeys.x = new Float64Array(D));
  const diff = mixKeys.diff || (mixKeys.diff = new Float64Array(BANK_CANDIDATES * D));
  for (let r = 0; r < R; ++r) {
    for (let p = 0; p < P; ++p) { const v = probes[r * P + p] * 3; x[p * 3] = disp[v]; x[p * 3 + 1] = disp[v + 1]; x[p * 3 + 2] = disp[v + 2]; }
    const near = [];                                           // the M nearest key frames
    for (let k = 0; k < K; ++k) {
      let d = 0; const o = (k * R + r) * D;
      for (let i = 0; i < D; ++i) { const e = desc[o + i] - x[i]; d += e * e; }
      if (near.length < M || d < near[near.length - 1][0]) { near.push([d, k]); near.sort((a, b) => a[0] - b[0]); if (near.length > M) near.pop(); }
    }
    const G = new Float64Array(M * M);                         // G[i][j] = (key_i - x) . (key_j - x)
    for (let i = 0; i < M; ++i) { const o = (near[i][1] * R + r) * D; for (let t = 0; t < D; ++t) diff[i * D + t] = desc[o + t] - x[t]; }
    for (let i = 0; i < M; ++i) for (let j = i; j < M; ++j) {
      let g = 0; for (let t = 0; t < D; ++t) g += diff[i * D + t] * diff[j * D + t];
      G[i * M + j] = G[j * M + i] = g;
    }
    const mix = convexMix(G, M);
    for (let j = 0; j < 3; ++j) {
      sel[r * 3 + j] = near[mix.index[j] ?? mix.index[0]][1];
      weight[r * 3 + j] = mix.weight[j] ?? 0;
    }
  }
}

/** The skin's texture for the pose on stage: its own mix of key frames when it came from another video. */
function updateSkinMix() {
  const skin = S.skin;
  if (skin && skin.texDesc && S.bank && skin.avatar === S.avatar?.id) {
    if (!renderer.texSel) { renderer.texSel = new Int32Array(9); renderer.texW = new Float32Array(9); }
    mixKeys(skin.texDesc, skin.K, renderer.texSel, renderer.texW);
  }
  updateSkinColours();
}

/**
 * Minimises |sum w_i v_i|^2 over at most three of M vectors, w >= 0, sum w = 1, given their Gram matrix.
 * Every support of one, two or three vectors is solved in closed form; the best one with no negative
 * weight wins. Returns {index, weight}, largest weight first.
 */
function convexMix(G, M) {
  const g = (i, j) => G[i * M + j];
  let best = Infinity, index = [0], weight = [1];
  const offer = (cost, idx, w) => { if (cost < best - 1e-18) { best = cost; index = idx; weight = w; } };
  for (let a = 0; a < M; ++a) {
    offer(g(a, a), [a], [1]);
    for (let b = a + 1; b < M; ++b) {
      const den = g(a, a) + g(b, b) - 2 * g(a, b);
      if (den > 1e-18) {
        const t = (g(a, a) - g(a, b)) / den;                   // weight of b
        if (t > 0 && t < 1) offer(g(a, a) - t * (g(a, a) - g(a, b)), [a, b], [1 - t, t]);
      }
      for (let c = b + 1; c < M; ++c) {
        // v = v_a + u (v_b - v_a) + s (v_c - v_a): two equations from the gradient
        const bb = den, cc = g(a, a) + g(c, c) - 2 * g(a, c), bc = g(a, a) - g(a, b) - g(a, c) + g(b, c);
        const rb = g(a, a) - g(a, b), rc = g(a, a) - g(a, c), det = bb * cc - bc * bc;
        if (det <= 1e-12 * bb * cc) continue;
        const u = (rb * cc - rc * bc) / det, s = (rc * bb - rb * bc) / det;
        if (u > 0 && s > 0 && u + s < 1) offer(g(a, a) - u * rb - s * rc, [a, b, c], [1 - u - s, u, s]);
      }
    }
  }
  const order = weight.map((w, i) => [w, index[i]]).sort((p, q) => q[0] - p[0]);
  return {index: order.map((o) => o[1]), weight: order.map((o) => o[0])};
}

/** Loads GNM's render UVs and Google's edge-flow texture the first time the mannequin is shown. */
async function ensureMannequin() {
  if (renderer.mq || S.mannequinLoading) return;
  S.mannequinLoading = true;
  try {
    const [uvBuf, blob] = await Promise.all([
      fetch('/models/gnm_head_uvs.bin').then((r) => { if (!r.ok) throw new Error('gnm_head_uvs.bin'); return r.arrayBuffer(); }),
      fetch('/models/gnm_edgeflow_bw_4k.png').then((r) => { if (!r.ok) throw new Error('gnm_edgeflow_bw_4k.png'); return r.blob(); }),
    ]);
    renderer.setMannequinAssets(parseContainer(uvBuf).sections, await createImageBitmap(blob));
    if (S.rig) S.rig.dirty = true;
  } catch (err) {
    console.warn(`Manequim sem a textura de linhas (${err.message}); reabra o Studio com internet para baixar.`);
  } finally { S.mannequinLoading = false; }
}

function setMode(mode) {
  if (mode === 'texture' && !S.texture) {
    showTextureHint();
    return;
  }
  const was = S.mode === 'mannequin', now = mode === 'mannequin';
  S.mode = mode;
  for (const b of $('viewMode').children) b.setAttribute('aria-checked', String(b.dataset.mode === mode));
  if (S.rig && S.avatar?.meta.registered) {
    if (was !== now) {
      // The mannequin is Google's plain GNM head: template identity, neutral base, blue with its quad wire.
      if (now) S.model.resetIdentity(); else S.model.setIdentityVector(Float32Array.from(S.avatar.meta.identity));
      S.rig.bindWeight = now || TL.take?.neutralBase ? 0 : 1;
    }
    renderer.setMeshStyle(now ? 'mannequin' : mode === 'texture' ? 'textured' : 'default');
    if (now || mode === 'texture') ensureMannequin();           // GNM's UVs: the mannequin and the textured head are both drawn by them
    if (mode === 'texture') ensureSkinMap();
    S.rig.dirty = true;
  }
}

// ----------------------------------------------------------------------------
// Screens: Projects, New project, Settings, and the project with its five steps

const SCREENS = ['home', 'new', 'settings', 'project'];
const OV = new MeshOverlay($('driverOverlay'), $('driverSolid'));  // the mesh over the video: grid, surface or nothing

function setOverlay(mode, opacity) {
  if (mode) OV.mode = mode;
  if (opacity != null) OV.opacity = clamp(opacity, 0.1, 1);
  OV.apply();
  if (OV.mode === 'off') OV.clear();
  for (const b of $('overlaySel').children) b.setAttribute('aria-checked', String(b.dataset.overlay === OV.mode));
  $('overlayOpacity').value = String(Math.round(OV.opacity * 100));
  $('overlayOpacity').disabled = OV.mode === 'off';
  S.clipDrawn = null;
  if (S.driverModel) S.driverModel.frame = -1;
  try { localStorage.setItem('facial.overlay', JSON.stringify({mode: OV.mode, opacity: OV.opacity})); } catch (_) { /* private mode */ }
}
const SYMBOL = '<svg viewBox="0 0 48 48" width="64" height="64" aria-hidden="true"><path d="M24 4C33.5 4 39 11 39 20C39 31 32 44 24 44C16 44 9 31 9 20C9 11 14.5 4 24 4Z" fill="none" stroke="#e9e7e2" stroke-width="2.4" stroke-linejoin="round"/><path d="M24 4C30 14 30 32 24 44M9.3 18.5Q25 25 38.7 18.5" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/></svg>';
const STEPS = [
  {name: 'Rastrear', lead: 'O GNM Prediction acha o rosto em cada quadro e ajusta a malha. É a base de todo o resto.'},
  {name: 'Refinar', lead: 'Trava a malha na imagem do clipe para tirar o tremor e o escorregão entre quadros.'},
  {name: 'Textura', lead: 'O mapa do rosto: a pele que a malha veste, respeitando a luz do clipe.'},
  {name: 'Animar', lead: 'Mexa o rosto à mão ou dirija com outro vídeo. As rugas mudam junto com a expressão.'},
  {name: 'Exportar', lead: 'Tudo sai com os quadros exatos do clipe e com a câmera dele.'},
];

async function showScreen(name) {
  if (name === 'settings' && S.screen !== 'settings') S.settingsFrom = S.screen || 'home';
  const was = S.screen;
  S.screen = name;
  if (name !== 'home') { S.thumbTurn++; dropThumbVideo(); }
  for (const n of SCREENS) $(`screen-${n}`).hidden = n !== name;
  if (name === 'home') { if (was === 'project') stopPlayback(); await renderHome(); }
  if (name === 'new') renderNew();
  if (name === 'settings') {
    $('settingsBackLabel').textContent = S.settingsFrom === 'project' && S.avatar ? (S.avatar.info?.name || 'Projeto') : S.settingsFrom === 'new' ? 'Novo projeto' : 'Projetos';
    $('projFolder').textContent = S.status?.projects || 'avatars';
    $('exportsFolder').textContent = S.status?.exports || 'exports';
    loadSettings();
  }
  if (name === 'project') { fitCanvas(); TL.dirty = true; }
}

function syncPills() {
  const st = S.settings || {}, on = !!st.gnmPrediction, dev = (st.gnm_device || 'gpu').toUpperCase();
  for (const id of ['gnmPill', 'gnmPill2']) $(id).classList.toggle('warn', !on);
  $('gnmPillText').textContent = on ? `GNM Prediction instalado, na ${dev}` : 'Falta instalar o GNM Prediction';
  $('gnmPill2Text').textContent = on ? `GNM na ${dev}` : 'GNM não instalado';
}

/** Which of the five steps a project has done, which apply to it, and which comes next. */
function projectSteps(p) {
  const done = [!!p.tracked, !!p.refined, !!p.texture, false, p.exports.length > 0];
  const can = [p.kind !== 'ply', !!p.gnmClip, !!p.registered, !!p.registered, true];
  let next = -1;
  for (const k of [0, 1, 2, 4]) if (can[k] && !done[k]) { next = k; break; }
  return {done, can, next};
}
const NEXT_TEXT = ['rastrear com o GNM Prediction', 'refinar o tracking', 'fazer a textura', '', 'exportar'];

async function renderHome() {
  const grid = $('projGrid');
  let projects = [], fits = [];
  try { projects = await (await api('/api/projects')).json(); } catch (err) { showNote(err.message); }
  try { fits = await (await api('/api/gnm/fits')).json(); } catch (_) { /* the list is optional */ }
  refreshAvatars();
  S.projects = projects;
  if (S.screen !== 'home') return;
  const shots = new Map();                                 // a shot with several people: its characters, P1 first
  for (const p of projects) if (p.group) shots.set(p.group.id, [...(shots.get(p.group.id) || []), p].sort((a, b) => a.group.person - b.group.person));
  const cards = projects.filter((p) => !p.group || shots.get(p.group.id)[0] === p).map((p) => {
    const st = projectSteps(p);
    const cast = p.group ? shots.get(p.group.id) : null;
    const sub = cast ? `${cast.length} personagens` + (p.frames ? `, ${p.frames} quadros` : '')
      : p.kind === 'clip' ? (p.frames ? `${p.frames} quadros` + (p.gnmClip ? '' : ', tracking antigo') : 'De um clipe')
      : p.kind === 'ply' ? '.ply importado, sem malha' : p.registered ? 'De uma foto' : 'Sem malha';
    const title = cast ? p.group.name : p.name;
    const chips = cast ? `<div class="cast" data-i18n="off">${cast.map((q) => `<i style="--who:${q.group.colour}">${escHtml(q.group.label)}</i>`).join('')}</div>` : '';
    const bars = STEPS.map((_, k) => `<i class="${st.done[k] ? 'done' : k === st.next ? 'next' : ''}"></i>`).join('');
    const thumb = S.thumbs[p.id] ? `<img src="${S.thumbs[p.id]}" alt="">` : SYMBOL;
    const next = st.next >= 0 ? `<div class="proj-next">A seguir: ${NEXT_TEXT[st.next]}</div>` : '<div class="proj-next ok">Etapas principais feitas</div>';
    return `<button class="proj-card" data-id="${escHtml(p.id)}" ${p.clip && !S.thumbs[p.id] ? 'data-clip ' : ''}data-name="${escHtml(title.toLowerCase())}"><div class="proj-thumb">${thumb}</div>` +
      `<div class="proj-body"><div><b>${escHtml(title)}</b><small>${sub}</small>${chips}</div><div class="proj-steps" role="img" aria-label="${st.done.filter(Boolean).length} de 5 etapas feitas">${bars}</div>${next}</div></button>`;
  }).join('');
  grid.innerHTML = `<button class="proj-card proj-new" id="projDrop"><svg viewBox="0 0 24 24" width="34" height="34" aria-hidden="true"><path d="M12 16V4m0 0-4 4m4-4 4 4M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>` +
    `<b>Solte um vídeo ou uma foto aqui</b><span>O Facial cria o projeto e rastreia o rosto com o GNM Prediction.</span></button>` + cards +
    (projects.length ? '' : '<p class="proj-empty">Nenhum projeto ainda. Comece por um vídeo da pessoa.</p>');
  for (const card of grid.querySelectorAll('[data-id]')) card.onclick = () => loadAvatar(card.dataset.id).catch((err) => { showScreen('home'); showNote(err.message); });
  const drop = $('projDrop');
  drop.onclick = () => showScreen('new');
  dropTarget(drop, (file) => { showScreen('new'); newTake(file); });
  filterProjects();
  loadThumbs();
  const names = new Set(projects.map((p) => p.name.toLowerCase()));
  const loose = fits.filter((f) => !f.error && f.video && f.input_found && !names.has(String(f.name).toLowerCase()));
  S.fits = fits.filter((f) => !f.error && f.video && f.input_found);
  $('fitsSection').hidden = !loose.length;
  $('fitsList').innerHTML = loose.map((f, i) => `<div class="fit-row"><div><b>${escHtml(f.name)}</b><small>${f.frames} quadros, ${f.width} × ${f.height}</small></div>` +
    `<button class="btn tall" data-fit="${i}">Criar projeto com ele</button></div>`).join('');
  for (const b of $('fitsList').querySelectorAll('[data-fit]')) b.onclick = () => createFromFit(loose[+b.dataset.fit]);
}

/** A frame of each project's clip as its picture: one clip at a time, and the video is let go as soon as the frame is
    drawn, so nothing is left holding a connection when a project opens. */
async function loadThumbs() {
  const turn = ++S.thumbTurn;
  for (const card of [...$('projGrid').querySelectorAll('[data-clip]')]) {
    if (turn !== S.thumbTurn || S.screen !== 'home') return;
    const id = card.dataset.id, v = document.createElement('video');
    v.muted = true; v.playsInline = true; v.preload = 'metadata';
    S.thumbVideo = v;
    try {
      await new Promise((res, rej) => {
        v.onloadedmetadata = () => { v.currentTime = Math.min(0.1, (v.duration || 1) / 2); };
        v.onseeked = res; v.onerror = rej; setTimeout(rej, 8000);
        v.src = `/api/avatars/${encodeURIComponent(id)}/clip?thumb=1`;       // its own address: the browser must never make the project's clip wait for this one
      });
      const w = 500, h = Math.max(2, Math.round(w * v.videoHeight / Math.max(v.videoWidth, 1)));
      const c = document.createElement('canvas'); c.width = w; c.height = h;
      c.getContext('2d').drawImage(v, 0, 0, w, h);
      S.thumbs[id] = c.toDataURL('image/jpeg', 0.8);
      if (card.isConnected) card.querySelector('.proj-thumb').innerHTML = `<img src="${S.thumbs[id]}" alt="">`;
    } catch (_) { /* the symbol stays */ }
    dropThumbVideo();
  }
}

function dropThumbVideo() {
  const v = S.thumbVideo;
  if (v) { v.onloadedmetadata = v.onseeked = v.onerror = null; v.removeAttribute('src'); v.load(); S.thumbVideo = null; }
}

function filterProjects() {
  const q = $('projSearch').value.trim().toLowerCase();
  for (const card of $('projGrid').querySelectorAll('[data-id]')) card.hidden = !!q && !card.dataset.name.includes(q);
}

/** Makes `el` accept one dropped file. */
function dropTarget(el, onFile) {
  el.addEventListener('dragover', (e) => { e.preventDefault(); el.classList.add('over'); });
  el.addEventListener('dragleave', () => el.classList.remove('over'));
  el.addEventListener('drop', (e) => { e.preventDefault(); el.classList.remove('over'); const f = e.dataTransfer?.files?.[0]; if (f) onFile(f); });
}

// New project ----------------------------------------------------------------

const ORIGINS = [
  {id: 'video', title: 'Um vídeo', best: true, accept: 'video/*',
    text: 'O GNM Prediction rastreia o rosto quadro a quadro. O projeto nasce com a câmera do clipe e com as rugas de cada expressão.',
    drop: ['Solte o vídeo aqui', 'MP4 ou MOV, de preferência com o rosto bem iluminado.'],
    steps: ['Rastrear o rosto em cada quadro com o GNM Prediction.', 'Montar o avatar e o banco de rugas a partir do clipe.', 'Refinar o tracking pela imagem e abrir o projeto.'],
    note: 'Alguns minutos na GPU. A barra mostra cada etapa enquanto roda.'},
  {id: 'ready', title: 'Um vídeo já rastreado',
    text: 'Aproveita um tracking que já está no disco. Não rastreia de novo.',
    steps: ['Ler o tracking pronto.', 'Montar o avatar e o banco de rugas.', 'Refinar o tracking pela imagem e abrir o projeto.'],
    note: 'Bem mais rápido: a parte demorada, o rastreamento, já foi feita.'},
  {id: 'photo', title: 'Uma foto', accept: 'image/*',
    text: 'Um avatar a partir de uma imagem só. Serve para testar; as rugas não mudam com a expressão.',
    drop: ['Solte a foto aqui', 'JPG ou PNG, rosto de frente.'],
    steps: ['Ajustar a malha do GNM à foto.', 'Montar o avatar.', 'Abrir o projeto.'],
    note: 'Sem clipe não há o que refinar: essa etapa fica desligada no projeto.'},
  {id: 'ply', title: 'Um arquivo .ply', accept: '.ply',
    text: 'Um splat pronto, treinado em outro lugar.',
    drop: ['Solte o .ply aqui', 'Gaussian splat no formato padrão.'],
    steps: ['Ler o splat.', 'Abrir o projeto só para visualizar e exportar vídeo.'],
    note: 'Entra sem malha: Rastrear, Refinar, Textura e Animar ficam desligadas.'},
];
const NEW = {origin: 'video', file: null, fit: null};

function originOf(file) {
  if (/\.ply$/i.test(file.name)) return 'ply';
  if ((file.type || '').startsWith('image/') || /\.(jpe?g|png|webp)$/i.test(file.name)) return 'photo';
  return 'video';
}

function newTake(file) {
  NEW.origin = originOf(file); NEW.file = file; NEW.fit = null;
  $('newName').value = file.name.replace(/\.[^.]+$/, '');
  renderNew();
}

function renderNew() {
  const o = ORIGINS.find((x) => x.id === NEW.origin) || ORIGINS[0];
  $('newManyRow').hidden = NEW.origin !== 'video';
  $('origins').innerHTML = ORIGINS.map((x) => `<button class="origin" role="radio" aria-checked="${x.id === o.id}" data-origin="${x.id}"><i></i><span><b>${x.title}</b>${x.best ? '<em>Recomendado</em>' : ''}<small>${x.text}</small></span></button>`).join('');
  for (const b of $('origins').children) b.onclick = () => { if (NEW.origin !== b.dataset.origin) { NEW.origin = b.dataset.origin; NEW.file = null; NEW.fit = null; $('newName').value = ''; renderNew(); } };
  const ready = o.id === 'ready', fits = S.fits || [];
  $('newDrop').hidden = ready; $('newFits').hidden = !ready;
  if (ready) {
    $('newFits').innerHTML = fits.length ? fits.map((f, i) => `<div class="fit-row${NEW.fit === f ? ' chosen' : ''}"><div><b>${escHtml(f.name)}</b><small>${f.frames} quadros, ${f.width} × ${f.height}</small></div>` +
      `<button class="btn tall" data-fit="${i}">${NEW.fit === f ? 'Escolhido' : 'Escolher'}</button></div>`).join('')
      : '<p class="well-note">Nenhum vídeo rastreado nesta máquina ainda. Comece por <b>Um vídeo</b>.</p>';
    for (const b of $('newFits').querySelectorAll('[data-fit]')) b.onclick = () => { NEW.fit = fits[+b.dataset.fit]; $('newName').value = NEW.fit.name; renderNew(); };
  } else {
    $('newDropTitle').textContent = NEW.file ? NEW.file.name : o.drop[0];
    $('newDropHint').textContent = NEW.file ? `${(NEW.file.size / 1e6).toFixed(NEW.file.size > 1e7 ? 0 : 1)} MB. Solte outro arquivo para trocar.` : o.drop[1];
    $('newPick').textContent = NEW.file ? 'Trocar arquivo…' : 'Escolher arquivo…';
  }
  $('newSteps').innerHTML = o.steps.map((t) => `<li><span>${t}</span></li>`).join('');
  const needs = (o.id === 'video' || o.id === 'photo') && !S.status?.gnmPrediction;
  $('newNote').innerHTML = needs ? 'O GNM Prediction ainda não está instalado nesta máquina. <button class="crumb" id="newInstall"><b>Instalar em Configurações</b></button>' : o.note;
  if (needs) $('newInstall').onclick = openSettings;
  $('newWhere').textContent = `Fica em ${S.status?.projects || 'avatars'}, com tudo dentro.`;
  $('newCreate').disabled = needs || !(ready ? NEW.fit : NEW.file);
}

function pickNewFile() {
  const o = ORIGINS.find((x) => x.id === NEW.origin);
  const input = document.createElement('input');
  input.type = 'file'; input.accept = o.accept || '';
  input.onchange = () => { const f = input.files[0]; if (f) { NEW.file = f; if (!$('newName').value.trim()) $('newName').value = f.name.replace(/\.[^.]+$/, ''); renderNew(); } };
  input.click();
}

async function createProject() {
  const name = $('newName').value.replace(/[\\/:*?"<>|]+/g, ' ').trim();
  const {origin, file, fit} = NEW;
  NEW.file = null; NEW.fit = null;
  if (origin === 'ready') { if (fit) await createFromFit(fit, name || fit.name); return; }
  if (!file) return;
  const ext = (file.name.match(/\.[^.]+$/) || [''])[0];
  const named = name ? new File([file], name + ext, {type: file.type}) : file;
  if (origin === 'video') await createFromClip(named, $('newMany').checked);
  else if (origin === 'photo') await createFromPhoto(named);
  else await importPly(named);
}

// The project: five steps ----------------------------------------------------

function buildSteps() {
  const nav = $('steps');
  STEPS.forEach((st, k) => {
    const b = document.createElement('button');
    b.className = 'step'; b.dataset.step = String(k + 1);
    b.innerHTML = `<i>${k + 1}</i><span><b>${st.name}</b><small></small></span>`;
    b.onclick = () => setStep(k + 1);
    nav.append(b);
  });
}

function setStep(n) {
  S.step = Math.min(Math.max(n, 1), 5);
  $('screen-project').dataset.step = String(S.step);
  const st = STEPS[S.step - 1];
  for (let k = 1; k <= 5; ++k) $(`step-${k}`).hidden = k !== S.step;
  for (const b of $('steps').querySelectorAll('.step')) { if (+b.dataset.step === S.step) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current'); }
  $('stepCount').textContent = `Etapa ${S.step} de 5`;
  $('stepTitle').textContent = st.name;
  $('stepLead').textContent = st.lead;
  $('nextStep').hidden = S.step === 5;
  if (S.step < 5) $('nextStepLabel').textContent = `Próxima etapa: ${STEPS[S.step].name}`;
  if (S.step === 4) syncPanel(true);
  refreshProject();
}

function setSplit(mode) {
  $('center').dataset.split = mode;
  for (const b of $('splitSel').children) b.setAttribute('aria-checked', String(b.dataset.split === mode));
  S.clipDrawn = null; TL.dirty = true;
  requestAnimationFrame(fitCanvas);
}

async function refreshProject() {
  const id = S.avatar?.id;
  if (!id || S.screen !== 'project') return;
  try { const p = await (await api(`/api/projects/${id}`)).json(); if (S.avatar?.id === id) S.project = p; } catch (_) { /* keep what we had */ }
  if (S.stepAuto && S.project?.id === id) {                  // just opened: land on the step that comes next for this project
    S.stepAuto = false;
    const st = projectSteps(S.project), want = st.next >= 0 ? st.next + 1 : 4;
    if (want !== S.step) return setStep(want);
  }
  syncSteps();
}

function syncSteps() {
  const p = S.project;
  if (!p || p.id !== S.avatar?.id) return;
  const st = projectSteps(p), tex = p.texture;
  const text = [
    p.tracked ? (p.kind === 'photo' ? 'Feito: ajustado à foto' : `Feito: ${p.frames} quadros`) : p.kind === 'ply' ? 'Não se aplica a um .ply' : p.frames ? 'Tracking antigo: rastrear de novo' : 'A fazer',
    p.refined ? 'Feito' : p.gnmClip ? 'A fazer' : 'Só para clipes rastreados',
    tex ? `Feita: ${tex.kind === 'clip' ? 'deste clipe' : tex.kind === 'image' ? 'de uma imagem' : 'de outro vídeo'}` : p.registered ? 'A fazer' : 'Não se aplica a um .ply',
    !p.registered ? 'Não se aplica a um .ply' : TL.take && !TL.take.clip ? 'Tomada carregada' : 'Opcional',
    p.exports.length ? `${p.exports.length} ${p.exports.length === 1 ? 'arquivo exportado' : 'arquivos exportados'}` : 'Nada exportado ainda',
  ];
  $('steps').querySelectorAll('.step').forEach((b, k) => {
    b.classList.toggle('done', st.done[k]); b.classList.toggle('next', k === st.next); b.classList.toggle('off', !st.can[k]);
    b.querySelector('i').textContent = st.done[k] ? '✓' : String(k + 1);
    b.querySelector('small').textContent = text[k];
  });
  $('trackState').innerHTML = p.gnmClip ? `<b>Rastreado pelo GNM Prediction.</b> ${p.frames} quadros, com a câmera de cada um.`
    : p.kind === 'photo' && p.tracked ? '<b>Ajustado à foto pelo GNM Prediction.</b>'
    : p.kind === 'ply' ? 'Um .ply importado não tem malha: não há o que rastrear.'
    : p.frames ? '<b>Tracking de uma versão antiga.</b> Rastreie o clipe de novo para ter o do GNM Prediction.' : '';
  $('checkFitBtn').disabled = !p.clip || !p.frames;
  $('exportState').textContent = p.exports.length ? `Já exportado em ${S.status?.exports || 'exports'}: ${p.exports.slice(0, 8).join(', ')}${p.exports.length > 8 ? '…' : ''}` : '';
}

/** A project has just been opened: its name, its clip beside the avatar, and the step that comes next. */
function enterProject() {
  const meta = S.avatar.meta, clip = !!meta.bank;
  const name = S.avatar.info?.name || meta.name || S.avatar.id;
  $('projName').textContent = name;
  syncPeople();
  document.title = `${name} · Facial`;
  S.project = (S.projects || []).find((p) => p.id === S.avatar.id) || null;
  setSplit(clip ? 'both' : 'avatar');
  for (const b of $('splitSel').children) b.disabled = !clip && b.dataset.split !== 'avatar';
  const st = S.project ? projectSteps(S.project) : {next: clip ? 1 : 3};
  S.stepAuto = true;
  setStep(st.next >= 0 ? st.next + 1 : 4);
}

async function checkFit() {
  if ($('center').dataset.split === 'avatar') setSplit('both');
  $('optClipMesh').checked = true;
  await showAvatarClip(true);
  if (S.avatar?.meta.registered && S.mode === 'splat') setMode('wire');
  if (!TL.playing) { seekTo(0); play(); }
}

function bindScreens() {
  buildSteps();
  $('newProjBtn').onclick = () => showScreen('new');
  $('newBack').onclick = () => showScreen('home');
  $('backHome').onclick = () => { document.title = 'Facial'; showScreen('home'); };
  $('settingsBack').onclick = () => showScreen(S.settingsFrom === 'project' && S.avatar ? 'project' : S.settingsFrom === 'new' ? 'new' : 'home');
  for (const id of ['gnmPill', 'gnmPill2', 'homeSettingsBtn', 'trackSettingsBtn']) $(id).onclick = openSettings;
  $('projSearch').oninput = filterProjects;
  $('newPick').onclick = pickNewFile;
  dropTarget($('newDrop'), newTake);
  $('newCreate').onclick = () => createProject();
  $('nextStep').onclick = () => setStep((S.step || 1) + 1);
  $('splitSel').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b && !b.disabled) setSplit(b.dataset.split); });
  $('checkFitBtn').onclick = () => checkFit();
  $('overlaySel').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) setOverlay(b.dataset.overlay); });
  $('overlayOpacity').oninput = (e) => setOverlay(null, +e.target.value / 100);
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem('facial.overlay') || '{}'); } catch (_) { saved = {}; }
  setOverlay(['wire', 'solid', 'off'].includes(saved.mode) ? saved.mode : 'wire', typeof saved.opacity === 'number' ? saved.opacity : 0.6);
  $('videoFile').addEventListener('change', () => { for (const b of $('splitSel').children) b.disabled = false; if ($('center').dataset.split === 'avatar') setSplit('both'); });
  window.addEventListener('dragover', (e) => e.preventDefault());          // a file dropped beside a target must not replace the page
  window.addEventListener('drop', (e) => e.preventDefault());
  setInterval(refreshProject, 4000);                                       // jobs (refine, texture, exports) finish on their own time
  syncPills();
}

function bindChrome() {
  $('avatarSelect').addEventListener('change', (e) => { if (e.target.value) loadAvatar(e.target.value); });
  $('clipFile').onchange = (e) => { createFromClip(e.target.files[0]); e.target.value = ''; };
  $('optBank').onchange = (e) => { renderer.bankOn = e.target.checked; updateSkinMix(); };
  $('photoFile').addEventListener('change', (e) => { createFromPhoto(e.target.files[0]); e.target.value = ''; });
  $('importFile').addEventListener('change', (e) => { importPly(e.target.files[0]); e.target.value = ''; });
  $('viewMode').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b && S.avatar?.meta.registered) setMode(b.dataset.mode); });
  const toggle = (id, key) => { $(id).onclick = () => { S[key] = !S[key]; $(id).setAttribute('aria-pressed', String(S[key])); }; };
  toggle('handlesBtn', 'handles'); toggle('mirrorBtn', 'mirror');
  $('exportBtn').onclick = exportVideo;
  $('exportTrackBtn').onclick = exportTracking;
  $('exportBlenderBtn').onclick = exportBlender;
  $('texOwnBtn').onclick = () => makeTexture('clip');
  $('texVideoBtn').onclick = pickTextureVideo;
  $('texExprBtn').onclick = pickExpressionVideo;
  $('texAnimBtn').onclick = exportTextureVideo;
  $('texBackBtn').onclick = backToClipTexture;
  $('texImageBtn').onclick = () => { $('texImageFile').value = ''; $('texImageFile').click(); };
  $('texImageFile').onchange = (e) => { if (e.target.files[0]) makeTexture('image', {file: e.target.files[0]}); };
  $('texViewBtn').onclick = () => showTexture();
  $('exportMapBtn').onclick = exportMap;
  $('exportCleanBtn').onclick = exportComposite;
  $('exportTexGlbBtn').onclick = exportTexturedMesh;
  $('trackSettingsBtn').onclick = openSettings;
  $('deviceSel').addEventListener('click', (e) => { const b = e.target.closest('[data-device]'); if (b) setDevice(b.dataset.device); });
  $('sizeSel').addEventListener('click', (e) => { const b = e.target.closest('[data-size]'); if (b) setAvatarSize(b.dataset.size); });
  $('langSel').addEventListener('click', (e) => { const b = e.target.closest('[data-lang]'); if (b) chooseLanguage(b.dataset.lang); });
  $('langPick').addEventListener('change', (e) => chooseLanguage(e.target.value));
  syncLanguage();
  $('deviceTestBtn').onclick = testDevice;
  $('gnmInstallBtn').onclick = installGnm;
  $('resetPose').onclick = () => { if (S.rig) goToPreset(''); if (S.rig) { S.rig.head = {yaw: 0, pitch: 0, roll: 0}; S.rig.gaze = {x: 0, y: 0}; S.rig.dirty = true; } };
  $('sideSel').addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    S.side = b.dataset.side;
    for (const x of $('sideSel').children) x.setAttribute('aria-checked', String(x === b));
    syncPanel();
  });
  for (const tab of document.querySelectorAll('.tabs [role="tab"]')) {
    tab.onclick = () => {
      for (const t of document.querySelectorAll('.tabs [role="tab"]')) t.setAttribute('aria-selected', String(t === tab));
      for (const p of document.querySelectorAll('.pane')) p.hidden = p.id !== `pane-${tab.dataset.tab}`;
      syncPanel();
    };
  }
  $('cameraReset').onclick = () => { camera.reset(); syncPanel(); };
  $('optMesh').onchange = () => { OV.clear(); if (S.driverModel) S.driverModel.frame = -1; };
  $('optSynthetic').onchange = (e) => { renderer.hideSynthetic = !e.target.checked; };

  // Capture
  $('optClipMesh').onchange = (e) => showAvatarClip(e.target.checked);
  $('optRefine').onchange = () => { S.clipDrawn = null; };
  $('refineBtn').onclick = () => refineTracking();
  $('unrefineBtn').onclick = () => refineTracking(true);
  $('retrackBtn').onclick = () => retrackWithGnm();
  const syncCam = () => { for (const b of $('camMode').children) b.setAttribute('aria-checked', String((b.dataset.cam === 'clip') === $('optClipCam').checked)); };
  $('camMode').addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    $('optClipCam').checked = b.dataset.cam === 'clip';
    Promise.resolve($('optClipCam').onchange({target: $('optClipCam')})).then(syncCam);
  });
  S.syncCam = syncCam;
  for (const menu of document.querySelectorAll('details.menu')) {          // a menu closes once something in it is chosen, or on a click elsewhere
    menu.addEventListener('click', (e) => { if (e.target.closest('.menu-list button')) menu.open = false; });
  }
  document.addEventListener('click', (e) => { for (const menu of document.querySelectorAll('details.menu[open]')) if (!menu.contains(e.target)) menu.open = false; });
  $('optClipCam').onchange = async (e) => {
    if (e.target.checked && !TL.take?.clip && !$('optClipMesh').disabled) {      // the clip's camera comes with the clip's take
      $('optClipMesh').checked = true;
      await showAvatarClip(true);
    }
    const clip = TL.take?.clip;
    if (e.target.checked && !(clip?.cameras?.[0]?.length >= 29)) {
      e.target.checked = false;
      const {done} = exportNote();
      done(`<p>${!$('optClipMesh').disabled && !clip ? 'Não consegui carregar o clipe deste avatar, então não há câmera do vídeo para usar.'
        : clip ? 'Este avatar é de uma versão antiga do Studio e não tem a câmera do clipe. Crie-o de novo a partir do clipe, com o GNM Prediction.'
        : 'Só avatares criados de um clipe têm a câmera do vídeo.'}</p>`);
    }
  };
  $('videoBtn').onclick = () => $('videoFile').click();
  $('videoFile').addEventListener('change', (e) => { openVideo(e.target.files[0]); e.target.value = ''; });
  $('stopBtn').onclick = () => { S.tracking = false; stopPlayback(); closeSource(); };
  $('trackAllBtn').onclick = trackWholeVideo;
  // Which parts of a take reach the avatar.
  const opt = (id, key) => { $(id).onchange = (e) => { S.takeUse[key] = e.target.checked; applyTimeline(); TL.dirty = true; }; };
  opt('optExpr', 'expression'); opt('optHead', 'head'); opt('optGaze', 'gaze');

  // Transport
  $('playBtn').onclick = () => (TL.playing ? stopPlayback() : play());
  $('toStart').onclick = () => seekTo(0);
  $('prevFrame').onclick = () => stepFrame(-1);
  $('nextFrame').onclick = () => stepFrame(1);
  $('loopBtn').onclick = () => { TL.loop = !TL.loop; $('loopBtn').setAttribute('aria-pressed', String(TL.loop)); };
  $('keyBtn').onclick = setKey;
  $('delKeyBtn').onclick = deleteKey;
  $('clearTakeBtn').onclick = () => {
    TL.take = null; S.rig?.clearTracked(); $('clearTakeBtn').hidden = true; TL.dirty = true;
    if (S.rig) { S.rig.bindWeight = 1; S.rig.dirty = true; }
  };
  $('h3Btn').onclick = openH3;
  $('charBtn').onclick = () => openCharacter(() => (TL.take?.frames?.length && TL.take.active?.length ? {name: TL.take.name || S.avatar?.id || 'tomada', fps: TL.take.fps || 30, active: Array.from(TL.take.active), frames: TL.take.frames.map((f) => Array.from(f.e))} : null)).catch((err) => showNote(err.message));
  $('speechBtn').onclick = () => $('speechFile').click();
  $('speechFile').onchange = (e) => { speakFromAudio(e.target.files[0]); e.target.value = ''; };
  $('scriptBtn').onclick = async () => {
    if (!S.rig) return;
    try {
      stopPlayback();
      const take = await (await api('/api/script')).json();
      S.rig.resetAuthored();
      setTake(take);
      applyTimeline();
    } catch (err) { alert(`Não consegui carregar o roteiro: ${err.message || err}`); }
  };
  const tl = $('timeline');
  const scrub = (e) => { const r = tl.getBoundingClientRect(); seekTo(((e.clientX - r.left) / r.width) * TL.duration); };
  tl.addEventListener('pointerdown', (e) => { tl.setPointerCapture(e.pointerId); TL.scrubbing = true; scrub(e); });
  tl.addEventListener('pointermove', (e) => { if (TL.scrubbing) scrub(e); });
  const endScrub = () => { TL.scrubbing = false; syncPanel(); };
  tl.addEventListener('pointerup', endScrub); tl.addEventListener('pointercancel', endScrub);

  // Viewport camera
  const view = $('view');
  let drag = null;
  view.addEventListener('pointerdown', (e) => { view.setPointerCapture(e.pointerId); drag = {x: e.clientX, y: e.clientY, pan: e.button !== 0 || e.shiftKey}; });
  view.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) camera.pan(dx / view.clientHeight, dy / view.clientHeight, currentMatrices().view);
    else camera.orbit(dx * 0.006 * camera.upSign, dy * 0.006);
    S.panelStale = true;
  });
  const endDrag = () => { drag = null; };
  view.addEventListener('pointerup', endDrag); view.addEventListener('pointercancel', endDrag);
  view.addEventListener('wheel', (e) => { e.preventDefault(); camera.zoom(Math.exp(e.deltaY * 0.0012)); }, {passive: false});
  view.addEventListener('contextmenu', (e) => e.preventDefault());

  window.addEventListener('keydown', (e) => {
    if (e.target.matches('input, select, textarea')) return;
    if (e.code === 'Space') { e.preventDefault(); TL.playing ? stopPlayback() : play(); }
    else if (e.key === 'k' || e.key === 'K') setKey();
    else if (e.key === 'Home') seekTo(0);
    else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      if (S.screen !== 'project' || e.ctrlKey || e.metaKey || e.altKey) return;
      e.preventDefault();
      stepFrame((e.key === 'ArrowRight' ? 1 : -1) * (e.shiftKey ? 10 : 1));
    }
  });
  window.addEventListener('resize', () => { TL.dirty = true; });
  applyTimeline();
}

// Small surface for automated checks and for poking at things from the console.
watchClipFrames();
window.mesh = {mapVideoTexture, saveExpressionTexture, loadExpressionTexture, exportTextureVideo, OV, setOverlay, showScreen, setStep, setSplit, renderHome, NEW, convexMix, showAvatarClip, S, TL, renderer, camera, loadAvatar, seekTo, setMode, syncPanel, renderSorted, currentMatrices, evaluatePose, setTake, submitClip, refreshAvatars, drawDriverMesh, clipFrameIndex};

boot();
