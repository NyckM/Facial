// A take on the rig: one frame of it, or a blend of two neighbours.
//
// A take is {fps, active, frames[{e, c, h, g}]}: per frame the expression coefficients of the `active` GNM
// components (e), named controls (c), the turn of the head as an axis-angle vector (h) and the gaze as two
// angles (g), all measured from the take's neutral frame. Takes come from the avatar's own clip, from another
// video tracked by GNM Prediction, or from the expression script.

/** Puts frame a (blended towards b by t) on the rig. use: which parts of the take reach it. */
export function applySample(rig, active, a, b, t, use = {expression: true, head: true, gaze: true}) {
  if (!rig.trackedExpression || rig.trackedExpression.length !== rig.model.expressionDim || rig._ownTracked !== true) {
    rig.trackedExpression = new Float32Array(rig.model.expressionDim); rig._ownTracked = true;
  }
  rig.trackedActive = active;
  const ex = rig.trackedExpression;
  const on = use.expression !== false;
  for (let i = 0; i < active.length; ++i) ex[active[i]] = on ? a.e[i] + ((b ? b.e[i] : a.e[i]) - a.e[i]) * t : 0;
  rig.tracked.fill(0);
  if (on) {
    for (const [name, v] of Object.entries(a.c || {})) {
      const i = rig.indexOf(name);
      if (i !== undefined) rig.tracked[i] = v * (1 - t);
    }
    if (b) for (const [name, v] of Object.entries(b.c || {})) {
      const i = rig.indexOf(name);
      if (i !== undefined) rig.tracked[i] += v * t;
    } else for (const [name, v] of Object.entries(a.c || {})) {
      const i = rig.indexOf(name);
      if (i !== undefined) rig.tracked[i] = v;
    }
  }
  const mix = (p, q, n) => p ? Array.from({length: n}, (_, i) => p[i] + ((q ? q[i] : p[i]) - p[i]) * t) : null;
  rig.trackedHead = use.head !== false ? mix(a.h, b?.h, 3) : null;
  const g = use.gaze !== false ? mix(a.g, b?.g, 2) : null;
  rig.trackedGaze = g ? {x: g[0], y: g[1]} : null;
  rig.dirty = true;
}

/**
 * The gaze of a clip's own take. GNM Prediction fits each eyeball against the head (clip.eyes: per frame, the rotation
 * vector of the left eye and of the right one); the avatar's eyes were captured as they were on the base frame, so
 * what turns them is the difference to that frame, as the two angles the rig takes (to the side, up).
 */
export function addClipGaze(take, base) {
  const eyes = take.clip?.eyes, frames = take.frames;
  if (!eyes || eyes.length !== frames.length || !frames.length) return false;
  const mean = (e) => [(e[0] + e[3]) / 2, (e[1] + e[4]) / 2];
  if (!(base >= 0 && base < frames.length)) {                // not told: the base frame is the one the expressions are measured from
    let least = Infinity;
    for (let f = 0; f < frames.length; ++f) {
      let n = 0;
      for (const v of frames[f].e) n += Math.abs(v);
      if (n < least) { least = n; base = f; }
    }
  }
  const b = mean(eyes[base]);
  for (let f = 0; f < frames.length; ++f) {
    const m = mean(eyes[f]);
    frames[f].g = [+(m[1] - b[1]).toFixed(5), +(-(m[0] - b[0])).toFixed(5)];
  }
  return true;
}
