// The video as the texture of the mesh.
//
// The Gaussians carry what one photo saw. Skin that photo could not see has no colour of its own: the part of an
// upper lid folded away while the eye is open, the side of the nose turned from the camera. When the lid closes or
// the head turns, that skin shows, and what was drawn there was stretched from its surroundings.
//
// Here every key frame of the clip is projected onto the tracked mesh as it was posed on that frame: each vertex
// of the skin that the frame really sees (not hidden, not edge on, not on an outline) takes the pixel it lands on.
// A lid is seen closed on the frames where the eye is closed, so that is where its texture comes from. The
// renderer draws the mesh with these colours under the Gaussians, mixed between key frames as the face moves.

/** Unit vertex normals of a mesh, area-weighted. */
export function vertexNormals(tri, verts, V, out = new Float32Array(V * 3)) {
  out.fill(0);
  for (let t = 0; t < tri.length; t += 3) {
    const a = tri[t] * 3, b = tri[t + 1] * 3, c = tri[t + 2] * 3;
    const ux = verts[b] - verts[a], uy = verts[b + 1] - verts[a + 1], uz = verts[b + 2] - verts[a + 2];
    const vx = verts[c] - verts[a], vy = verts[c + 1] - verts[a + 1], vz = verts[c + 2] - verts[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    out[a] += nx; out[a + 1] += ny; out[a + 2] += nz;
    out[b] += nx; out[b + 1] += ny; out[b + 2] += nz;
    out[c] += nx; out[c + 1] += ny; out[c + 2] += nz;
  }
  for (let v = 0; v < V; ++v) {
    const l = Math.hypot(out[v * 3], out[v * 3 + 1], out[v * 3 + 2]) || 1;
    out[v * 3] /= l; out[v * 3 + 1] /= l; out[v * 3 + 2] /= l;
  }
  return out;
}

/**
 * One frame onto the mesh. cam: GNM Prediction's camera of that frame (X = Rm p + T, pixel = f X / Z + c, in the
 * pixels of the frames that were fitted, fit = [width, height]); fine: what the refinement adds per vertex, 1/64 px,
 * or null; image: the frame's RGBA pixels, W x H. Writes rgb and how far the frame can be trusted there (0..255)
 * for every vertex into out[V * 4].
 */
export function mapFrame(model, verts, cam, fit, fine, fineAt, image, W, H, out, scratch = {}, mouth = null) {
  const V = model.numVertices, tri = model.triangles, comp = model.componentId, region = model.regionId;
  const sx = W / fit[0], sy = H / fit[1];
  const px = scratch.px || (scratch.px = new Float32Array(V)), py = scratch.py || (scratch.py = new Float32Array(V));
  const pz = scratch.pz || (scratch.pz = new Float32Array(V)), face = scratch.face || (scratch.face = new Float32Array(V));
  const n = vertexNormals(tri, verts, V, scratch.n || (scratch.n = new Float32Array(V * 3)));
  if (!scratch.zb || scratch.zb.length !== W * H) scratch.zb = new Float32Array(W * H);
  const zb = scratch.zb; zb.fill(Infinity);
  for (let v = 0; v < V; ++v) {
    const x = verts[v * 3], y = verts[v * 3 + 1], z = verts[v * 3 + 2];
    const X = cam[13] * x + cam[14] * y + cam[15] * z + cam[22];
    const Y = cam[16] * x + cam[17] * y + cam[18] * z + cam[23];
    const Z = Math.max(cam[19] * x + cam[20] * y + cam[21] * z + cam[24], 1e-6);
    px[v] = (cam[25] * X / Z + cam[27]) * sx; py[v] = (cam[26] * Y / Z + cam[28]) * sy; pz[v] = Z;
    if (fine) { const k = (fineAt + v) * 2; px[v] += fine[k] / 64 * sx; py[v] += fine[k + 1] / 64 * sy; }
    const nx = n[v * 3], ny = n[v * 3 + 1], nz = n[v * 3 + 2], l = Math.hypot(X, Y, Z);
    face[v] = -((cam[13] * nx + cam[14] * ny + cam[15] * nz) * X + (cam[16] * nx + cam[17] * ny + cam[18] * nz) * Y + (cam[19] * nx + cam[20] * ny + cam[21] * nz) * Z) / l;
  }
  // what is nearest to the camera in every pixel (pixel ix covers ix .. ix + 1, sampled at its middle)
  for (let t = 0; t < tri.length; t += 3) {
    const a = tri[t], b = tri[t + 1], c = tri[t + 2];
    const xa = px[a] - 0.5, ya = py[a] - 0.5, xb = px[b] - 0.5, yb = py[b] - 0.5, xc = px[c] - 0.5, yc = py[c] - 0.5;
    const ix0 = Math.max(0, Math.floor(Math.min(xa, xb, xc))), ix1 = Math.min(W - 1, Math.ceil(Math.max(xa, xb, xc)));
    const iy0 = Math.max(0, Math.floor(Math.min(ya, yb, yc))), iy1 = Math.min(H - 1, Math.ceil(Math.max(ya, yb, yc)));
    if (ix1 < ix0 || iy1 < iy0) continue;
    const area = (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya);
    for (let iy = iy0; iy <= iy1; ++iy) for (let ix = ix0; ix <= ix1; ++ix) {
      let z;
      if (Math.abs(area) < 1e-9) z = Math.min(pz[a], pz[b], pz[c]);
      else {
        const w0 = ((xb - ix) * (yc - iy) - (xc - ix) * (yb - iy)) / area, w1 = ((xc - ix) * (ya - iy) - (xa - ix) * (yc - iy)) / area, w2 = 1 - w0 - w1;
        if (w0 < -0.02 || w1 < -0.02 || w2 < -0.02) continue;
        z = w0 * pz[a] + w1 * pz[b] + w2 * pz[c];
      }
      const o = iy * W + ix;
      if (z < zb[o]) zb[o] = z;
    }
  }
  const ramp = (x, a, b) => Math.min(1, Math.max(0, (x - a) / (b - a)));
  let seen = 0;
  for (let v = 0; v < V; ++v) {
    const o = v * 4;
    out[o] = out[o + 1] = out[o + 2] = out[o + 3] = 0;
    const eye = comp[v] === 1 || comp[v] === 2;                           // the eyeballs are mapped too: each frame shows the part its lids leave open
    // The mouth (lips, their lining, teeth, gums, tongue) takes whatever the frame shows where it lies, outline or
    // not. The fit of the lips is never exact to the pixel; painted this way, a lip that stands a little over the
    // teeth carries the teeth the frame shows there, and the mouth opens as far as it does in the clip.
    const inMouth = comp[v] >= 3 || (mouth !== null && mouth[v] === 1);
    if (comp[v] !== 0 && !eye && !inMouth) continue;
    if (!inMouth && !eye && region && (region[v] === 17 || region[v] === 18)) continue;
    const x = px[v] - 0.5, y = py[v] - 0.5, Z = pz[v];
    if (!(x >= 1 && y >= 1 && x < W - 2 && y < H - 2)) continue;
    let t = inMouth ? 1 : ramp(face[v], eye ? 0.08 : 0.15, eye ? 0.22 : 0.35);   // turned from the camera, or too far toward edge on: other frames see it better
    if (t <= 0) continue;
    const fx = Math.floor(x), fy = Math.floor(y);
    let hidden = Infinity;                                               // something in front of this very point
    for (let iy = fy; iy <= fy + 1; ++iy) for (let ix = fx; ix <= fx + 1; ++ix) hidden = Math.min(hidden, Z - zb[iy * W + ix]);
    t *= 1 - ramp(hidden, 0.0008, 0.0016);
    if (t <= 0) continue;
    const cx = Math.round(x), cy = Math.round(y);
    if (inMouth) {
      // nothing more to test
    } else if (eye) {
      // the edge of a lid and its lashes stand less than a millimetre in front of the eyeball: nothing within
      // 1.2 mm of them in the picture is taken for eye
      const R = Math.min(8, Math.max(2, Math.round(0.0012 * cam[25] * sx / Z)));
      let over = 0;
      for (let iy = cy - R; iy <= cy + R; ++iy) for (let ix = cx - R; ix <= cx + R; ++ix) if (ix >= 0 && iy >= 0 && ix < W && iy < H) over = Math.max(over, Z - zb[iy * W + ix]);
      t *= 1 - ramp(over, 0.0006, 0.0014);
      // and nothing within 3 mm of an outline that stands well in front of the eye, which is the bridge of the nose
      // over the far eye when the head is turned: the mesh is a pixel or two off there, and the eye took its skin
      const R2 = Math.min(14, Math.max(2, Math.round(0.003 * cam[25] * sx / Z)));
      let far = 0;
      for (let iy = cy - R2; iy <= cy + R2; ++iy) for (let ix = cx - R2; ix <= cx + R2; ++ix) if (ix >= 0 && iy >= 0 && ix < W && iy < H) far = Math.max(far, Z - zb[iy * W + ix]);
      t *= 1 - ramp(far, 0.004, 0.008);
    } else {
      // within 3 mm in the picture: an outline in front of the point, or the point on an outline itself. The mesh is
      // off by a pixel or two there, and what lands on the skin is the backdrop or the other side of the nose.
      const R = Math.min(14, Math.max(2, Math.round(0.003 * cam[25] * sx / Z)));
      let over = 0, drop = 0;
      for (let iy = cy - R; iy <= cy + R; ++iy) for (let ix = cx - R; ix <= cx + R; ++ix) {
        const z = ix < 0 || iy < 0 || ix >= W || iy >= H ? Infinity : zb[iy * W + ix];
        over = Math.max(over, Z - z); drop = Math.max(drop, z - Z);
      }
      t *= (1 - ramp(over, 0.004, 0.008)) * (1 - ramp(drop, 0.010, 0.016));
    }
    if (t <= 0) continue;
    const ax = x - fx, ay = y - fy, p = (fy * W + fx) * 4, q = p + W * 4;
    for (let c = 0; c < 3; ++c) {
      out[o + c] = Math.round((image[p + c] * (1 - ax) + image[p + 4 + c] * ax) * (1 - ay) + (image[q + c] * (1 - ax) + image[q + 4 + c] * ax) * ay);
    }
    out[o + 3] = Math.round(255 * t * t * (3 - 2 * t));
    if (!eye && !inMouth && out[o + 3] > 127) seen++;
  }
  return seen;
}

/**
 * Brings the colours of the mapped frames to those of the Gaussians. Both come from the same clip, but through two
 * decoders (the browser's here, the server's for the photo), which need not agree on range and matrix. Fitted per
 * channel, gain and offset, on the vertices both saw well on the base frame.
 */
export function matchColours(bank, K, V, baseKey, reference, trusted) {
  const fit = [];
  for (let c = 0; c < 3; ++c) {
    let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (let v = 0; v < V; ++v) {
      const o = (baseKey * V + v) * 4;
      if (!trusted[v] || bank[o + 3] < 250) continue;
      const x = bank[o + c], y = reference[v * 3 + c] * 255;
      n++; sx += x; sy += y; sxx += x * x; sxy += x * y;
    }
    const den = n * sxx - sx * sx;
    let gain = 1, offset = 0;
    if (n > 200 && den > 1e-6) { gain = (n * sxy - sx * sy) / den; offset = (sy - gain * sx) / n; }
    if (!(gain > 0.6 && gain < 1.6 && Math.abs(offset) < 40)) { gain = 1; offset = 0; }     // not a decoder difference: leave it
    fit.push([gain, offset]);
  }
  for (let i = 0, n = K * V; i < n; ++i) {
    if (!bank[i * 4 + 3]) continue;
    for (let c = 0; c < 3; ++c) bank[i * 4 + c] = Math.min(255, Math.max(0, Math.round(bank[i * 4 + c] * fit[c][0] + fit[c][1])));
  }
  return fit;
}

/**
 * Every unknown vertex takes its colour from the known ones around it, ring by ring, then evened out.
 * parts: the components of the mesh this runs over (0 skin, 1 and 2 the eyeballs).
 */
export function fillSkin(model, out, fixed, parts = [0]) {
  const V = model.numVertices, tri = model.triangles, comp = model.componentId, known = Uint8Array.from(fixed);
  const on = new Uint8Array(8); for (const c of parts) on[c] = 1;
  const spread = (ring) => {
    const add = new Float32Array(V * 4);
    for (let t = 0; t < tri.length; t += 3) {
      for (let e = 0; e < 3; ++e) {
        const a = tri[t + e], b = tri[t + (e + 1) % 3];
        if (!on[comp[a]] || comp[a] !== comp[b]) continue;
        if (known[a] && (ring ? !known[b] : !fixed[b])) { add[b * 4] += out[a * 3]; add[b * 4 + 1] += out[a * 3 + 1]; add[b * 4 + 2] += out[a * 3 + 2]; add[b * 4 + 3]++; }
        if (known[b] && (ring ? !known[a] : !fixed[a])) { add[a * 4] += out[b * 3]; add[a * 4 + 1] += out[b * 3 + 1]; add[a * 4 + 2] += out[b * 3 + 2]; add[a * 4 + 3]++; }
      }
    }
    let grew = 0;
    for (let v = 0; v < V; ++v) if (add[v * 4 + 3] > 0) { for (let k = 0; k < 3; ++k) out[v * 3 + k] = add[v * 4 + k] / add[v * 4 + 3]; known[v] = 1; grew++; }
    return grew;
  };
  for (let pass = 0; pass < 400 && spread(true); ++pass);
  for (let pass = 0; pass < 40; ++pass) spread(false);
  return out;
}

/**
 * The colour of the skin for the pose on stage: each vertex mixes the key frames picked for its region of the face
 * (sel, weight: three key frames and their weights per region, the same that colour the Gaussians), as far as
 * those frames saw it; the rest is its colour at rest.
 */
export function blendSkin(skin, sel, weight, out) {
  const {V, bank, mem, rest} = skin, R = mem.length / V;
  for (let v = 0; v < V; ++v) {
    let r0 = rest[v * 3], g0 = rest[v * 3 + 1], b0 = rest[v * 3 + 2], r = 0, g = 0, b = 0, left = 1;
    for (let q = 0; q < R; ++q) {
      const m = mem[v * R + q];
      if (m <= 0.004) continue;
      let ar = 0, ag = 0, ab = 0, den = 0, share = 0;
      for (let j = 0; j < 3; ++j) {
        const w = weight[q * 3 + j];
        if (w <= 0) continue;
        const o = (sel[q * 3 + j] * V + v) * 4, t = bank[o + 3] / 255;
        ar += w * t * bank[o]; ag += w * t * bank[o + 1]; ab += w * t * bank[o + 2]; den += w * t; share += w;
      }
      if (den < 0.02) continue;
      const k = m * Math.min(1, den / Math.max(share, 1e-6) * 1.5);       // a frame that half saw it gives three quarters of its say
      r += k * ar / den / 255; g += k * ag / den / 255; b += k * ab / den / 255; left -= k;
    }
    left = Math.max(0, left);
    if (r0 < 0) {                                                        // a part of the mouth no frame showed at rest: only what this pose's frames give
      if (left > 0.5) { out[v * 3] = -1; out[v * 3 + 1] = out[v * 3 + 2] = 0; continue; }
      const s = 1 / (1 - left); out[v * 3] = r * s; out[v * 3 + 1] = g * s; out[v * 3 + 2] = b * s; continue;
    }
    out[v * 3] = r + left * r0; out[v * 3 + 1] = g + left * g0; out[v * 3 + 2] = b + left * b0;
  }
  return out;
}
