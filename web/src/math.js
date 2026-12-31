// Minimal column-major 4x4 helpers (WebGL convention).

export function perspective(fovY, aspect, near, far) {
  const f = 1 / Math.tan(fovY / 2);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = (far + near) / (near - far);
  m[11] = -1;
  m[14] = (2 * far * near) / (near - far);
  return m;
}

export function lookAt(eye, target, up) {
  let fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
  let l = Math.hypot(fx, fy, fz) || 1;
  fx /= l; fy /= l; fz /= l;
  let rx = fy * up[2] - fz * up[1], ry = fz * up[0] - fx * up[2], rz = fx * up[1] - fy * up[0];
  l = Math.hypot(rx, ry, rz) || 1;
  rx /= l; ry /= l; rz /= l;
  const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
  const m = new Float32Array(16);
  m[0] = rx; m[4] = ry; m[8] = rz; m[12] = -(rx * eye[0] + ry * eye[1] + rz * eye[2]);
  m[1] = ux; m[5] = uy; m[9] = uz; m[13] = -(ux * eye[0] + uy * eye[1] + uz * eye[2]);
  m[2] = -fx; m[6] = -fy; m[10] = -fz; m[14] = fx * eye[0] + fy * eye[1] + fz * eye[2];
  m[15] = 1;
  return m;
}

export function multiply(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; ++c) {
    for (let r = 0; r < 4; ++r) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return o;
}

/** Projects a world point to CSS pixels; returns null behind the camera. */
export function project(viewProj, x, y, z, width, height) {
  const w = viewProj[3] * x + viewProj[7] * y + viewProj[11] * z + viewProj[15];
  if (w <= 1e-6) return null;
  const cx = (viewProj[0] * x + viewProj[4] * y + viewProj[8] * z + viewProj[12]) / w;
  const cy = (viewProj[1] * x + viewProj[5] * y + viewProj[9] * z + viewProj[13]) / w;
  return [(cx * 0.5 + 0.5) * width, (0.5 - cy * 0.5) * height, w];
}

/** Yaw/pitch/roll in radians (Y, then X, then Z) to an axis-angle vector. */
export function eulerToAxisAngle(yaw, pitch, roll, out) {
  const cy = Math.cos(yaw / 2), sy = Math.sin(yaw / 2);
  const cp = Math.cos(pitch / 2), sp = Math.sin(pitch / 2);
  const cr = Math.cos(roll / 2), sr = Math.sin(roll / 2);
  // q = qy * qx * qz
  const w = cy * cp * cr + sy * sp * sr;
  const x = cy * sp * cr + sy * cp * sr;
  const y = sy * cp * cr - cy * sp * sr;
  const z = cy * cp * sr - sy * sp * cr;
  const s = Math.hypot(x, y, z);
  if (s < 1e-9) { out[0] = out[1] = out[2] = 0; return out; }
  const angle = 2 * Math.atan2(s, w);
  out[0] = (x / s) * angle; out[1] = (y / s) * angle; out[2] = (z / s) * angle;
  return out;
}

export const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
export const smoothstep = (t) => t * t * (3 - 2 * t);
