import {lookAt, perspective, multiply} from './math.js';

/** Orbit camera around a target. Angles in radians; yaw 0 looks along -z at the +z-facing head. */
export class OrbitCamera {
  constructor() {
    this.target = [0, 0.27, 0.04];
    this.distance = 0.9;
    this.yaw = 0;
    this.pitch = 0;
    this.upSign = 1;
    this.fovY = (20 * Math.PI) / 180;
    this.home = null;
    this.version = 0;
  }

  frame(target, distance, upSign = 1) {
    this.target = target.slice(); this.distance = distance; this.yaw = 0; this.pitch = 0; this.upSign = upSign;
    this.home = {target: target.slice(), distance, upSign};
    this.version++;
  }

  reset() { if (this.home) this.frame(this.home.target, this.home.distance, this.upSign); }

  eye() {
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const sy = Math.sin(this.yaw), cy = Math.cos(this.yaw);
    const u = this.upSign;
    return [this.target[0] + this.distance * cp * sy * u, this.target[1] + this.distance * sp * u,
      this.target[2] + this.distance * cp * cy * u];
  }

  matrices(aspect) {
    const view = lookAt(this.eye(), this.target, [0, this.upSign, 0]);
    const near = Math.max(this.distance * 0.02, 1e-3), far = this.distance * 20;
    const proj = perspective(this.fovY, aspect, near, far);
    return {view, proj, viewProj: multiply(proj, view)};
  }

  orbit(dx, dy) {
    this.yaw -= dx; this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch + dy)); this.version++;
  }

  zoom(factor) { this.distance = Math.max(0.05, this.distance * factor); this.version++; }

  pan(dx, dy, view) {
    // Screen-space pan along the camera's right and up axes.
    const s = this.distance * Math.tan(this.fovY / 2) * 2;
    for (let i = 0; i < 3; ++i) this.target[i] += (-dx * view[i * 4] + dy * view[i * 4 + 1]) * s;
    this.version++;
  }
}
