// WebGL2 renderer: mesh-skinned Gaussian splats, plus the GNM mesh itself
// (shaded or as a wire overlay).
//
// Per Gaussian the vertex shader blends up to four palette affines, moves the
// centre, and pushes the 3D covariance through the same linear map
// (cov' = F cov F^T), so splats stretch with the skin instead of leaving gaps.

import {PALETTE_COLS} from './deform.js';

const DATA_W = 2048;

const SPLAT_VS = `#version 300 es
precision highp float; precision highp int;
precision highp sampler2D; precision highp usampler2D;
uniform sampler2D uT0, uT1, uT2, uColor, uBindW, uPalette;
// Appearance bank: the colour each Gaussian has in a few key frames of the avatar's own clip (layers),
// and how much it belongs to each region of the face. Per region, three key frames and their weights.
uniform highp sampler2DArray uBank;
uniform sampler2D uBankMem;
uniform float uBankOn;
uniform ivec3 uBankSel[3];
uniform vec3 uBankW[3];
uniform usampler2D uBindIdx;
uniform mat4 uView, uProj;
uniform vec2 uViewport;
uniform float uHideFlags;
uniform vec2 uInterior;     // x: mouth and eyes are drawn as mesh; y: also hide the photo's own eyeball splats
uniform vec2 uEyeFade;      // x: left eye (+x), y: right eye; 1 hides the eyeball splats
uniform float uSplatSel;    // 0 all, 1 only the eyeballs' splats, 2 all but those
uniform float uEyeBack;     // metres: the eyeballs' splats take the depth test this far behind where they are
uniform float uYield;       // how far the splats photographed on textured skin give way to that texture
uniform sampler2D uYieldTex; // per splat: how much of the skin under it the texture covers
uniform float uCullBack;    // 1: splats on the side of the surface that faces away from the camera are not drawn
uniform float uStretchFade;  // 1: skin splats pulled far out of shape give way to the skin under them
uniform vec4 uStretchWin;    // stretch at which such a splat starts to go and is gone: skin, then around the eyes
uniform vec2 uCullWin;      // cosine to the camera at which such a splat is gone, and at which it is whole
in vec2 aCorner;
in uint aIndex;
out vec4 vColor;
out vec2 vPos;
void main() {
  ivec2 tc = ivec2(int(aIndex % ${DATA_W}u), int(aIndex / ${DATA_W}u));
  vec4 t0 = texelFetch(uT0, tc, 0);
  vec4 t1 = texelFetch(uT1, tc, 0);
  vec4 t2 = texelFetch(uT2, tc, 0);
  uvec4 bi = texelFetch(uBindIdx, tc, 0);
  vec4 bw = texelFetch(uBindW, tc, 0);
  vec4 r0 = vec4(0.0), r1 = vec4(0.0), r2 = vec4(0.0);
  for (int k = 0; k < 4; ++k) {
    float w = bw[k];
    if (w <= 0.0) continue;
    ivec2 pc = ivec2(int(bi[k] % ${PALETTE_COLS}u) * 3, int(bi[k] / ${PALETTE_COLS}u));
    r0 += w * texelFetch(uPalette, pc, 0);
    r1 += w * texelFetch(uPalette, pc + ivec2(1, 0), 0);
    r2 += w * texelFetch(uPalette, pc + ivec2(2, 0), 0);
  }
  vec4 p4 = vec4(t0.xyz, 1.0);
  vec3 p = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
  mat3 F = transpose(mat3(r0.xyz, r1.xyz, r2.xyz));
  mat3 S = mat3(t1.x, t1.y, t1.z, t1.y, t1.w, t2.x, t1.z, t2.x, t2.y);
  mat3 W = mat3(uView) * F;
  mat3 Vc = W * S * transpose(W);

  vec4 cam = uView * vec4(p, 1.0);
  vec4 clip = uProj * cam;
  float flag = t0.w;
  bool synthetic = mod(flag, 2.0) >= 1.0;
  bool isEye = mod(floor(flag / 4.0), 2.0) >= 1.0;
  bool hidden = (uHideFlags > 0.5 && synthetic)
    || (uInterior.x > 0.5 && (synthetic || mod(floor(flag / 8.0), 2.0) >= 1.0 || (uInterior.y > 0.5 && isEye)));
  if (uSplatSel > 0.5 && (uSplatSel < 1.5) != isEye) hidden = true;
  if (clip.w <= 0.02 || hidden) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  vec3 ndc = clip.xyz / clip.w;
  if (isEye && uEyeBack > 0.0) {                    // a lid or the bridge of the nose in front of an eyeball hides its splats
    vec4 back = uProj * vec4(cam.xyz + normalize(cam.xyz) * uEyeBack, 1.0);
    ndc.z = back.z / back.w;
  }
  if (abs(ndc.x) > 1.4 || abs(ndc.y) > 1.4) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }

  float fx = uProj[0][0] * uViewport.x * 0.5;
  float fy = uProj[1][1] * uViewport.y * 0.5;
  float z = cam.z;                                 // negative in front of the camera
  vec3 J0 = vec3(-fx / z, 0.0, fx * cam.x / (z * z));
  vec3 J1 = vec3(0.0, -fy / z, fy * cam.y / (z * z));
  vec3 VJ0 = Vc * J0, VJ1 = Vc * J1;
  float a = dot(J0, VJ0) + 0.3, b = dot(J0, VJ1), d = dot(J1, VJ1) + 0.3;
  float mid = 0.5 * (a + d);
  float rad = length(vec2(0.5 * (a - d), b));
  float l1 = mid + rad, l2 = max(mid - rad, 0.05);
  vec2 v1 = abs(b) > 1e-6 ? normalize(vec2(b, l1 - a)) : (a >= d ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  vec2 major = min(sqrt(2.0 * l1), 1024.0) * v1;
  vec2 minor = min(sqrt(2.0 * l2), 1024.0) * vec2(v1.y, -v1.x);

  vec4 col = texelFetch(uColor, tc, 0);
  float aroundEye = 0.0;
  if (uBankOn > 0.5) {
    vec3 mem = texelFetch(uBankMem, tc, 0).rgb;
    aroundEye = min(mem.r + mem.g, 1.0);
    float total = mem.r + mem.g + mem.b;
    if (total > 0.004) {
      vec3 outc = col.rgb * (1.0 - min(total, 1.0));
      for (int r = 0; r < 3; ++r) {
        vec3 acc = vec3(0.0); float den = 0.0;
        for (int j = 0; j < 3; ++j) {
          vec4 b = texelFetch(uBank, ivec3(tc, uBankSel[r][j]), 0);
          float w = uBankW[r][j] * b.a;
          acc += w * b.rgb; den += w;
        }
        outc += mem[r] * (den > 1e-4 ? acc / den : col.rgb);
      }
      col.rgb = outc;
    }
  }
  if (mod(floor(flag / 4.0), 2.0) >= 1.0) col.a *= 1.0 - (t0.x > 0.0 ? uEyeFade.x : uEyeFade.y);
  if (uYield > 0.0) col.a *= 1.0 - uYield * texelFetch(uYieldTex, tc, 0).r;
  if (uCullBack > 0.5 && t2.z < 5.0) {              // t2.zw: the surface normal this splat lies on, octahedral
    vec3 n = vec3(t2.z, t2.w, 1.0 - abs(t2.z) - abs(t2.w));
    float fold = max(-n.z, 0.0);
    n.x += n.x >= 0.0 ? -fold : fold; n.y += n.y >= 0.0 ? -fold : fold;
    float facing = dot(normalize(W * n), normalize(-cam.xyz));
    col.a *= smoothstep(uCullWin.x, uCullWin.y, facing);      // gone once the surface has clearly turned away; the skin under it shows
    if (uStretchFade > 0.5 && !isEye) {
      // A lid that closes pulls the splats of its fold out to three times their length: stripes, in the colours
      // the fold had with the eye open. The skin under them carries the lid as the video shows it closed.
      float stretch = max(length(F[0]), max(length(F[1]), length(F[2])));
      col.a *= 1.0 - smoothstep(mix(uStretchWin.x, uStretchWin.z, aroundEye), mix(uStretchWin.y, uStretchWin.w, aroundEye), stretch);
    }
    if (col.a < 0.004) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  }
  vColor = col;
  vPos = aCorner;
  vec2 offset = (aCorner.x * major + aCorner.y * minor) * 2.0 / uViewport;
  gl_Position = vec4(ndc.xy + offset, ndc.z, 1.0);
}`;

const SPLAT_FS = `#version 300 es
precision highp float;
in vec4 vColor;
in vec2 vPos;
out vec4 frag;
void main() {
  float A = -dot(vPos, vPos);
  if (A < -4.0) discard;
  float alpha = exp(A) * vColor.a;
  frag = vec4(vColor.rgb * alpha, alpha);
}`;

const MESH_VS = `#version 300 es
precision highp float;
uniform mat4 uView, uProj;
uniform float uPush;      // metres: moves the surface away from the camera, so splats lying on it win the depth test
in vec3 aPos; in vec3 aNormal; in vec3 aColor; in float aKind; in vec3 aLip; in vec3 aSkin;
out vec3 vN; out vec3 vC; out vec3 vW; out float vKind; out vec3 vLip; out vec3 vSkin;
void main() {
  vSkin = aSkin;
  vN = mat3(uView) * aNormal;
  vC = aColor;
  vLip = aLip;
  vW = aPos;
  vKind = aKind;
  vec4 pv = uView * vec4(aPos, 1.0);
  pv.xyz += normalize(pv.xyz) * uPush;
  gl_Position = uProj * pv;
}`;

// uProxy > 0 draws the control render a video model is conditioned on, in the recipe of
// "Video Diffusion Avatars" (Giebenhain et al.): half Lambert grey lit from 25 degrees above the
// camera, half the viewing ray expressed in the head's own frame. The grey carries the surface,
// the ray colour tells the model where the camera is relative to the head.
const MESH_FS = `#version 300 es
precision highp float;
uniform vec4 uFlat;       // a > 0: draw this colour unshaded (wire)
uniform float uProxy;
uniform float uGloss;      // soft highlight of the blue mannequin look
uniform vec3 uCamPos;
uniform mat3 uHeadRot;    // world from head
uniform float uInteriorPass;   // 1: teeth, gums, tongue, mouth cavity and eyeballs under the splats; 2: the skin under them
uniform vec3 uMouthFront;      // a point just in front of the lips
uniform float uMouthLight;     // 0.55 lips nearly shut .. 1 wide open
uniform vec3 uSceneLight;      // colour of the light on this face, from the photo's own skin
uniform vec3 uLipColor;
uniform float uLipLocal;       // > 0: each vertex of the lips carries the colour of the skin next to it (vLip)
uniform float uEyeMapped;      // > 0: the eyeballs carry the colours the clip showed on them (vSkin)
in vec3 vN; in vec3 vC; in vec3 vW; in float vKind; in vec3 vLip; in vec3 vSkin;
out vec4 frag;
void main() {
  if (uFlat.a > 0.0) { frag = vec4(uFlat.rgb * uFlat.a, uFlat.a); return; }
  vec3 n = normalize(vN);
  if (uInteriorPass > 1.5) { frag = vec4(vSkin, 1.0); return; }   // the skin under the splats: the photo's own colours, already lit
  if (uInteriorPass > 0.5) {
    if (n.z < 0.0) n = -n;
    float lam = max(dot(n, normalize(vec3(0.0, 0.35, 0.94))), 0.0);
    vec3 c;
    if (vKind > 2.5) {                       // lips: the avatar's own lip colour, darker as they turn inward
      float depth = clamp(dot(uMouthFront - vW, uHeadRot[2]) / 0.05, 0.0, 1.0);
      // One lip colour for the whole mouth is wrong under a light from the side: on the dark side it shows through
      // the splats as a pale stain. With local colours the lip under the splats is lit like the skin beside it.
      if (uLipLocal > 0.5) c = vLip * 0.92 * (1.0 - 0.4 * pow(depth, 0.8));
      else c = uLipColor * (0.7 + 0.3 * lam) * (1.0 - 0.4 * pow(depth, 0.8));
      c = mix(c, vec3(0.30, 0.10, 0.10) * uSceneLight * 0.45, smoothstep(0.32, 0.6, depth));   // the lining goes dark behind the teeth
    } else if (vKind > 1.5) {                // eyeball: darker under the lids, one small highlight
      // the colours are the photo's own, already lit: only a light shade toward the rim, so that the part
      // of the white a lid uncovers does not stand out from the part the photo painted
      if (uEyeMapped > 0.5) c = vSkin;        // as the clip showed it, light and all
      else {
        c = vC * (0.8 + 0.2 * lam) * mix(0.82, 1.0, pow(max(n.z, 0.0), 0.6));
        c += vec3(0.5) * pow(max(dot(n, normalize(vec3(-0.22, 0.42, 1.0))), 0.0), 120.0);
      }
    } else if (uEyeMapped > 0.5 && vSkin.r >= 0.0) {
      c = vSkin;                             // teeth, gums and tongue as the clip showed them for this pose
    } else {                                 // mouth: light falls off quickly behind the lips
      // the front teeth and gums stand right behind the lips and are lit like them; it gets dark behind those
      float depth = clamp((dot(uMouthFront - vW, uHeadRot[2]) - 0.016) / 0.034, 0.0, 1.0);
      c = vC * uSceneLight * (0.55 + 0.45 * lam) * (1.0 - 0.8 * pow(depth, 0.7)) * uMouthLight;
    }
    frag = vec4(c, 1.0);
    return;
  }
  if (uProxy > 0.5) {
    if (n.z < 0.0) n = -n;
    float shade = clamp(0.32 + 0.72 * max(dot(n, vec3(0.0, 0.42261826, 0.90630779)), 0.0), 0.0, 1.0);
    vec3 ray = normalize(vW - uCamPos) * uHeadRot;       // v * M = transpose(M) * v: into the head frame
    frag = vec4(0.5 * vec3(shade) + 0.5 * (ray * 0.5 + 0.5), 1.0);
    return;
  }
  float key = max(dot(n, normalize(vec3(0.35, 0.5, 0.8))), 0.0);
  float fill = max(dot(n, normalize(vec3(-0.6, 0.1, 0.5))), 0.0);
  vec3 c = vC * (0.22 + 0.7 * key + 0.18 * fill);
  if (uGloss > 0.0) c += vec3(uGloss) * pow(max(dot(n, normalize(vec3(0.25, 0.45, 1.0))), 0.0), 36.0);
  frag = vec4(c, 1.0);
}`;

// Google's own look for the GNM head (gnm/shape/visualization): the blue vertex colours, the edge-flow
// texture in UV space, and the half-Lambert shading of its Mitsuba integrator, light up and to the right
// of the camera.
const MQ_VS = `#version 300 es
precision highp float;
uniform mat4 uView, uProj;
in vec3 aPos; in vec3 aNormal; in vec3 aColor; in vec2 aUv; in float aSkin;
out vec3 vN; out vec3 vC; out vec3 vV; out vec2 vUv; out float vSkin;
void main() {
  vec4 pv = uView * vec4(aPos, 1.0);
  vN = mat3(uView) * aNormal;
  vV = -pv.xyz;
  vC = aColor; vUv = aUv; vSkin = aSkin;
  gl_Position = uProj * pv;
}`;

const MQ_FS = `#version 300 es
precision highp float;
uniform sampler2D uTex;
uniform sampler2D uSkinMap;   // the avatar's own skin texture (the map of the face)
uniform float uTextured;      // 1: show that map on the skin, as it is, with no light of its own
in vec3 vN; in vec3 vC; in vec3 vV; in vec2 vUv; in float vSkin;
out vec4 frag;
void main() {
  if (uTextured > 0.5 && vSkin > 0.5) {
    frag = vec4(texture(uSkinMap, vec2(vUv.x, 1.0 - vUv.y)).rgb, 1.0);
    return;
  }
  vec3 n = normalize(vN), v = normalize(vV);
  if (dot(n, v) < 0.0) n = -n;
  vec3 l = normalize(vec3(1.0, 1.0, 1.0));
  vec3 h = normalize(l + v);
  float ndl = clamp((dot(n, l) + 0.8) / 1.8, 0.0, 1.0);
  float ndv = clamp(abs(dot(n, v)), 0.001, 1.0);
  float vdh = clamp(dot(v, h), 0.0, 1.0);
  float fresnel = 0.04 + 0.96 * pow(1.0 - vdh, 5.0);
  float geom = (ndv / (0.5 * ndv + 0.5)) * (ndl / (0.5 * ndl + 0.5));
  float lines = vSkin > 0.5 ? mix(1.0, texture(uTex, vec2(vUv.x, 1.0 - vUv.y)).r, 0.5) : 1.0;   // fine and faint, as in Google's renders
  vec3 albedo = vC * lines;
  if (uTextured > 0.5 && vC.b > vC.r + 0.15)                   // beside a textured skin, teeth and gums in their own colours, not the mannequin's blue
    albedo = vC.b > 0.9 ? vec3(0.86, 0.84, 0.78) : vec3(0.56, 0.27, 0.27);
  vec3 diffuse = (1.0 - fresnel) * albedo * 0.96 / 3.14159265;
  float spec = fresnel * geom * (1.0 / 3.14159265) / (4.0 * ndl * ndv + 0.001);
  vec3 radiance = ndl * 3.34 * (diffuse + vec3(spec));
  frag = vec4(clamp(radiance * 1.22, 0.0, 1.0), 1.0);
}`;

// The skin under the splats with the clip itself as its texture (see skinmap.js): one layer of uTex per key frame,
// in GNM's UV layout, colour times trust in rgb and trust in alpha, so that filtering never drags in empty texels.
// The key frames picked for each region of the face are mixed exactly as for the splats; where no frame saw the
// skin, the colour of its vertex (vCol) stands in.
const UNDER_VS = `#version 300 es
precision highp float;
uniform mat4 uView, uProj;
uniform float uPush;
uniform float uFlatUV;         // 1: laid out flat in UV, to write the texture itself (the animated texture export)
uniform vec2 uFlatShift;       // flat: moved by this much of the picture, to pad the borders of the UV islands
uniform float uFlatFront;      // flat, 1: what is further forward on the head (+z) is nearer, for a depth test between stacked charts
in vec3 aPos; in vec2 aUv; in vec3 aCol; in vec3 aMem;
out vec2 vUv; out vec3 vCol; out vec3 vMem;
void main() {
  vUv = aUv; vCol = aCol; vMem = aMem;
  if (uFlatUV > 0.5) { gl_Position = vec4(aUv * 2.0 - 1.0 + uFlatShift * 2.0, uFlatFront > 0.5 ? clamp(-aPos.z * 6.0, -0.99, 0.99) : 0.0, 1.0); return; }
  vec4 pv = uView * vec4(aPos, 1.0);
  pv.xyz += normalize(pv.xyz) * uPush;
  gl_Position = uProj * pv;
}`;

const UNDER_FS = `#version 300 es
precision highp float;
precision highp sampler2DArray;
uniform sampler2DArray uTex;
uniform ivec3 uSel[3];
uniform vec3 uW[3];
uniform vec3 uGain, uOffset;   // brings the browser's decoding of the clip to the colours of the splats
uniform float uRest;           // the layer that holds the skin at rest
uniform float uBankOn;
uniform float uOverlay;        // 1: laid over the shaded mouth, only as far as the clip showed it
uniform float uPlain;          // 1: the vertex's own colour and nothing else (teeth and tongue in the exported texture)
uniform vec4 uUvXf;            // where in uTex this mesh's UVs lie: scale, then offset (the two eyeballs share one picture)
in vec2 vUv; in vec3 vCol; in vec3 vMem;
out vec4 frag;
void main() {
  if (uPlain > 0.5) { frag = vec4(vCol, 1.0); return; }
  vec2 tuv = vUv * uUvXf.xy + uUvXf.zw;
  vec4 r = texture(uTex, vec3(tuv, uRest));
  float cover = smoothstep(0.05, 0.6, r.a);
  vec3 base = mix(vCol, (r.rgb / max(r.a, 1e-4)) * uGain + uOffset, cover);
  vec3 col = base;
  if (uBankOn > 0.5) {
    float left = 1.0; vec3 acc = vec3(0.0);
    for (int q = 0; q < 3; ++q) {
      float m = vMem[q];
      if (m <= 0.004) continue;
      vec4 sum = vec4(0.0); float share = 0.0;
      for (int j = 0; j < 3; ++j) {
        float w = uW[q][j];
        if (w <= 0.0) continue;
        sum += w * texture(uTex, vec3(tuv, float(uSel[q][j]))); share += w;
      }
      if (sum.a < 0.02) continue;
      float k = m * min(1.0, sum.a / max(share, 1e-4) * 1.5);
      acc += k * ((sum.rgb / sum.a) * uGain + uOffset); left -= k;
    }
    col = acc + max(left, 0.0) * base;
    cover = max(cover, 1.0 - max(left, 0.0));
  }
  frag = vec4(col, uOverlay > 0.5 ? cover : 1.0);
}`;

// One key frame into its layer: the mesh laid out flat in UV, each vertex carrying where it is in the frame.
const BAKE_VS = `#version 300 es
precision highp float;
uniform float uFront;           // 1: stacked charts (an eyeball): what is further forward on the head is nearer
in vec2 aUv; in vec2 aImg; in float aTrust; in float aFront;
out vec2 vImg; out float vT;
void main() { vImg = aImg; vT = aTrust; gl_Position = vec4(aUv * 2.0 - 1.0, uFront > 0.5 ? clamp(-aFront * 6.0, -0.99, 0.99) : 0.0, 1.0); }`;

const BAKE_FS = `#version 300 es
precision highp float;
uniform sampler2D uFrame;
in vec2 vImg; in float vT;
out vec4 frag;
void main() { float t = vT * vT; frag = vec4(texture(uFrame, vImg).rgb * t, t); }`;

// The skin at rest: the base frame where it saw the skin, elsewhere what the other key frames agree on.
const REST_VS = `#version 300 es
in vec2 aCorner;
void main() { gl_Position = vec4(aCorner * 2.0 - 1.0, 0.0, 1.0); }`;

const REST_FS = `#version 300 es
precision highp float;
precision highp sampler2DArray;
uniform sampler2DArray uTex;
uniform int uLayers, uBase;
out vec4 frag;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 sum = vec4(0.0);
  for (int k = 0; k < uLayers; ++k) sum += texelFetch(uTex, ivec3(p, k), 0);
  vec4 b = texelFetch(uTex, ivec3(p, uBase), 0);
  vec3 avg = sum.rgb / max(sum.a, 1e-4), own = b.rgb / max(b.a, 1e-4);
  float a = max(b.a, min(1.0, sum.a * 0.7));
  frag = vec4(mix(avg, own, b.a) * a, a);
}`;

// The exported texture's layout beside the skin: margins inside each part's cell, as fractions of the picture's
// width and height. The same numbers are in server/exporter.py (atlas_uv).
const ATLAS = {mu: 0.006, mv: 0.012};

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || 'shader compile failed');
  return s;
}

function program(gl, vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'program link failed');
  return p;
}

function padded(Ctor, src, channels, rows, srcChannels = channels) {
  const out = new Ctor(DATA_W * rows * channels);
  const n = src.length / srcChannels;
  if (srcChannels === channels) out.set(src);
  else for (let i = 0; i < n; ++i) for (let c = 0; c < srcChannels; ++c) out[i * channels + c] = src[i * srcChannels + c];
  return out;
}

const MATERIAL_COLORS = [
  [0.80, 0.63, 0.55], [0.93, 0.91, 0.85], [0.75, 0.40, 0.42], [0.80, 0.44, 0.47],
  [0.92, 0.92, 0.92], [0.36, 0.44, 0.52], [0.05, 0.05, 0.05],
];

// The plain blue GNM head of Google's own renders: skin, teeth, gums, tongue, sclera, iris, pupil.
const MANNEQUIN_COLORS = [
  [0.16, 0.56, 0.90], [0.95, 0.95, 0.93], [0.10, 0.36, 0.62], [0.12, 0.42, 0.70],
  [0.96, 0.96, 0.96], [0.16, 0.22, 0.30], [0.02, 0.02, 0.02],
];
const MANNEQUIN_CAVITY = [0.03, 0.10, 0.18];
const MANNEQUIN_WIRE = [0.74, 0.90, 1.0];
const LIP_ALLOWANCE = 0.001;          // metres of lower tooth the painted lip hides above the mesh's lip ridge
const LIP_REGIONS = [17, 18];           // upper_lip, lower_lip
const CAVITY_COLOR = [0.30, 0.10, 0.10];
const BROW_REGIONS = [1, 3];            // left_brow, right_brow in GNM's region table
const BROW_COLOR = [0.34, 0.25, 0.21];

export class SplatRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {antialias: false, alpha: true, premultipliedAlpha: true, depth: true, preserveDrawingBuffer: true});
    if (!gl) throw new Error('WebGL2 is not available in this browser.');
    this.gl = gl;
    this.splatProg = program(gl, SPLAT_VS, SPLAT_FS);
    this.meshProg = program(gl, MESH_VS, MESH_FS);
    this.mqProg = program(gl, MQ_VS, MQ_FS);
    this.underProg = program(gl, UNDER_VS, UNDER_FS);
    this.bakeProg = program(gl, BAKE_VS, BAKE_FS);
    this.restProg = program(gl, REST_VS, REST_FS);
    this.skinTex = null;           // the clip as the skin's texture, one layer per key frame
    this.skinYield = 1;            // 0..1: how far the splats photographed on the skin give way to that texture
    this.mq = null;
    this.count = 0;
    this.textures = {};
    this.sortBusy = false;
    this.sortWanted = false;
    this.sortId = 0;
    this.hideSynthetic = false;
    this.eyeFade = [0, 0];
    this.cullWindow = [-0.35, -0.05];
    this.stretchWindow = [1.6, 2.4, 1.2, 1.6];      // around the eyes sooner: a closing lid shows at 1.2
    this.background = null;      // [r,g,b] to render on an opaque backdrop (export, registration)
    this._initSplatGeometry();
    this.mesh = null;
    this.headRot = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);   // world from head, column-major
    this.showWire = true;
    this.interior = true;          // mouth and eyeballs as shaded mesh under the splats
    this.hidePhotoEyes = false;
    this.sceneLight = [1, 1, 1];
    this.meshStyle = 'default';
    this.emptyArray = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.emptyArray);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA8, 1, 1, 1);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, p, gl.NEAREST);
    this.bank = null;              // {tex, mem, frames}
    this.bankOn = true;
    this.bankSel = new Int32Array(9);
    this.bankW = new Float32Array(9);
    this.eyeColors = null;
  }

  _initSplatGeometry() {
    const gl = this.gl;
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-2, -2, 2, -2, -2, 2, 2, 2]), gl.STATIC_DRAW);
    const aCorner = gl.getAttribLocation(this.splatProg, 'aCorner');
    gl.enableVertexAttribArray(aCorner);
    gl.vertexAttribPointer(aCorner, 2, gl.FLOAT, false, 0, 0);
    this.orderBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.orderBuffer);
    const aIndex = gl.getAttribLocation(this.splatProg, 'aIndex');
    gl.enableVertexAttribArray(aIndex);
    gl.vertexAttribIPointer(aIndex, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(aIndex, 1);
    gl.bindVertexArray(null);
  }

  _tex(name, internal, format, type, width, height, data) {
    const gl = this.gl;
    if (this.textures[name]) gl.deleteTexture(this.textures[name]);
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, height, 0, format, type, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.textures[name] = t;
    return t;
  }

  /** Uploads an avatar package's Gaussians. `deformer` supplies palette geometry. */
  setAvatar(sections, deformer, normals = null) {
    const gl = this.gl;
    const N = sections.pos.length / 3;
    this.count = N;
    this.deformer = deformer;
    const rows = Math.max(1, Math.ceil(N / DATA_W));
    const t0 = new Float32Array(DATA_W * rows * 4);
    const t1 = new Float32Array(DATA_W * rows * 4);
    const t2 = new Float32Array(DATA_W * rows * 4);
    const {pos, cov, flags} = sections;
    for (let i = 0; i < N; ++i) {
      t0[i * 4] = pos[i * 3]; t0[i * 4 + 1] = pos[i * 3 + 1]; t0[i * 4 + 2] = pos[i * 3 + 2]; t0[i * 4 + 3] = flags ? flags[i] : 0;
      t1[i * 4] = cov[i * 6]; t1[i * 4 + 1] = cov[i * 6 + 1]; t1[i * 4 + 2] = cov[i * 6 + 2]; t1[i * 4 + 3] = cov[i * 6 + 3];
      t2[i * 4] = cov[i * 6 + 4]; t2[i * 4 + 1] = cov[i * 6 + 5];
      t2[i * 4 + 2] = 9;                                   // no normal: never culled
      if (normals) {
        let x = normals[i * 3], y = normals[i * 3 + 1], z = normals[i * 3 + 2];
        const l1 = Math.abs(x) + Math.abs(y) + Math.abs(z);
        if (l1 > 1e-6) {
          x /= l1; y /= l1; z /= l1;
          if (z < 0) { const ox = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1), oy = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1); x = ox; y = oy; }
          t2[i * 4 + 2] = x; t2[i * 4 + 3] = y;
        }
      }
    }
    this._tex('t0', gl.RGBA32F, gl.RGBA, gl.FLOAT, DATA_W, rows, t0);
    this._tex('t1', gl.RGBA32F, gl.RGBA, gl.FLOAT, DATA_W, rows, t1);
    this._tex('t2', gl.RGBA32F, gl.RGBA, gl.FLOAT, DATA_W, rows, t2);
    this._tex('color', gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, DATA_W, rows, padded(Uint8Array, sections.rgba, 4, rows));
    this._tex('bindIdx', gl.RGBA16UI, gl.RGBA_INTEGER, gl.UNSIGNED_SHORT, DATA_W, rows, padded(Uint16Array, sections.bind_idx, 4, rows));
    this._tex('bindW', gl.RGBA32F, gl.RGBA, gl.FLOAT, DATA_W, rows, padded(Float32Array, sections.bind_w, 4, rows));
    this._tex('palette', gl.RGBA32F, gl.RGBA, gl.FLOAT, PALETTE_COLS * 3, deformer.rows, deformer.palette);

    const order = new Uint32Array(N);
    for (let i = 0; i < N; ++i) order[i] = i;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.orderBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, order, gl.DYNAMIC_DRAW);

    if (this.worker) this.worker.terminate();
    this.worker = new Worker(new URL('./sortWorker.js', import.meta.url));
    this.sortBusy = false;
    this.worker.onmessage = (e) => {
      if (e.data.type !== 'sorted') return;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.orderBuffer);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, e.data.order);
      this.sortBusy = false;
      this.sortedOnce = true;
      this.onSorted?.();
      if (this.sortWanted) this.requestSort(this._lastView);
    };
    // The worker gets its own copies; the package buffer stays intact on this side.
    this.worker.postMessage({type: 'init', pos: pos.slice(), bindIdx: sections.bind_idx.slice(), bindW: sections.bind_w.slice()});
    this.sortedOnce = false;
  }

  uploadPalette() {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.textures.palette);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, PALETTE_COLS * 3, this.deformer.rows, gl.RGBA, gl.FLOAT, this.deformer.palette);
  }

  /** Asks the worker for a fresh back-to-front order for this view. */
  requestSort(view) {
    this._lastView = view;
    if (!this.worker || !this.count) return;
    if (this.sortBusy) { this.sortWanted = true; return; }
    this.sortWanted = false;
    this.sortBusy = true;
    const palette = this.deformer.palette.slice(0, this.deformer.count * 12);
    const depthRow = new Float32Array([view[2], view[6], view[10], view[14]]);
    this.worker.postMessage({type: 'sort', palette, depthRow, id: ++this.sortId}, [palette.buffer]);
  }

  // ------------------------------------------------------------------ mesh --

  /** Static mesh topology: triangles, quads (for the wire), per-vertex material and component. */
  setMesh(model) {
    const gl = this.gl;
    const V = model.numVertices;
    const colors = new Float32Array(V * 3);
    for (let v = 0; v < V; ++v) colors.set(MATERIAL_COLORS[model.materialId[v]] || MATERIAL_COLORS[0], v * 3);
    // Eyebrows: the bare mesh has none, and without them a raised or knitted brow is hard to read.
    if (model.regionId) for (let v = 0; v < V; ++v) {
      if (model.componentId[v] === 0 && (model.regionId[v] === BROW_REGIONS[0] || model.regionId[v] === BROW_REGIONS[1])) colors.set(BROW_COLOR, v * 3);
    }
    // Wire: unique quad edges on the skin.
    const seen = new Set();
    const lines = [];
    const q = model.quads;
    for (let i = 0; i < q.length; i += 4) {
      if (model.componentId[q[i]] !== 0) continue;
      for (let k = 0; k < 4; ++k) {
        const a = q[i + k], b = q[i + ((k + 1) % 4)];
        const key = a < b ? a * 65536 + b : b * 65536 + a;
        if (seen.has(key)) continue;
        seen.add(key); lines.push(a, b);
      }
    }
    const m = this.mesh = {V, normals: new Float32Array(V * 3), triCount: model.triangles.length, lineCount: lines.length, triangles: model.triangles};
    m.vao = gl.createVertexArray();
    gl.bindVertexArray(m.vao);
    const attr = (name, data, usage) => {
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, usage);
      const loc = gl.getAttribLocation(this.meshProg, name);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
      return buf;
    };
    m.posBuf = attr('aPos', new Float32Array(V * 3), gl.DYNAMIC_DRAW);
    m.nrmBuf = attr('aNormal', m.normals, gl.DYNAMIC_DRAW);
    m.colors = colors;
    m.colBuf = attr('aColor', colors, gl.DYNAMIC_DRAW);
    m.lipBuf = attr('aLip', new Float32Array(V * 3), gl.DYNAMIC_DRAW);
    m.skinColBuf = attr('aSkin', new Float32Array(V * 3), gl.DYNAMIC_DRAW);
    m.skinIdxBuf = gl.createBuffer(); m.skinCount = 0;
    // 0 skin, 1 mouth interior, 2 eyeball, 3 lips and their lining (set when the mouth pass is built)
    const kind = new Float32Array(V);
    for (let v = 0; v < V; ++v) { const c = model.componentId[v]; kind[v] = c === 1 || c === 2 ? 2 : c >= 3 ? 1 : 0; }
    {
      const buf = gl.createBuffer();
      m.kindBuf = buf; m.kind = kind;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, kind, gl.DYNAMIC_DRAW);
      const loc = gl.getAttribLocation(this.meshProg, 'aKind');
      if (loc >= 0) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 1, gl.FLOAT, false, 0, 0); }
    }
    m.model = model; m.interiorCount = 0; m.interiorBuf = gl.createBuffer(); m.lipVerts = null;
    m.triBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.triBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, model.triangles, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    m.lineBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.lineBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(lines), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
  }

  /** Triangles drawn under the splats: eyeballs, teeth, gums, tongue and the part of the skin sheet that lines the mouth. */
  _buildInterior(vertices) {
    const gl = this.gl, m = this.mesh, model = m.model, comp = model.componentId, region = model.regionId, tri = m.triangles;
    const lips = [];
    let zFront = -Infinity;
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let v = 0; v < m.V; ++v) {
      if (comp[v] === 0 && region && (region[v] === LIP_REGIONS[0] || region[v] === LIP_REGIONS[1])) { lips.push(v); zFront = Math.max(zFront, vertices[v * 3 + 2]); }
      if (comp[v] >= 3) for (let k = 0; k < 3; ++k) { lo[k] = Math.min(lo[k], vertices[v * 3 + k]); hi[k] = Math.max(hi[k], vertices[v * 3 + k]); }
    }
    const inBag = (v) => {
      if (comp[v] !== 0 || !region || region[v] !== 255) return false;
      const x = vertices[v * 3], y = vertices[v * 3 + 1], z = vertices[v * 3 + 2];
      return x >= lo[0] - 0.006 && x <= hi[0] + 0.006 && y >= lo[1] - 0.006 && y <= hi[1] + 0.006 && z >= lo[2] - 0.006 && z <= hi[2] + 0.006 && z < zFront - 0.012;
    };
    // The lips themselves, and the lining that runs from them back to the mouth bag, go under the splats
    // too, in the avatar's lip colour: the lining has no splats of its own, and where the splats of the
    // lips thin out the gap shows lip, so the teeth are hidden by a clean edge instead of a ragged one.
    const lipSet = new Uint8Array(m.V);
    if (this.lipColor) {                   // avatars made before the lip colour was recorded keep their splats there
      for (const v of lips) lipSet[v] = 1;
      let frontier = lips.slice();
      while (frontier.length) {
        const mark = new Uint8Array(m.V);
        for (const v of frontier) mark[v] = 1;
        const next = [];
        for (let t = 0; t < tri.length; t += 3) {
          const a = tri[t], b = tri[t + 1], c = tri[t + 2];
          if (!(mark[a] || mark[b] || mark[c])) continue;
          for (const v of [a, b, c]) if (!lipSet[v] && comp[v] === 0 && region[v] === 255 && !inBag(v)) { lipSet[v] = 1; next.push(v); }
        }
        frontier = next;
      }
    }
    // Of the lips proper only the inner margin goes under the splats: the labelled lip regions run on into
    // the skin around the mouth, which must not turn lip-coloured where the splats thin out.
    if (this.lipColor) {
      const lining = [];
      for (let v = 0; v < m.V; ++v) if (lipSet[v] && region[v] === 255) lining.push(v);
      for (const v of lips) {
        const x = vertices[v * 3], y = vertices[v * 3 + 1], z = vertices[v * 3 + 2];
        let best = Infinity;
        for (const u of lining) { const dx = vertices[u * 3] - x, dy = vertices[u * 3 + 1] - y, dz = vertices[u * 3 + 2] - z; best = Math.min(best, dx * dx + dy * dy + dz * dz); }
        if (best > 0.004 * 0.004) lipSet[v] = 0;
      }
    }
    const idx = [], skin = [];
    for (let t = 0; t < tri.length; t += 3) {
      const a = tri[t], b = tri[t + 1], c = tri[t + 2];
      if (comp[a] >= 1 || (inBag(a) && inBag(b) && inBag(c))) idx.push(a, b, c);
      else if (lipSet[a] && lipSet[b] && lipSet[c]) idx.push(a, b, c);
      else if ((lipSet[a] || inBag(a)) && (lipSet[b] || inBag(b)) && (lipSet[c] || inBag(c))) idx.push(a, b, c);   // the seam between the two
      else skin.push(a, b, c);                 // everything else is skin: it goes under the splats in the photo's own colours
    }
    for (let v = 0; v < m.V; ++v) m.kind[v] = comp[v] === 1 || comp[v] === 2 ? 2 : comp[v] >= 3 ? 1 : lipSet[v] ? 3 : 0;
    gl.bindBuffer(gl.ARRAY_BUFFER, m.kindBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, m.kind);
    const bag = [];
    for (let v = 0; v < m.V; ++v) if (inBag(v)) bag.push(v);
    m.cavityVerts = Uint16Array.from(bag);
    this._paintMesh();
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.interiorBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(idx), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
    m.interiorCount = idx.length;
    m.interiorTris = Uint16Array.from(idx);
    m.skinTris = Uint16Array.from(skin);
    this._maskSkin();
    m.lipVerts = Uint16Array.from(lips);
    // Points the teeth are seated by: tips of the central incisors, and the ridge of the lower lip in front.
    const R = this.headRot, mat = model.materialId;
    let cx = 0, cy = 0, cz = 0;
    for (const v of lips) { cx += vertices[v * 3]; cy += vertices[v * 3 + 1]; cz += vertices[v * 3 + 2]; }
    cx /= lips.length || 1; cy /= lips.length || 1; cz /= lips.length || 1;
    const side = (v) => (vertices[v * 3] - cx) * R[0] + (vertices[v * 3 + 1] - cy) * R[1] + (vertices[v * 3 + 2] - cz) * R[2];
    const height = (v) => (vertices[v * 3] - cx) * R[3] + (vertices[v * 3 + 1] - cy) * R[4] + (vertices[v * 3 + 2] - cz) * R[5];
    const extreme = (pick, sign, band) => {
      const c = [];
      for (let v = 0; v < m.V; ++v) if (pick(v) && Math.abs(side(v)) < 0.006) c.push(v);
      let best = -Infinity;
      for (const v of c) best = Math.max(best, sign * height(v));
      return Uint16Array.from(c.filter((v) => sign * height(v) > best - band));
    };
    m.lowerTips = extreme((v) => comp[v] === 4 && mat[v] === 1, 1, 0.0015);
    m.upperTips = extreme((v) => comp[v] === 3 && mat[v] === 1, -1, 0.0015);
    m.lipRidge = extreme((v) => comp[v] === 0 && region[v] === LIP_REGIONS[1], 1, 0.002);
    const jaw = [], upper = [];
    const tongue = [];
    for (let v = 0; v < m.V; ++v) { if (comp[v] === 4) jaw.push(v); else if (comp[v] === 5) tongue.push(v); else if (comp[v] === 3) upper.push(v); }
    m.jawVerts = Uint16Array.from(jaw); m.upperVerts = Uint16Array.from(upper); m.tongueVerts = Uint16Array.from(tongue);
    // The lining of the lower half of the mouth hangs between the lower lip and the lower gums, so it has to
    // go where the jaw goes: fully next to the gums, not at all where it meets the lip.
    const lowerLip = lips.filter((v) => region[v] === LIP_REGIONS[1]);
    const nearest = (v, set, step) => {
      const x = vertices[v * 3], y = vertices[v * 3 + 1], z = vertices[v * 3 + 2];
      let best = Infinity;
      for (let i = 0; i < set.length; i += step) {
        const a = set[i] * 3, dx = vertices[a] - x, dy = vertices[a + 1] - y, dz = vertices[a + 2] - z, d = dx * dx + dy * dy + dz * dz;
        if (d < best) best = d;
      }
      return Math.sqrt(best);
    };
    const smooth = (a, b, x) => { const t = Math.min(Math.max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t); };
    // Lower half: below the line where the lips meet, taken locally from the inner edge of the two lips
    // (their vertices that touch the lining). Measuring against the teeth instead put the lining of an
    // upper lip that hangs over the incisors in the lower half, and it swung down like a curtain.
    const isLining = (v) => comp[v] === 0 && region[v] === 255 && (lipSet[v] || inBag(v));
    const edge = new Uint8Array(m.V);
    for (let t = 0; t < tri.length; t += 3) {
      const a = tri[t], b = tri[t + 1], c = tri[t + 2];
      if (isLining(a) || isLining(b) || isLining(c)) { edge[a] = 1; edge[b] = 1; edge[c] = 1; }
    }
    const ringOf = (r) => lips.filter((v) => edge[v] && region[v] === r);
    const ringUp = ringOf(LIP_REGIONS[0]), ringLow = ringOf(LIP_REGIONS[1]);
    const heightAt = (ring, x) => {
      let best = Infinity, h = 0;
      for (const u of ring) { const d = Math.abs(side(u) - x); if (d < best) { best = d; h = height(u); } }
      return h;
    };
    const follow = [], weight = [];
    for (let v = 0; v < m.V; ++v) {
      if (!isLining(v)) continue;
      const x = side(v), seam = ringUp.length && ringLow.length ? 0.5 * (heightAt(ringUp, x) + heightAt(ringLow, x)) : 0;
      const w = (1 - smooth(seam - 0.003, seam - 0.0005, height(v))) * smooth(0, 0.003, nearest(v, lowerLip, 1));
      if (w > 0.01) { follow.push(v); weight.push(w); }
    }
    m.followVerts = Uint16Array.from(follow); m.followWeight = Float32Array.from(weight);
    m.lipSpread0 = this._lipState(vertices).spread;
  }

  /** Centre of the lips and how far they spread along the head's up axis (grows as the mouth opens). */
  _lipState(vertices) {
    const lv = this.mesh.lipVerts, R = this.headRot;
    let cx = 0, cy = 0, cz = 0;
    for (let i = 0; i < lv.length; ++i) { cx += vertices[lv[i] * 3]; cy += vertices[lv[i] * 3 + 1]; cz += vertices[lv[i] * 3 + 2]; }
    const n = Math.max(lv.length, 1);
    cx /= n; cy /= n; cz /= n;
    let s = 0;
    for (let i = 0; i < lv.length; ++i) {
      const u = (vertices[lv[i] * 3] - cx) * R[3] + (vertices[lv[i] * 3 + 1] - cy) * R[4] + (vertices[lv[i] * 3 + 2] - cz) * R[5];
      s += u * u;
    }
    return {centre: [cx, cy, cz], spread: Math.sqrt(s / n)};
  }

  /** Loads an avatar's appearance bank (or clears it). Layout matches the Gaussian data textures. */
  setBank(sections, meta) {
    const gl = this.gl;
    if (this.bank) { gl.deleteTexture(this.bank.tex); gl.deleteTexture(this.bank.mem); this.bank = null; }
    if (!meta || !sections.bank_rgba) return;
    const N = this.count, K = meta.frames, rows = Math.ceil(N / DATA_W);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA8, DATA_W, rows, K);
    const layer = new Uint8Array(DATA_W * rows * 4);
    for (let k = 0; k < K; ++k) {
      layer.set(sections.bank_rgba.subarray(k * N * 4, (k + 1) * N * 4));
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, k, DATA_W, rows, 1, gl.RGBA, gl.UNSIGNED_BYTE, layer);
    }
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, p, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const mem = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, mem);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, DATA_W, rows, 0, gl.RGBA, gl.UNSIGNED_BYTE, padded(Uint8Array, sections.bank_mem, 4, rows));
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    this.bank = {tex, mem, frames: K};
    this.bankSel.fill(0); this.bankW.fill(0); for (let r = 0; r < 3; ++r) this.bankW[r * 3] = 1;
  }

  /**
   * The mannequin's own mesh: GNM's render vertices (one per UV), its vertex colours and the edge-flow texture.
   * uv: sections of gnm_head_uvs.bin (vertex_uvs, uv_source, uv_triangles); image: edge-flow texture.
   */
  setMannequinAssets(uv, image) {
    const gl = this.gl, m = this.mesh, model = m.model;
    const src = uv.uv_source, N = src.length, B = [50 / 255, 156 / 255, 237 / 255];
    const mod = (scale, offset) => B.map((c) => c * scale + offset);
    // skin, teeth, gums, tongue, sclera, iris, pupil: Google's per-group modifiers of the base blue
    // (eyes: white sclera and a dark brown iris, as in the released demo renders, not the bluish defaults)
    const pal = [mod(1, 0), mod(0.6, 0.4), mod(0.7, 0), mod(0.7, 0), [0.93, 0.93, 0.92], [0.26, 0.16, 0.10], [0.02, 0.02, 0.02]];
    const colors = new Float32Array(N * 3), skin = new Float32Array(N);
    for (let i = 0; i < N; ++i) {
      const v = src[i];
      colors.set(pal[model.materialId[v]] || pal[0], i * 3);
      skin[i] = model.componentId[v] === 0 ? 1 : 0;
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const attr = (name, data, size, usage) => {
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, usage);
      const loc = gl.getAttribLocation(this.mqProg, name);
      if (loc >= 0) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0); }
      return buf;
    };
    const pos = new Float32Array(N * 3), nrm = new Float32Array(N * 3);
    const posBuf = attr('aPos', pos, 3, gl.DYNAMIC_DRAW), nrmBuf = attr('aNormal', nrm, 3, gl.DYNAMIC_DRAW);
    attr('aColor', colors, 3, gl.STATIC_DRAW); attr('aUv', new Float32Array(uv.vertex_uvs), 2, gl.STATIC_DRAW); attr('aSkin', skin, 1, gl.STATIC_DRAW);
    const triBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, triBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(uv.uv_triangles), gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, image);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    const aniso = gl.getExtension('EXT_texture_filter_anisotropic');
    if (aniso) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
    this.mq = {vao, posBuf, nrmBuf, pos, nrm, src, count: uv.uv_triangles.length, tex, stale: true,
      uvs: new Float32Array(uv.vertex_uvs), tris: new Uint16Array(uv.uv_triangles)};
  }

  /** The avatar's skin texture for the 'textured' style (an ImageBitmap), or null to drop it. */
  setSkinMap(image) {
    const gl = this.gl;
    if (this.skinMap) { gl.deleteTexture(this.skinMap); this.skinMap = null; }
    if (!image) return;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB8, gl.RGB, gl.UNSIGNED_BYTE, image);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const aniso = gl.getExtension('EXT_texture_filter_anisotropic');
    if (aniso) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
    this.skinMap = tex;
  }

  /** 'default': skin-toned anatomy with eyebrows. 'mannequin': the plain blue GNM head with its quad wire.
   *  'textured': the avatar's head with its own skin texture (drawn like the mannequin, by GNM's UVs). */
  setMeshStyle(style) {
    if (this.meshStyle === style) return;
    this.meshStyle = style;
    this._paintMesh();
  }

  _paintMesh() {
    const m = this.mesh, gl = this.gl;
    if (!m) return;
    const model = m.model, blue = this.meshStyle === 'mannequin', pal = blue ? MANNEQUIN_COLORS : MATERIAL_COLORS;
    for (let v = 0; v < m.V; ++v) m.colors.set(pal[model.materialId[v]] || pal[0], v * 3);
    if (!blue && model.regionId) for (let v = 0; v < m.V; ++v) {
      if (model.componentId[v] === 0 && (model.regionId[v] === BROW_REGIONS[0] || model.regionId[v] === BROW_REGIONS[1])) m.colors.set(BROW_COLOR, v * 3);
    }
    if (m.cavityVerts) for (const v of m.cavityVerts) m.colors.set(blue ? MANNEQUIN_CAVITY : CAVITY_COLOR, v * 3);
    if (!blue && this.eyeColors) {
      const mat = model.materialId, e = this.eyeColors;
      for (let v = 0; v < m.V; ++v) {
        if (mat[v] === 4 && e.sclera) m.colors.set(e.sclera, v * 3);
        else if (mat[v] === 5 && e.iris) m.colors.set(e.iris, v * 3);
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, m.colBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, m.colors);
  }

  /** Light on the face, as observed skin colour over the mesh's skin albedo; unknown skin means white light. */
  setSceneLight(skin) {
    const a = MATERIAL_COLORS[0];
    this.sceneLight = skin ? skin.map((v, i) => Math.min(Math.max(v / a[i], 0.12), 1.15)) : [1, 1, 1];
  }

  /**
   * Seats the teeth of the mouth pass. The head model moves its lower teeth much less than its lower lip,
   * so a wide open mouth leaves them standing in the middle of it; here the lower teeth, gums and tongue
   * swing down about the jaw hinge until no more than `show` metres of tooth stand above the lower lip.
   * `lift` raises the upper teeth, which are fixed to the skull (both come from the clip when there is one).
   */
  setTeeth(lift = 0, show = 0.003) { this.teeth = {lift, show}; }

  _seatTeeth(P) {
    const m = this.mesh, R = this.headRot, t = this.teeth;
    if (!t || !m.lowerTips || !m.lowerTips.length || !m.lipRidge.length || !m.upperTips.length) return;
    const mean = (set) => {
      let x = 0, y = 0, z = 0;
      for (let i = 0; i < set.length; ++i) { x += P[set[i] * 3]; y += P[set[i] * 3 + 1]; z += P[set[i] * 3 + 2]; }
      return [x / set.length, y / set.length, z / set.length];
    };
    const tipL = mean(m.lowerTips), ridge = mean(m.lipRidge), tipU = mean(m.upperTips);
    const rx = R[0], ry = R[1], rz = R[2], ux = R[3], uy = R[4], uz = R[5], fx = R[6], fy = R[7], fz = R[8];
    if (t.lift) for (let i = 0; i < m.upperVerts.length; ++i) {
      const a = m.upperVerts[i] * 3;
      P[a] += ux * t.lift; P[a + 1] += uy * t.lift; P[a + 2] += uz * t.lift;
    }
    // Measured against the ridge of the lip as the mesh has it. The lip the photo painted stands a little
    // higher than that, hence the allowance.
    const show = (tipL[0] - ridge[0]) * ux + (tipL[1] - ridge[1]) * uy + (tipL[2] - ridge[2]) * uz - LIP_ALLOWANCE;
    if (show <= t.show) return;
    // the hinge of the jaw: about 3 cm above the biting edge and 8.5 cm behind the incisors
    const hx = tipU[0] + ux * 0.03 - fx * 0.085, hy = tipU[1] + uy * 0.03 - fy * 0.085, hz = tipU[2] + uz * 0.03 - fz * 0.085;
    const lever = (tipL[0] - hx) * fx + (tipL[1] - hy) * fy + (tipL[2] - hz) * fz;
    const angle = Math.min((show - t.show) / Math.max(lever, 0.04), 0.4);
    const swing = (v, ang) => {
      const a = v * 3, c = Math.cos(ang), sn = Math.sin(ang);
      const dx = P[a] - hx, dy = P[a + 1] - hy, dz = P[a + 2] - hz;
      const k = (rx * dx + ry * dy + rz * dz) * (1 - c);
      P[a] = hx + dx * c + (ry * dz - rz * dy) * sn + rx * k;
      P[a + 1] = hy + dy * c + (rz * dx - rx * dz) * sn + ry * k;
      P[a + 2] = hz + dz * c + (rx * dy - ry * dx) * sn + rz * k;
    };
    for (let i = 0; i < m.jawVerts.length; ++i) swing(m.jawVerts[i], angle);
    for (let i = 0; i < m.tongueVerts.length; ++i) swing(m.tongueVerts[i], angle * 0.75);   // the tongue lifts off the floor of an open mouth
    for (let i = 0; i < m.followVerts.length; ++i) swing(m.followVerts[i], angle * m.followWeight[i]);
  }

  /** Lip colour of the avatar's own photo; without one the lips are left to the splats alone. */
  setLipColor(rgb) { this.lipColor = rgb || null; if (this.mesh) this.mesh.lipVerts = null; }

  /** Per vertex [V*3], the colour of the avatar's own skin next to it: what the lips drawn under the splats wear. Null: one colour. */
  setLipLocal(colors) {
    const gl = this.gl, m = this.mesh;
    this.lipLocal = !!(colors && m && colors.length === m.V * 3);
    if (!this.lipLocal) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, m.lipBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, colors);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  /**
   * The skin's own colour at every vertex, for the surface drawn under the splats. Splats are flat discs: seen
   * edge on, as on the side of the nose when the head turns, they leave gaps, and what showed through was the
   * backdrop or the far eye. With the skin underneath, a gap shows skin, and the surface hides what is behind it.
   */
  setSkinUnder(colors, reach) {
    const gl = this.gl, m = this.mesh;
    this.skinUnder = !!(colors && m && colors.length === m.V * 3);
    if (!this.skinUnder) return;
    if (reach !== undefined) { this.skinReach = reach; this._maskSkin(); }
    this.skinColors = colors;
    if (this.skinTex) this._skinTexColours(colors);
    gl.bindBuffer(gl.ARRAY_BUFFER, m.skinColBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, colors);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  /**
   * The skin that goes under the splats: only as far as the photo and the clip reach (skinReach, per vertex).
   * The rest of the mesh, the neck under the collar or the back of the head, has no colour of its own and stays out.
   */
  _maskSkin() {
    const gl = this.gl, m = this.mesh;
    if (!m || !m.skinTris) return;
    let tris = m.skinTris;
    const reach = this.skinReach;
    if (reach && reach.length === m.V) {
      const keep = [];
      for (let t = 0; t < tris.length; t += 3) if (reach[tris[t]] && reach[tris[t + 1]] && reach[tris[t + 2]]) keep.push(tris[t], tris[t + 1], tris[t + 2]);
      tris = Uint16Array.from(keep);
    }
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.skinIdxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, tris, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
    m.skinCount = tris.length;
    const b = this.skinTex, q = this.mq;
    if (b && q) {                                             // the same triangles on the UV mesh
      const V = m.V, key = (x, y, z) => { const lo = Math.min(x, y, z), hi = Math.max(x, y, z); return (lo * V + (x + y + z - lo - hi)) * V + hi; };
      const set = new Set();
      for (let t = 0; t < tris.length; t += 3) set.add(key(tris[t], tris[t + 1], tris[t + 2]));
      const keep = [];
      for (let t = 0; t < q.tris.length; t += 3) if (set.has(key(q.src[q.tris[t]], q.src[q.tris[t + 1]], q.src[q.tris[t + 2]]))) keep.push(q.tris[t], q.tris[t + 1], q.tris[t + 2]);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b.idx);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, Uint16Array.from(keep), gl.STATIC_DRAW);
      b.count = keep.length;
      // and the lips' inner margin and the lining of the mouth, laid over their shaded mesh
      const inside = new Set(), it = m.interiorTris || [], comp = m.model.componentId, keepIn = [];
      for (let t = 0; t < it.length; t += 3) if (comp[it[t]] === 0 && comp[it[t + 1]] === 0 && comp[it[t + 2]] === 0) inside.add(key(it[t], it[t + 1], it[t + 2]));
      for (let t = 0; t < q.tris.length; t += 3) if (inside.has(key(q.src[q.tris[t]], q.src[q.tris[t + 1]], q.src[q.tris[t + 2]]))) keepIn.push(q.tris[t], q.tris[t + 1], q.tris[t + 2]);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b.idxIn);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, Uint16Array.from(keepIn), gl.STATIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
      b.countIn = keepIn.length;
    }
  }

  /** Starts a skin texture of `layers` key frames, `size` texels square. False where the UV mesh is not loaded. */
  beginSkinTex(layers, size) {
    const gl = this.gl, q = this.mq, m = this.mesh;
    this.dropSkinTex();
    if (!q || !m) return false;
    size = Math.min(size, gl.getParameter(gl.MAX_TEXTURE_SIZE));
    if (layers + 1 > gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS)) return false;
    const N = q.src.length, levels = Math.floor(Math.log2(size)) + 1;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, levels, gl.RGBA8, size, size, layers + 1);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const frame = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, frame);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const buffer = (prog, vao, name, data, n, usage) => {
      const buf = gl.createBuffer();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, usage);
      const loc = gl.getAttribLocation(prog, name);
      if (loc >= 0) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, n, gl.FLOAT, false, 0, 0); }
      return buf;
    };
    // the bake: every triangle of the skin, flat in UV
    const comp = m.model.componentId, skinTris = [];
    // only the skin (lips and their lining included): teeth, tongue and eyeballs have UV islands of their own that lie
    // over the face's, and keep the clip's colours per vertex instead
    for (let t = 0; t < q.tris.length; t += 3) if (comp[q.src[q.tris[t]]] === 0) skinTris.push(q.tris[t], q.tris[t + 1], q.tris[t + 2]);
    const bakeVao = gl.createVertexArray();
    buffer(this.bakeProg, bakeVao, 'aUv', q.uvs, 2, gl.STATIC_DRAW);
    const imgBuf = buffer(this.bakeProg, bakeVao, 'aImg', new Float32Array(N * 2), 2, gl.DYNAMIC_DRAW);
    const trustBuf = buffer(this.bakeProg, bakeVao, 'aTrust', new Float32Array(N), 1, gl.DYNAMIC_DRAW);
    const frontBuf = buffer(this.bakeProg, bakeVao, 'aFront', new Float32Array(N), 1, gl.DYNAMIC_DRAW);
    const bakeIdx = gl.createBuffer(), flatIdx = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bakeIdx);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, Uint16Array.from(skinTris), gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, flatIdx);          // the same triangles again, for the draw's own vertex array
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, Uint16Array.from(skinTris), gl.STATIC_DRAW);
    const parts = [];                                         // eyeballs, teeth with gums, tongue: each its own triangles
    for (let c = 1; c <= 5; ++c) {
      const tris = [];
      for (let t = 0; t < q.tris.length; t += 3) if (comp[q.src[q.tris[t]]] === c) tris.push(q.tris[t], q.tris[t + 1], q.tris[t + 2]);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buf);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, Uint16Array.from(tris), gl.STATIC_DRAW);
      parts.push({component: c, buf, count: tris.length});
    }
    // the draw: the same mesh in place, under the splats
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, q.posBuf);
    const aPos = gl.getAttribLocation(this.underProg, 'aPos');
    gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
    buffer(this.underProg, vao, 'aUv', q.uvs, 2, gl.STATIC_DRAW);
    const colBuf = buffer(this.underProg, vao, 'aCol', new Float32Array(N * 3), 3, gl.DYNAMIC_DRAW);
    const memBuf = buffer(this.underProg, vao, 'aMem', new Float32Array(N * 3), 3, gl.STATIC_DRAW);
    const idx = gl.createBuffer(), idxIn = gl.createBuffer();
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    // The eyeballs, both in one small picture (left eye in the left half), a layer per key frame like the skin.
    // Their UVs are the eye seen from the front, with the back of the ball and the layers of the iris stacked over
    // the same disc: the bake keeps, per texel, the triangle furthest forward.
    const EYE = 256, eyeTex = gl.createTexture(), eyeDepth = gl.createRenderbuffer();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, eyeTex);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA8, EYE * 2, EYE, layers + 1);
    for (const pn of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, pn, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindRenderbuffer(gl.RENDERBUFFER, eyeDepth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, EYE * 2, EYE);
    this.skinBake = {tex, frame, fbo: gl.createFramebuffer(), size, layers, levels, bakeVao, imgBuf, trustBuf, frontBuf, bakeIdx, bakeCount: skinTris.length,
      eyeTex, eyeDepth, eyeFbo: gl.createFramebuffer(), eyeSize: EYE, front: new Float32Array(N),
      vao, colBuf, memBuf, idx, idxIn, flatIdx, parts, count: 0, countIn: 0, img: new Float32Array(N * 2), trust: new Float32Array(N), col: new Float32Array(N * 3)};
    return true;
  }

  /**
   * One key frame into its layer. source: the frame (a canvas); px, py: where every vertex of the model is in it,
   * in pixels; trust: rgba per vertex as mapFrame wrote it (alpha: how far the frame can be trusted there).
   */
  bakeSkinTex(layer, source, px, py, W, H, trust) {
    const gl = this.gl, b = this.skinBake, q = this.mq;
    if (!b) return;
    for (let i = 0, N = q.src.length; i < N; ++i) {
      const v = q.src[i];
      b.img[i * 2] = px[v] / W; b.img[i * 2 + 1] = py[v] / H; b.trust[i] = trust[v * 4 + 3] / 255;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, b.imgBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, b.img);
    gl.bindBuffer(gl.ARRAY_BUFFER, b.trustBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, b.trust);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    gl.activeTexture(gl.TEXTURE0 + 11);
    gl.bindTexture(gl.TEXTURE_2D, b.frame);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.bindFramebuffer(gl.FRAMEBUFFER, b.fbo);
    gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, b.tex, 0, layer);
    gl.viewport(0, 0, b.size, b.size);
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE); gl.depthMask(false);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(this.bakeProg);
    gl.uniform1i(gl.getUniformLocation(this.bakeProg, 'uFrame'), 11);
    gl.uniform1f(gl.getUniformLocation(this.bakeProg, 'uFront'), 0);
    gl.bindVertexArray(b.bakeVao);
    gl.drawElements(gl.TRIANGLES, b.bakeCount, gl.UNSIGNED_SHORT, 0);
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.activeTexture(gl.TEXTURE0);
    gl.depthMask(true);
  }

  /**
   * The eyeballs of the frame bakeSkinTex was just given, into the same layer of their own picture. px, py, trust
   * as there, for the mesh posed with each eyeball turned as GNM Prediction fitted it (verts): then the iris the
   * frame shows lands on the iris of the mesh, which is where the exported head will look for it.
   */
  bakeEyeTex(layer, px, py, W, H, trust, verts) {
    const gl = this.gl, b = this.skinBake, q = this.mq;
    if (!b || !b.parts) return;
    for (let i = 0, N = q.src.length; i < N; ++i) {
      const v = q.src[i];
      b.img[i * 2] = px[v] / W; b.img[i * 2 + 1] = py[v] / H; b.trust[i] = trust[v * 4 + 3] / 255; b.front[i] = verts[v * 3 + 2];
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, b.imgBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, b.img);
    gl.bindBuffer(gl.ARRAY_BUFFER, b.trustBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, b.trust);
    gl.bindBuffer(gl.ARRAY_BUFFER, b.frontBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, b.front);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    gl.activeTexture(gl.TEXTURE0 + 11);
    gl.bindTexture(gl.TEXTURE_2D, b.frame);
    gl.activeTexture(gl.TEXTURE0);
    gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
    gl.useProgram(this.bakeProg);
    gl.uniform1i(gl.getUniformLocation(this.bakeProg, 'uFrame'), 11);
    gl.bindVertexArray(b.bakeVao);
    {
      const E = b.eyeSize;
      gl.bindFramebuffer(gl.FRAMEBUFFER, b.eyeFbo);
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, b.eyeTex, 0, layer);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, b.eyeDepth);
      gl.viewport(0, 0, E * 2, E);
      gl.depthMask(true); gl.clearColor(0, 0, 0, 0); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS);
      gl.uniform1f(gl.getUniformLocation(this.bakeProg, 'uFront'), 1);
      for (const part of b.parts) {
        if (part.component > 2) continue;
        gl.viewport((part.component - 1) * E, 0, E, E);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, part.buf);
        gl.drawElements(gl.TRIANGLES, part.count, gl.UNSIGNED_SHORT, 0);
      }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b.bakeIdx);       // the vertex array keeps the skin's triangles
      gl.disable(gl.DEPTH_TEST);
      gl.uniform1f(gl.getUniformLocation(this.bakeProg, 'uFront'), 0);
      b.eyesBaked = true;
    }
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.depthMask(true);
  }

  /** One key frame's layer as bytes (size x size RGBA, colour times trust and trust), to keep the texture with the project. */
  readSkinLayer(layer) {
    const gl = this.gl, b = this.skinTex || this.skinBake;
    if (!b) return null;
    const out = new Uint8Array(b.size * b.size * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, b.fbo);
    gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, b.tex, 0, layer);
    gl.readPixels(0, 0, b.size, b.size, gl.RGBA, gl.UNSIGNED_BYTE, out);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return out;
  }

  /** The reverse: a layer kept with the project back into the texture begun with beginSkinTex. */
  loadSkinLayer(layer, bytes) {
    const gl = this.gl, b = this.skinBake;
    if (!b || bytes.length !== b.size * b.size * 4) return false;
    gl.activeTexture(gl.TEXTURE0 + 12);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, b.tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, layer, b.size, b.size, 1, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
    gl.activeTexture(gl.TEXTURE0);
    return true;
  }

  /** Closes the texture: the layer of the skin at rest, the mip levels, and the mix of the page's colour fit. mem: region membership per vertex. */
  finishSkinTex(baseLayer, fit, mem, mouth) {
    const gl = this.gl, b = this.skinBake, q = this.mq;
    if (!b) return false;
    const rest = (tex, w, h) => {                               // the layer of the thing at rest: see REST_FS
      const tmp = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + 11);
      gl.bindTexture(gl.TEXTURE_2D, tmp);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, b.fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tmp, 0);
      gl.viewport(0, 0, w, h);
      gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
      gl.useProgram(this.restProg);
      gl.activeTexture(gl.TEXTURE0 + 12);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.uniform1i(gl.getUniformLocation(this.restProg, 'uTex'), 12);
      gl.uniform1i(gl.getUniformLocation(this.restProg, 'uLayers'), b.layers);
      gl.uniform1i(gl.getUniformLocation(this.restProg, 'uBase'), baseLayer);
      const corner = gl.getAttribLocation(this.restProg, 'aCorner');
      if (!b.quad) {
        b.quad = gl.createVertexArray(); b.quadBuf = gl.createBuffer();
        gl.bindVertexArray(b.quad);
        gl.bindBuffer(gl.ARRAY_BUFFER, b.quadBuf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(corner); gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
      }
      gl.bindVertexArray(b.quad);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.bindVertexArray(null);
      gl.copyTexSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, b.layers, 0, 0, w, h);   // from the framebuffer into the last layer
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.deleteTexture(tmp);
    };
    rest(b.eyeTex, b.eyeSize * 2, b.eyeSize);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    rest(b.tex, b.size, b.size);
    gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    const aniso = gl.getExtension('EXT_texture_filter_anisotropic');
    if (aniso) gl.texParameterf(gl.TEXTURE_2D_ARRAY, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
    gl.activeTexture(gl.TEXTURE0);
    const N = q.src.length, m3 = new Float32Array(N * 3);
    const comp = this.mesh.model.componentId;
    if (mem) for (let i = 0; i < N; ++i) {
      const v = q.src[i];
      if (mouth && mouth[v]) { m3[i * 3 + 2] = 1; continue; }     // the mouth goes with the lower face
      m3[i * 3] = mem[v * 3]; m3[i * 3 + 1] = mem[v * 3 + 1]; m3[i * 3 + 2] = mem[v * 3 + 2];
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, b.memBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, m3);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    b.gain = fit.map((f) => f[0]); b.offset = fit.map((f) => f[1] / 255);
    this.skinTex = b; this.skinBake = null;
    this._syncUvMesh();
    if (this.skinColors) this._skinTexColours(this.skinColors);
    this._maskSkin();
    return true;
  }

  /** Per splat, 0..255: how much of the skin it lies on has the clip's texture under it (see uYield). */
  setSplatYield(values) {
    const gl = this.gl;
    if (!values) { if (this.textures.yield) { gl.deleteTexture(this.textures.yield); delete this.textures.yield; } return; }
    const rows = Math.max(1, Math.ceil(this.count / DATA_W));
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this._tex('yield', gl.R8, gl.RED, gl.UNSIGNED_BYTE, DATA_W, rows, padded(Uint8Array, values, 1, rows));
  }

  /**
   * The texture of the whole head as the stage mixes it for the pose it is in: 2 x size wide, size high, RGBA
   * bytes, first row = the bottom (v = 0). Left half: the skin in GNM's UV layout. Right half: eyeballs, teeth
   * with gums and tongue, one cell each (ATLAS; the server lays the exported mesh's UVs out the same way).
   * The borders of every UV island are padded outwards, so that filtering and video compression find skin there
   * and not the black between islands.
   */
  renderSkinUV() {
    const gl = this.gl, st = this.skinTex;
    if (!st) return null;
    const size = st.size, W = size * 2;
    if (!st.outTex) {
      st.outTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, st.outTex);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, W, size);
      st.outFbo = gl.createFramebuffer();
      st.outDepth = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, st.outDepth);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, W, size);
      st.out = new Uint8Array(W * size * 4);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, st.outFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, st.outTex, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, st.outDepth);
    gl.viewport(0, 0, W, size);
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE); gl.depthMask(true);
    gl.clearColor(0, 0, 0, 1); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.depthMask(false);
    const P = this.underProg, u = (n) => gl.getUniformLocation(P, n);
    gl.useProgram(P);
    gl.uniform1f(u('uFlatUV'), 1); gl.uniform1f(u('uOverlay'), 0); gl.uniform1f(u('uPush'), 0); gl.uniform1f(u('uFlatFront'), 0);
    gl.activeTexture(gl.TEXTURE0 + 12);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, st.tex);
    gl.uniform1i(u('uTex'), 12);
    gl.uniform3iv(u('uSel[0]'), this.texSel || this.bankSel);
    gl.uniform3fv(u('uW[0]'), this.texW || this.bankW);
    gl.uniform3fv(u('uGain'), st.gain); gl.uniform3fv(u('uOffset'), st.offset);
    gl.uniform1f(u('uRest'), st.layers);
    gl.uniform1f(u('uBankOn'), this.bankOn && (this.bank || this.texSel) ? 1 : 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindVertexArray(st.vao);
    // An island: first moved a few pixels every way, then in place on top of that. stacked: an eyeball's UVs are
    // its front seen flat, with the back of the ball and the layers of the iris all over the same disc; there the
    // triangle furthest forward on the head is the one written.
    const island = (buf, count, x, y, w, h, stacked) => {
      gl.viewport(x, y, w, h);
      gl.enable(gl.SCISSOR_TEST); gl.scissor(x, y, w, h);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buf);
      gl.uniform1f(u('uFlatFront'), stacked ? 1 : 0);
      for (const d of [8, 5, 3, 1.5, 0]) {
        const dirs = d ? [[1, 0], [-1, 0], [0, 1], [0, -1], [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7]] : [[0, 0]];
        if (stacked) {                                       // each pass its own depth: nearest wins within it, the later pass goes on top
          gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.depthMask(true);
        }
        for (const [dx, dy] of dirs) {
          if (stacked) gl.clear(gl.DEPTH_BUFFER_BIT);
          gl.uniform2f(u('uFlatShift'), dx * d / w, dy * d / h);
          gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, 0);
        }
      }
      gl.disable(gl.DEPTH_TEST); gl.depthMask(false); gl.uniform1f(u('uFlatFront'), 0);
      gl.disable(gl.SCISSOR_TEST);
    };
    gl.uniform1f(u('uPlain'), 0); gl.uniform4f(u('uUvXf'), 1, 1, 0, 0);
    island(st.flatIdx, st.bakeCount, 0, 0, size, size);
    for (const part of st.parts) {
      const i = part.component - 1, col = i % 2, row = Math.floor(i / 2), eye = part.component <= 2 && st.eyesBaked;
      // an eyeball: its own baked picture, at rest (the ball turns under it; it does not change with the expression)
      gl.activeTexture(gl.TEXTURE0 + 12);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, eye ? st.eyeTex : st.tex);
      gl.activeTexture(gl.TEXTURE0);
      gl.uniform1f(u('uPlain'), eye ? 0 : 1);
      gl.uniform1f(u('uBankOn'), 0);
      gl.uniform4f(u('uUvXf'), eye ? 0.5 : 1, 1, eye ? (part.component - 1) * 0.5 : 0, 0);
      const x = Math.round((0.5 + col * 0.25 + ATLAS.mu) * W), y = Math.round((row / 3 + ATLAS.mv) * size);
      island(part.buf, part.count, x, y, Math.round((0.25 - 2 * ATLAS.mu) * W), Math.round((1 / 3 - 2 * ATLAS.mv) * size), part.component <= 2);
    }
    gl.uniform1f(u('uPlain'), 0); gl.uniform2f(u('uFlatShift'), 0, 0); gl.uniform1f(u('uFlatUV'), 0); gl.uniform4f(u('uUvXf'), 1, 1, 0, 0);
    gl.bindVertexArray(null);
    gl.viewport(0, 0, W, size);
    gl.readPixels(0, 0, W, size, gl.RGBA, gl.UNSIGNED_BYTE, st.out);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.depthMask(true);
    return st.out;
  }

  dropSkinTex() {
    const gl = this.gl;
    this.setSplatYield(null);
    for (const b of [this.skinTex, this.skinBake]) {
      if (!b) continue;
      gl.deleteTexture(b.tex); gl.deleteTexture(b.frame); gl.deleteFramebuffer(b.fbo);
      gl.deleteTexture(b.eyeTex); gl.deleteRenderbuffer(b.eyeDepth); gl.deleteFramebuffer(b.eyeFbo);
      if (b.outTex) { gl.deleteTexture(b.outTex); gl.deleteFramebuffer(b.outFbo); gl.deleteRenderbuffer(b.outDepth); }
      for (const part of b.parts || []) gl.deleteBuffer(part.buf);
      gl.deleteVertexArray(b.bakeVao); gl.deleteVertexArray(b.vao);
      for (const k of ['imgBuf', 'trustBuf', 'frontBuf', 'bakeIdx', 'colBuf', 'memBuf', 'idx', 'idxIn', 'flatIdx', 'quadBuf']) if (b[k]) gl.deleteBuffer(b[k]);
      if (b.quad) gl.deleteVertexArray(b.quad);
    }
    this.skinTex = null; this.skinBake = null;
  }

  /** The vertex colours of the skin onto the UV mesh, for where the texture has nothing. */
  _skinTexColours(colors) {
    const gl = this.gl, b = this.skinTex, q = this.mq;
    const comp = this.mesh.model.componentId, paint = this.mesh.colors;
    for (let i = 0, N = q.src.length; i < N; ++i) {
      const v = q.src[i] * 3;
      // eyes, teeth and tongue: as the clip showed them once it is mapped, their painted colours until then
      const from = comp[q.src[i]] !== 0 && paint && !(this.eyeMapped && colors[v] >= 0 && colors[v] + colors[v + 1] + colors[v + 2] > 0) ? paint : colors;
      b.col[i * 3] = from[v]; b.col[i * 3 + 1] = from[v + 1]; b.col[i * 3 + 2] = from[v + 2];
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, b.colBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, b.col);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  /** Iris and sclera colours sampled from the avatar's own photo, for the mesh eyeballs. */
  setEyeColors(iris, sclera) {
    this.eyeColors = {iris: iris || null, sclera: sclera || null};
    this._paintMesh();
  }

  updateMesh(vertices) {
    const gl = this.gl, m = this.mesh;
    if (!m) return;
    if (!m.lipVerts) this._buildInterior(vertices);
    const lip = this._lipState(vertices), R = this.headRot;
    if (this.teeth && this.meshStyle !== 'mannequin') {            // the caller's vertices stay as the model gave them
      if (!m.seated) m.seated = new Float32Array(m.V * 3);
      m.seated.set(vertices.subarray(0, m.V * 3));
      vertices = m.seated;
      this._seatTeeth(vertices);
    }
    m.mouthFront = [lip.centre[0] + R[6] * 0.012, lip.centre[1] + R[7] * 0.012, lip.centre[2] + R[8] * 0.012];
    m.mouthLight = 0.82 + 0.18 * Math.min(Math.max((lip.spread - m.lipSpread0) / 0.004, 0), 1);
    const n = m.normals, tri = m.triangles;
    n.fill(0);
    for (let t = 0; t < tri.length; t += 3) {
      const a = tri[t] * 3, b = tri[t + 1] * 3, c = tri[t + 2] * 3;
      const e1x = vertices[b] - vertices[a], e1y = vertices[b + 1] - vertices[a + 1], e1z = vertices[b + 2] - vertices[a + 2];
      const e2x = vertices[c] - vertices[a], e2y = vertices[c + 1] - vertices[a + 1], e2z = vertices[c + 2] - vertices[a + 2];
      const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
      n[a] += nx; n[a + 1] += ny; n[a + 2] += nz;
      n[b] += nx; n[b + 1] += ny; n[b + 2] += nz;
      n[c] += nx; n[c + 1] += ny; n[c + 2] += nz;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, m.posBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, vertices.subarray(0, m.V * 3));
    gl.bindBuffer(gl.ARRAY_BUFFER, m.nrmBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, n);
    this._posed = vertices;                                  // the caller's own array: it holds the pose on stage until the next one
    this._syncUvMesh();
  }

  /**
   * The pose on stage onto the UV mesh (one vertex per UV), which the mannequin and the textured skin draw.
   * Also called when the skin's texture is finished: the pose may not change for a long while after that, and
   * until it did the textured skin had no positions at all and the face was simply missing.
   */
  _syncUvMesh() {
    const gl = this.gl, q = this.mq, m = this.mesh, vertices = this._posed;
    if (!q || !m || !vertices) return;
    if (!(this.meshStyle === 'mannequin' || this.meshStyle === 'textured' || this.skinTex)) { q.posed = false; return; }
    const n = m.normals;
    for (let i = 0, N = q.src.length; i < N; ++i) {
      const a = q.src[i] * 3, b = i * 3;
      q.pos[b] = vertices[a]; q.pos[b + 1] = vertices[a + 1]; q.pos[b + 2] = vertices[a + 2];
      q.nrm[b] = n[a]; q.nrm[b + 1] = n[a + 1]; q.nrm[b + 2] = n[a + 2];
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, q.posBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, q.pos);
    gl.bindBuffer(gl.ARRAY_BUFFER, q.nrmBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, q.nrm);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    q.posed = true;
  }

  // ------------------------------------------------------------------ draw --

  resize(width, height) {
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width; this.canvas.height = height;
    }
  }

  /** mode: 'splat' | 'wire' | 'mesh' | 'proxy' (the conditioning render: black backdrop, no wire). */
  render(view, proj, mode, wireColor = [0.56, 0.64, 1.0]) {
    const gl = this.gl;
    const w = this.canvas.width, h = this.canvas.height;
    gl.viewport(0, 0, w, h);
    const proxy = mode === 'proxy';
    if (proxy) gl.clearColor(0, 0, 0, 1);
    else if (this.background) gl.clearColor(this.background[0], this.background[1], this.background[2], 1);
    else gl.clearColor(0, 0, 0, 0);
    gl.clearDepth(1);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const interior = this.interior && !this.hideSynthetic && mode !== 'mesh' && !proxy && this.count && this.mesh && this.mesh.interiorCount > 0;
    const under = interior && this.skinUnder && this.skinOn !== false && this.mesh.skinCount > 0;
    // Mouth, eyeballs and (when the avatar has its colours) the skin itself, as a surface under the splats.
    // pushSkin and pushInside move each away from the camera by that many metres.
    const drawUnder = (pushSkin, pushInside, colour) => {
      const m = this.mesh, U = (n) => gl.getUniformLocation(this.meshProg, n);
      const st = colour && under && this.skinTex && this.skinTex.count > 0 && this.skinTexOn !== false && this.mq && this.mq.posed ? this.skinTex : null;
      const textured = (index, count, push, overlay) => {
        const P = this.underProg, u = (n) => gl.getUniformLocation(P, n);
        gl.useProgram(P);
        gl.uniformMatrix4fv(u('uView'), false, view);
        gl.uniformMatrix4fv(u('uProj'), false, proj);
        gl.uniform1f(u('uPush'), push);
        gl.uniform1f(u('uOverlay'), overlay ? 1 : 0);
        gl.activeTexture(gl.TEXTURE0 + 12);
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, st.tex);
        gl.uniform1i(u('uTex'), 12);
        gl.uniform1f(u('uFlatUV'), 0); gl.uniform1f(u('uPlain'), 0); gl.uniform4f(u('uUvXf'), 1, 1, 0, 0);
        gl.uniform3iv(u('uSel[0]'), this.texSel || this.bankSel);     // a texture from another video has its own key frames
        gl.uniform3fv(u('uW[0]'), this.texW || this.bankW);
        gl.uniform3fv(u('uGain'), st.gain); gl.uniform3fv(u('uOffset'), st.offset);
        gl.uniform1f(u('uRest'), st.layers);
        gl.uniform1f(u('uBankOn'), this.bankOn && (this.bank || this.texSel) ? 1 : 0);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindVertexArray(st.vao);
        gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
        gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK);
        if (overlay) { gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); } else gl.disable(gl.BLEND);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, index);
        gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, 0);
        gl.bindVertexArray(null);
        gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
      };
      if (st) textured(st.idx, st.count, pushSkin, false);    // the skin with the clip as its texture
      gl.useProgram(this.meshProg);
      gl.uniformMatrix4fv(U('uView'), false, view);
      gl.uniformMatrix4fv(U('uProj'), false, proj);
      gl.uniform4f(U('uFlat'), 0, 0, 0, 0);
      gl.uniform1f(U('uProxy'), 0);
      gl.uniform1f(U('uGloss'), 0);
      gl.uniform3f(U('uMouthFront'), m.mouthFront[0], m.mouthFront[1], m.mouthFront[2]);
      gl.uniform1f(U('uMouthLight'), m.mouthLight);
      gl.uniform3f(U('uSceneLight'), this.sceneLight[0], this.sceneLight[1], this.sceneLight[2]);
      const lc = this.lipColor || [0.6, 0.3, 0.3];
      gl.uniform3f(U('uLipColor'), lc[0], lc[1], lc[2]);
      gl.uniform1f(U('uLipLocal'), this.lipLocal ? 1 : 0);
      gl.uniform1f(U('uEyeMapped'), this.eyeMapped && this.skinUnder ? 1 : 0);
      gl.uniformMatrix3fv(U('uHeadRot'), false, this.headRot);
      gl.bindVertexArray(m.vao);
      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
      gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK);
      gl.disable(gl.BLEND);
      if (under && !st) {
        gl.uniform1f(U('uInteriorPass'), 2);
        gl.uniform1f(U('uPush'), pushSkin);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.skinIdxBuf);
        gl.drawElements(gl.TRIANGLES, m.skinCount, gl.UNSIGNED_SHORT, 0);
      }
      gl.uniform1f(U('uInteriorPass'), 1);
      gl.uniform1f(U('uPush'), pushInside);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.interiorBuf);
      gl.drawElements(gl.TRIANGLES, m.interiorCount, gl.UNSIGNED_SHORT, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.triBuf);
      gl.bindVertexArray(null);
      gl.disable(gl.CULL_FACE);
      gl.uniform1f(U('uInteriorPass'), 0);
      gl.uniform1f(U('uPush'), 0);
      if (st && st.countIn > 0 && this.mouthTexOn !== false) textured(st.idxIn, st.countIn, pushInside - 0.00005, true);   // the mouth as the clip showed it, over its shaded mesh
    };
    // Where everything really is: a lid 0.1 mm in front of an eyeball covers it, lips cover teeth.
    if (interior) drawUnder(0.0001, 0.0008, true);

    if (mode !== 'mesh' && !proxy && this.count && !this.underOnly) {    // underOnly: look at the surface under the splats by itself
      gl.useProgram(this.splatProg);
      if (interior) { gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); } else gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      const names = ['t0', 't1', 't2', 'color', 'bindW', 'palette', 'bindIdx'];
      const uniforms = ['uT0', 'uT1', 'uT2', 'uColor', 'uBindW', 'uPalette', 'uBindIdx'];
      names.forEach((n, i) => {
        gl.activeTexture(gl.TEXTURE0 + i);
        gl.bindTexture(gl.TEXTURE_2D, this.textures[n]);
        gl.uniform1i(gl.getUniformLocation(this.splatProg, uniforms[i]), i);
      });
      gl.uniformMatrix4fv(gl.getUniformLocation(this.splatProg, 'uView'), false, view);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.splatProg, 'uProj'), false, proj);
      gl.uniform2f(gl.getUniformLocation(this.splatProg, 'uViewport'), w, h);
      gl.uniform1f(gl.getUniformLocation(this.splatProg, 'uHideFlags'), this.hideSynthetic ? 1 : 0);
      // A sampler2DArray may never share a unit with a sampler2D, bank or no bank.
      const bank = this.bankOn ? this.bank : null;
      gl.activeTexture(gl.TEXTURE0 + 7);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, bank ? bank.tex : this.emptyArray);
      gl.uniform1i(gl.getUniformLocation(this.splatProg, 'uBank'), 7);
      gl.activeTexture(gl.TEXTURE0 + 8);
      gl.bindTexture(gl.TEXTURE_2D, bank ? bank.mem : this.textures.color);
      gl.uniform1i(gl.getUniformLocation(this.splatProg, 'uBankMem'), 8);
      gl.uniform1f(gl.getUniformLocation(this.splatProg, 'uBankOn'), bank ? 1 : 0);
      gl.uniform3iv(gl.getUniformLocation(this.splatProg, 'uBankSel[0]'), this.bankSel);
      gl.uniform3fv(gl.getUniformLocation(this.splatProg, 'uBankW[0]'), this.bankW);
      gl.activeTexture(gl.TEXTURE0);
      gl.uniform2f(gl.getUniformLocation(this.splatProg, 'uInterior'), interior ? 1 : 0, this.hidePhotoEyes ? 1 : 0);
      gl.uniform2f(gl.getUniformLocation(this.splatProg, 'uEyeFade'), this.eyeFade[0], this.eyeFade[1]);
      const uSel = gl.getUniformLocation(this.splatProg, 'uSplatSel'), uBack = gl.getUniformLocation(this.splatProg, 'uEyeBack');
      if (under) {
        // 1. The eyeballs' own splats, against the true surface: a lid or the nose in front of the eye hides them.
        //    They sit on the eyeball (drawn 0.8 mm back) and are tested 0.6 mm back, so the lid wins even where it touches.
        gl.uniform1f(gl.getUniformLocation(this.splatProg, 'uCullBack'), this.cullBack === false ? 0 : 1);
        const yields = this.skinTex && this.skinTex.count > 0 && this.skinTexOn !== false && this.textures.yield && this.mq && this.mq.posed ? this.skinYield : 0;
        gl.uniform1f(gl.getUniformLocation(this.splatProg, 'uYield'), yields);
        gl.activeTexture(gl.TEXTURE0 + 13);
        gl.bindTexture(gl.TEXTURE_2D, this.textures.yield || this.textures.color);
        gl.uniform1i(gl.getUniformLocation(this.splatProg, 'uYieldTex'), 13);
        gl.activeTexture(gl.TEXTURE0);
        gl.uniform2f(gl.getUniformLocation(this.splatProg, 'uCullWin'), this.cullWindow[0], this.cullWindow[1]);
        gl.uniform4fv(gl.getUniformLocation(this.splatProg, 'uStretchWin'), this.stretchWindow);
        gl.uniform1f(gl.getUniformLocation(this.splatProg, 'uStretchFade'), this.stretchFade === false ? 0 : 1);
        gl.uniform1f(uSel, 1); gl.uniform1f(uBack, 0.0006);
        gl.bindVertexArray(this.vao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);
        gl.bindVertexArray(null);
        // 2. Everything else lies on the skin, a little above or below it: the skin goes 4 mm back in the depth
        //    buffer (not in the picture), so those splats pass and only what is really behind the head is hidden.
        gl.depthMask(true);
        gl.clear(gl.DEPTH_BUFFER_BIT);
        gl.colorMask(false, false, false, false);
        drawUnder(0.004, 0.0008, false);
        gl.colorMask(true, true, true, true);
        gl.useProgram(this.splatProg);
        gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(false);
        gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.uniform1f(uSel, 2); gl.uniform1f(uBack, 0);
      } else { gl.uniform1f(uSel, 0); gl.uniform1f(uBack, 0); gl.uniform1f(gl.getUniformLocation(this.splatProg, 'uCullBack'), 0); gl.uniform1f(gl.getUniformLocation(this.splatProg, 'uYield'), 0); gl.uniform1f(gl.getUniformLocation(this.splatProg, 'uStretchFade'), 0); }
      gl.bindVertexArray(this.vao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);
      gl.bindVertexArray(null);
      gl.disable(gl.DEPTH_TEST);
    }

    // The head by GNM's UVs: the blue mannequin with its line texture, or the avatar's head with its own skin texture.
    const textured = mode === 'mesh' && this.meshStyle === 'textured' && this.mq && this.skinMap;
    const mannequin = (mode === 'mesh' && this.meshStyle === 'mannequin' && this.mq) || textured;
    if (mannequin) {
      const q = this.mq;
      gl.useProgram(this.mqProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.mqProg, 'uView'), false, view);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.mqProg, 'uProj'), false, proj);
      gl.activeTexture(gl.TEXTURE0 + 10);
      gl.bindTexture(gl.TEXTURE_2D, textured ? this.skinMap : q.tex);
      gl.uniform1i(gl.getUniformLocation(this.mqProg, 'uSkinMap'), 10);
      gl.uniform1f(gl.getUniformLocation(this.mqProg, 'uTextured'), textured ? 1 : 0);
      gl.activeTexture(gl.TEXTURE0 + 9);
      gl.bindTexture(gl.TEXTURE_2D, q.tex);
      gl.uniform1i(gl.getUniformLocation(this.mqProg, 'uTex'), 9);
      gl.bindVertexArray(q.vao);
      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
      gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK);
      gl.disable(gl.BLEND);
      gl.drawElements(gl.TRIANGLES, q.count, gl.UNSIGNED_SHORT, 0);
      gl.bindVertexArray(null);
      gl.disable(gl.CULL_FACE);
      gl.depthMask(false); gl.disable(gl.DEPTH_TEST);
      gl.activeTexture(gl.TEXTURE0);
    }

    if (mode !== 'splat' && this.mesh && !mannequin) {
      const m = this.mesh;
      gl.useProgram(this.meshProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.meshProg, 'uView'), false, view);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.meshProg, 'uProj'), false, proj);
      const uFlat = gl.getUniformLocation(this.meshProg, 'uFlat');
      const blue = this.meshStyle === 'mannequin' && mode === 'mesh';
      gl.uniform1f(gl.getUniformLocation(this.meshProg, 'uGloss'), blue ? 0.22 : 0);
      gl.uniform1f(gl.getUniformLocation(this.meshProg, 'uProxy'), proxy ? 1 : 0);
      gl.uniform1f(gl.getUniformLocation(this.meshProg, 'uInteriorPass'), 0);
      gl.uniform1f(gl.getUniformLocation(this.meshProg, 'uPush'), 0);
      if (proxy) {
        const t0 = view[12], t1 = view[13], t2 = view[14];     // camera position = -R^T t
        gl.uniform3f(gl.getUniformLocation(this.meshProg, 'uCamPos'),
          -(view[0] * t0 + view[1] * t1 + view[2] * t2), -(view[4] * t0 + view[5] * t1 + view[6] * t2),
          -(view[8] * t0 + view[9] * t1 + view[10] * t2));
        gl.uniformMatrix3fv(gl.getUniformLocation(this.meshProg, 'uHeadRot'), false, this.headRot);
      }
      gl.bindVertexArray(m.vao);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(true);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.triBuf);
      if (mode === 'mesh' || proxy) {
        gl.disable(gl.BLEND);
        gl.uniform4f(uFlat, 0, 0, 0, 0);
        // The surface sits a hair behind its own wire, or the lines break up where depth ties.
        gl.uniform1f(gl.getUniformLocation(this.meshProg, 'uPush'), proxy ? 0 : 0.0005);
        gl.drawElements(gl.TRIANGLES, m.triCount, gl.UNSIGNED_SHORT, 0);
        gl.uniform1f(gl.getUniformLocation(this.meshProg, 'uPush'), 0);
      } else {
        // Depth only, so the wire hides behind the head it lies on.
        gl.colorMask(false, false, false, false);
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(1.5, 2.0);
        gl.uniform4f(uFlat, 0, 0, 0, 0);
        gl.drawElements(gl.TRIANGLES, m.triCount, gl.UNSIGNED_SHORT, 0);
        gl.disable(gl.POLYGON_OFFSET_FILL);
        gl.colorMask(true, true, true, true);
      }
      gl.disable(gl.CULL_FACE);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      if (!proxy && (this.showWire || mode === 'wire' || blue)) {
        if (blue) gl.uniform4f(uFlat, MANNEQUIN_WIRE[0], MANNEQUIN_WIRE[1], MANNEQUIN_WIRE[2], 0.42);
        else gl.uniform4f(uFlat, wireColor[0], wireColor[1], wireColor[2], mode === 'mesh' ? 0.28 : 0.62);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.lineBuf);
        gl.drawElements(gl.LINES, m.lineCount, gl.UNSIGNED_SHORT, 0);
      }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.triBuf);
      gl.bindVertexArray(null);
      gl.disable(gl.DEPTH_TEST);
    }
  }
}
