// Speech animation from audio: what the mouth does, read from the sound itself.
//
// No trained model and no dictionary: the analysis follows how speech sounds are made, so it works for any language.
//
//   vowels      voiced, loud. The first resonance of the mouth (formant F1) rises as the jaw opens: low in "i",
//               high in "a". The second (F2) is high with the lips spread and the tongue forward ("i", "e").
//               With the lips rounded ("u", "o") both resonances drop below 1 kHz and sit so close that they read as
//               one: what gives a rounded vowel away is that almost nothing of the sound is left between 1 and 3 kHz
//               (1 or 2 % of it, against 10 % or more in "i", "e", "a"). Within the rounded ones, "u" is darker
//               than "o". F1 drives the jaw, F2 the spread, and that missing middle the rounding.
//   fricatives  noise, no voice needed. "s" and "z" hiss high (most energy above 4.5 kHz): teeth together, lips a
//               little spread. "sh"/"ch"/"j" hiss lower: lips pushed out. "f"/"v" are weak and flat: the lower lip
//               comes up to the teeth.
//   stops       a short silence, then a burst. "p"/"b" (and the murmur of "m") close the lips: the vowel's F2 drops
//               on the way in and rises on the way out, and the burst is dull. "t"/"d"/"k"/"g" do not close the lips:
//               the jaw only narrows.
//   silence     the mouth rests.
//
// Formants differ from voice to voice, so F1 and F2 are read against the range this voice uses in this recording.
// The mouth does not jump: each control eases in and out, lips start rounding a little before the sound, and a lip
// closure is never smoothed away (a "p" that does not close is what gives lip-sync away).
//
// analyse() is plain arithmetic on samples (it also runs outside the browser, which is how it is tested);
// decodeAudio() is the browser's part.

const RATE = 16000, WIN = 400, HOP = 160, NFFT = 512, ORDER = 14;
export const CHANNELS = ['jawOpen', 'pucker', 'funnel', 'stretch', 'lipsPress', 'upperLipUp', 'lowerLipDown'];

/** The samples of an audio (or video) file, mixed to one channel: {samples: Float32Array, rate}. Browser only. */
export async function decodeAudio(file) {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  try {
    const buffer = await ctx.decodeAudioData(await file.arrayBuffer());
    const out = new Float32Array(buffer.length);
    for (let c = 0; c < buffer.numberOfChannels; c++) {
      const data = buffer.getChannelData(c);
      for (let i = 0; i < out.length; i++) out[i] += data[i] / buffer.numberOfChannels;
    }
    return {samples: out, rate: buffer.sampleRate};
  } finally { ctx.close(); }
}

function resample(x, from, to) {
  if (from === to) return x;
  const ratio = from / to, n = Math.floor(x.length / ratio), out = new Float32Array(n);
  const half = Math.max(1, Math.round(ratio / 2));          // average over the step: a plain low-pass before decimating
  for (let i = 0; i < n; i++) {
    const c = Math.round(i * ratio);
    let sum = 0, count = 0;
    for (let k = Math.max(0, c - half); k <= Math.min(x.length - 1, c + half); k++) { sum += x[k]; count++; }
    out[i] = sum / count;
  }
  return out;
}

function fft(re, im) {                                       // in place, length a power of two
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
        [cr, ci] = [cr * wr - ci * wi, cr * wi + ci * wr];
      }
    }
  }
}

// The two lowest resonances of the mouth in one frame: peaks of the smooth spectrum that linear prediction fits.
function formants(frame) {
  const r = new Float64Array(ORDER + 1);
  for (let k = 0; k <= ORDER; k++) { let s = 0; for (let i = k; i < frame.length; i++) s += frame[i] * frame[i - k]; r[k] = s; }
  if (r[0] < 1e-9) return [0, 0];
  const a = new Float64Array(ORDER + 1), tmp = new Float64Array(ORDER + 1);
  a[0] = 1;
  let err = r[0] * 1.0001;
  for (let i = 1; i <= ORDER; i++) {                         // Levinson-Durbin
    let acc = r[i];
    for (let j = 1; j < i; j++) acc += a[j] * r[i - j];
    const k = -acc / err;
    for (let j = 1; j < i; j++) tmp[j] = a[j] + k * a[i - j];
    for (let j = 1; j < i; j++) a[j] = tmp[j];
    a[i] = k;
    err *= 1 - k * k;
    if (err <= 0) return [0, 0];
  }
  // The resonances are the roots of the predictor's polynomial (Durand-Kerner): unlike peaks of the smooth spectrum,
  // roots still tell F1 from F2 when they sit close together, as in "u" and "o".
  const N = ORDER, zr = new Float64Array(N), zi = new Float64Array(N);
  for (let k = 0; k < N; k++) { const ang = 2 * Math.PI * (k + 0.35) / N; zr[k] = 0.9 * Math.cos(ang); zi[k] = 0.9 * Math.sin(ang); }
  for (let it = 0; it < 60; it++) {
    let moved = 0;
    for (let k = 0; k < N; k++) {
      let pr = 1, pi = 0;                                   // p(z) by Horner
      for (let c = 1; c <= N; c++) { const nr = pr * zr[k] - pi * zi[k] + a[c], ni = pr * zi[k] + pi * zr[k]; pr = nr; pi = ni; }
      let dr = 1, di = 0;
      for (let m = 0; m < N; m++) if (m !== k) { const ar = zr[k] - zr[m], ai = zi[k] - zi[m]; const nr = dr * ar - di * ai, ni = dr * ai + di * ar; dr = nr; di = ni; }
      const den = dr * dr + di * di + 1e-30, qr = (pr * dr + pi * di) / den, qi = (pi * dr - pr * di) / den;
      zr[k] -= qr; zi[k] -= qi;
      moved = Math.max(moved, Math.abs(qr) + Math.abs(qi));
    }
    if (moved < 1e-7) break;
  }
  const found = [];
  for (let k = 0; k < N; k++) {
    if (zi[k] <= 0.01) continue;
    const hz = Math.atan2(zi[k], zr[k]) * RATE / (2 * Math.PI), width = -Math.log(Math.hypot(zr[k], zi[k]) + 1e-12) * RATE / Math.PI;
    if (hz > 150 && hz < 4000 && width < 550) found.push(hz);
  }
  found.sort((x, y) => x - y);
  const f1 = found.find((f) => f < 1150) || 0;
  const f2 = f1 ? (found.find((f) => f > f1 + 120 && f < 3300) || 0) : 0;
  return [f1, f2];
}

const clamp = (v, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
const quantile = (values, q) => { const s = [...values].sort((a, b) => a - b); return s.length ? s[Math.min(s.length - 1, Math.floor(q * s.length))] : 0; };

/** What each 10 ms of the sound is (energy, voice, hiss, resonances). Exposed for the tests. */
export function features(samples, rate) {
  const x = resample(samples, rate, RATE);
  const count = Math.max(0, Math.floor((x.length - WIN) / HOP) + 1);
  const hann = Float64Array.from({length: WIN}, (_, i) => 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (WIN - 1)));
  const out = [];
  const re = new Float64Array(NFFT), im = new Float64Array(NFFT), pre = new Float64Array(WIN);
  for (let f = 0; f < count; f++) {
    const at = f * HOP;
    let energy = 0, crossings = 0;
    for (let i = 0; i < WIN; i++) {
      const v = x[at + i];
      energy += v * v;
      if (i && (v >= 0) !== (x[at + i - 1] >= 0)) crossings++;
      pre[i] = (v - 0.97 * (i ? x[at + i - 1] : 0)) * hann[i];
    }
    const db = 10 * Math.log10(energy / WIN + 1e-10);
    re.fill(0); im.fill(0);
    for (let i = 0; i < WIN; i++) re[i] = x[at + i] * hann[i];
    fft(re, im);
    let low = 0, mid = 0, high = 0, total = 0, weighted = 0;
    for (let i = 2; i < NFFT / 2; i++) {
      const p = re[i] * re[i] + im[i] * im[i], hz = i * RATE / NFFT;
      if (hz < 1000) low += p; else if (hz < 3000) mid += p; else high += p;
      total += p; weighted += p * hz;
    }
    // Voice: the frame repeats itself at the pitch period (60 to 400 Hz).
    let best = 0, zero = 0;
    for (let i = 0; i < WIN; i++) zero += x[at + i] * x[at + i];
    for (let lag = 40; lag <= 266; lag += 2) {
      let s = 0;
      for (let i = lag; i < WIN; i++) s += x[at + i] * x[at + i - lag];
      if (s / (zero + 1e-9) > best) best = s / (zero + 1e-9);
    }
    const [f1, f2] = best > 0.3 ? formants(pre) : [0, 0];
    out.push({db, voiced: best, zcr: crossings / WIN, centroid: total ? weighted / total : 0, low: low / (total + 1e-12), mid: mid / (total + 1e-12),
              high: high / (total + 1e-12), f1, f2});
  }
  return out;
}

/**
 * The mouth for every frame of a take, from speech.
 * samples, rate: the audio, one channel. fps: the frame rate of the take. strength: how wide the mouth goes (1 = as analysed).
 * Returns {fps, seconds, frames: [{jawOpen, pucker, funnel, stretch, lipsPress, upperLipUp, lowerLipDown}], kinds}
 * (kinds: what each 10 ms was taken for, 'V' vowel, 'S' s-like, 'X' sh-like, 'F' f-like, 'P' lips closed, 'T' other stop,
 * 'N' voiced murmur, '.' silence; for inspection).
 */
export function analyse(samples, rate, fps = 24, strength = 1) {
  const F = features(samples, rate), n = F.length;
  const dbs = F.map((f) => f.db);
  const peak = quantile(dbs, 0.95), floor = Math.max(quantile(dbs, 0.1), peak - 55), span = Math.max(12, peak - floor);
  const loud = F.map((f) => clamp((f.db - floor - 0.18 * span) / (0.62 * span)));
  const vowelish = F.map((f, i) => f.voiced > 0.45 && loud[i] > 0.35 && f.f1 > 0 && f.high < 0.35);
  // Rounded ("u", "o"): 0 when 4.5 % or more of the sound is between 1 and 3 kHz, 1 when 2 % or less.
  const back = F.map((f) => clamp((-1.35 - Math.log10(f.mid + 1e-6)) / 0.35));
  // This voice's own range of F1 and F2, from the vowels where the two can be told apart.
  const clear = F.map((f, i) => vowelish[i] && back[i] < 0.3 && f.f2 > 0);
  const f1s = F.filter((_, i) => clear[i]).map((f) => f.f1), f2s = F.filter((_, i) => clear[i]).map((f) => f.f2);
  const enough = f1s.length > 25;
  let f1lo = enough ? quantile(f1s, 0.08) : 300, f1hi = enough ? quantile(f1s, 0.92) : 750;
  let f2lo = enough ? quantile(f2s, 0.08) : 900, f2hi = enough ? quantile(f2s, 0.92) : 2200;
  if (f1hi - f1lo < 220) { const c = (f1hi + f1lo) / 2; f1lo = Math.min(f1lo, c - 160); f1hi = Math.max(f1hi, c + 160); }   // one vowel only: do not stretch noise
  if (f2hi - f2lo < 700) { const c = (f2hi + f2lo) / 2; f2lo = Math.min(f2lo, c - 450); f2hi = Math.max(f2hi, c + 450); }
  f1lo = Math.max(f1lo, 240); f1hi = Math.max(Math.min(f1hi, 950), f1lo + 250);

  const kinds = new Array(n).fill('.');
  const raw = CHANNELS.map(() => new Float32Array(n));
  const put = (i, values) => CHANNELS.forEach((c, k) => { raw[k][i] = values[c] || 0; });
  for (let i = 0; i < n; i++) {
    const f = F[i];
    if (loud[i] < 0.06) continue;
    if (vowelish[i]) {
      const b = back[i], gain = Math.sqrt(loud[i]);
      // Spread vowels: jaw from F1, spread from F2. Rounded ones: "u" (dark) nearly closed and puckered, "o" half open.
      const openF = clamp((f.f1 - f1lo) / (f1hi - f1lo)), front = f.f2 ? clamp((f.f2 - f2lo) / (f2hi - f2lo)) : 0.5;
      const openB = clamp((f.centroid - 400) / 280);
      const open = (1 - b) * openF + b * 0.55 * openB, spread = (1 - b) * clamp((front - 0.55) / 0.4) * (1 - 0.5 * openF);
      kinds[i] = 'V';
      put(i, {jawOpen: (0.12 + 0.78 * open) * gain, pucker: b * (1 - openB) * 0.85, funnel: b * (0.3 + 0.7 * openB) * 0.8,
              stretch: spread * 0.6, lowerLipDown: 0.25 * open * gain * (1 - b), upperLipUp: 0.12 * spread});
    } else if (f.voiced < 0.45 && (f.zcr > 0.25 || (f.high > 0.25 && f.zcr > 0.12))) {
      if (f.centroid > 4000) { kinds[i] = 'S'; put(i, {jawOpen: 0.07, stretch: 0.32, upperLipUp: 0.12}); }
      else { kinds[i] = 'X'; put(i, {jawOpen: 0.13, funnel: 0.5, pucker: 0.15}); }
    } else if (f.voiced > 0.45) {                           // voiced but not a clear vowel: a murmur ("m", "n", "l") or a weak vowel
      kinds[i] = 'N'; put(i, {jawOpen: 0.1 * loud[i]});
    }
  }

  // What sits between two vowels, by how loud it is against them:
  //   silence                a stop. The lips closed ("p", "b") if the vowel's F2 bends down towards the closure;
  //                          it bends up towards "t", "d", "k", "g", and then the jaw only narrows.
  //   a faint noise or buzz  "f" or "v": the lower lip at the upper teeth.
  //   a fuller murmur        "m" or "n" (or "l"): the lips closed if F2 bends down, or if the murmur is dark.
  const vowelDb = quantile(F.filter((_, i) => kinds[i] === 'V').map((f) => f.db), 0.5) || peak;
  const f2ok = (k) => (k >= 0 && k < n && kinds[k] === 'V' && back[k] < 0.3 && F[k].f2 > f2lo - 300 && F[k].f2 < f2hi + 300 ? F[k].f2 : 0);
  const bend = (near, far) => (near && far && Math.abs(near - far) < 700 ? (near - far < -40 ? 1 : near - far > 25 ? -1 : 0) : 0);
  const isQuiet = (i) => kinds[i] === '.' || kinds[i] === 'N' || kinds[i] === 'F';
  for (let i = 1; i < n - 1;) {
    if (!isQuiet(i) || kinds[i - 1] !== 'V') { i++; continue; }
    let j = i;
    while (j < n && isQuiet(j)) j++;
    const length = j - i;
    if (j < n && length >= 3 && length <= 24 && (kinds[j] === 'V' || kinds[j] === 'S' || kinds[j] === 'X')) {
      const level = quantile(F.slice(i, j).map((f) => f.db), 0.5) - vowelDb;
      const towardsLips = bend(f2ok(i - 1), f2ok(i - 5)) + bend(f2ok(j), f2ok(j + 4));
      const dark = quantile(F.slice(i, j).map((f) => f.centroid), 0.5) < 1000;
      let kind, pose;
      const quietest = Math.min(...F.slice(i, j).map((f) => f.db)) - vowelDb;      // a stop is silent at some point, whatever its burst
      if (quietest < -45) { kind = towardsLips > 0 ? 'P' : 'T'; }
      else if (level < -16) { kind = 'F'; }
      else { kind = towardsLips > 0 || (towardsLips === 0 && dark) ? 'P' : 'N'; }
      if (kind === 'P') pose = {lipsPress: 0.62, jawOpen: 0};
      else if (kind === 'T') pose = {jawOpen: 0.09, stretch: 0.1};
      else if (kind === 'F') pose = {jawOpen: 0.05, upperLipUp: 0.34, lipsPress: 0.14};
      else pose = {jawOpen: 0.1};
      for (let k = i; k < j; k++) { kinds[k] = kind; put(k, pose); }
    }
    i = Math.max(j, i + 1);
  }

  // The mouth eases: quick in, slower out; rounding starts early; closed lips stay closed.
  const eased = raw.map((channel, k) => {
    const name = CHANNELS[k], out = new Float32Array(n);
    const ahead = name === 'pucker' || name === 'funnel' ? 6 : name === 'lipsPress' ? 2 : 1;
    const attack = name === 'lipsPress' ? 0.75 : 0.45, release = name === 'lipsPress' ? 0.5 : name === 'jawOpen' ? 0.22 : 0.18;
    let v = 0;
    for (let i = 0; i < n; i++) {
      let target = channel[i];
      for (let a = 1; a <= ahead && i + a < n; a++) target = Math.max(target, channel[i + a] * (1 - a / (ahead + 1)));
      v += (target - v) * (target > v ? attack : release);
      out[i] = v;
    }
    return out;
  });
  const press = eased[CHANNELS.indexOf('lipsPress')], jaw = eased[CHANNELS.indexOf('jawOpen')];
  for (let i = 0; i < n; i++) if (kinds[i] === 'P' || (i + 1 < n && kinds[i + 1] === 'P')) { jaw[i] *= 0.15; press[i] = Math.max(press[i], 0.5); }

  // To the take's frames: the average of what falls in each, except a lip closure, which wins.
  const seconds = n * HOP / RATE, total = Math.max(1, Math.round(seconds * fps)), frames = [];
  for (let t = 0; t < total; t++) {
    const a = Math.floor(t / fps * RATE / HOP), b = Math.max(a + 1, Math.min(n, Math.floor((t + 1) / fps * RATE / HOP)));
    const frame = {};
    let closed = false;
    for (let i = a; i < b && i < n; i++) if (kinds[i] === 'P') closed = true;
    CHANNELS.forEach((c, k) => {
      let sum = 0, top = 0, count = 0;
      for (let i = a; i < b && i < n; i++) { sum += eased[k][i]; top = Math.max(top, eased[k][i]); count++; }
      let v = count ? sum / count : 0;
      if (c === 'lipsPress' && closed) v = top;
      if (c === 'jawOpen' && closed) v = Math.min(v, 0.04);
      frame[c] = Math.round(clamp(v * (c === 'lipsPress' ? 1 : strength), 0, 1.2) * 1000) / 1000;
    });
    frames.push(frame);
  }
  return {fps, seconds, frames, kinds: kinds.join(''), range: {f1: [Math.round(f1lo), Math.round(f1hi)], f2: [Math.round(f2lo), Math.round(f2hi)]}};
}
