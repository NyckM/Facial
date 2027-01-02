// The real frame rate of a clip, measured in the page.
//
// The browser does not say how many frames per second a video has, but it does say, for each frame it shows, the
// time that frame belongs to (requestVideoFrameCallback's mediaTime). Playing a second of the clip and looking at the
// steps between those times gives the rate: 25 for a 25 fps clip, 29.97 for a 29.97 one. Projects used to be read
// on a fixed grid of 24 frames per second, which repeats or drops frames of anything that is not 24.
const COMMON = [12, 15, 23.976, 24, 25, 29.97, 30, 47.952, 48, 50, 59.94, 60, 100, 119.88, 120];

/** Frames per second of `video` (a loaded, muted <video>), or null when the browser cannot tell. Leaves it paused. */
export async function measureFps(video, frames = 30) {
  if (!('requestVideoFrameCallback' in HTMLVideoElement.prototype)) return null;
  const times = [];
  const was = video.currentTime;
  await new Promise((resolve) => {
    const timer = setTimeout(resolve, 4000);
    const step = (_now, meta) => {
      times.push(meta.mediaTime);
      if (times.length >= frames || video.ended) { clearTimeout(timer); resolve(); } else video.requestVideoFrameCallback(step);
    };
    video.requestVideoFrameCallback(step);
    video.currentTime = 0;
    video.play().catch(() => { clearTimeout(timer); resolve(); });
  });
  video.pause();
  try { video.currentTime = was; } catch (_) { /* not seekable yet */ }
  return fpsFromTimes(times);
}

/** The rate behind a list of frame times. A frame the player skipped makes one step twice as long: the usual step
    is the median, and the rate is the number of usual steps in the whole span over that span. */
export function fpsFromTimes(times) {
  const t = [...new Set(times)].sort((a, b) => a - b);
  if (t.length < 6) return null;
  const steps = t.slice(1).map((v, i) => v - t[i]).sort((a, b) => a - b);
  const usual = steps[Math.floor(steps.length / 2)];
  if (!(usual > 0)) return null;
  const span = t[t.length - 1] - t[0];
  const fps = Math.round(span / usual) / span;
  const near = COMMON.reduce((a, b) => (Math.abs(b - fps) < Math.abs(a - fps) ? b : a));
  return Math.abs(near - fps) / near < 0.004 ? near : Math.round(fps * 1000) / 1000;
}
