"""Refines a clip avatar's GNM tracking against the clip itself.

    .venv-gnm/Scripts/python tools/refine_track.py avatars/<id>

GNM Prediction gives the head of every frame: one identity, an expression and a pose per frame, and a camera.
Seen over the clip that mesh is right on average and trembles a pixel or two from frame to frame (more on the
jaw and around the mouth). This step takes the tremble out, in three moves:

  1 Lock (tools/platelock.py): every vertex the camera sees keeps the tracker's slow motion and takes its fast
    motion from the optical flow of the clip. Result: where each vertex should be on every frame, in pixels.
  2 Pose: the head's rotation and position of each frame are refitted to those pixels (a small rigid
    correction), so the head's own motion curve is clean, not only the picture.
  3 What is left, vertex by vertex, is kept as a small 3D offset in the head's space, at the vertex's own depth
    (the image says nothing about depth, so depth stays GNM's).

Nothing GNM fitted is overwritten: identity, expression, eyes and the original cameras stay in the avatar. The
result is one file beside them, avatars/<id>/refine.npz, which the Studio's exports and overlay add on top:
    Rm [F,3,3], T [F,3]   the refined pose (camera space, as in the take)
    offset [F,V,3] f16    head-space metres to add to each vertex of frame f
    px [F,V,2] i16        the same correction seen on the frame, in 1/64 px of the fitted frame (for the overlay)
Deleting the file undoes the step.

Prints "passo i de n" as it goes and ends with one line "resultado {json}".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "server"))
import exporter  # noqa: E402
import platelock  # noqa: E402
from geometry import vertex_normals  # noqa: E402
from gnmw import GNMHead, rodrigues  # noqa: E402


def posed(track, f):
    """Frame f in the camera's space, and on the fitted frame (pixels)."""
    X = exporter.frame_vertices(track, f).astype(np.float64) @ track["Rm"][f].T + track["T"][f]
    return X, pixels(X, track, f)


def pixels(X, track, f):
    z = np.maximum(X[:, 2], 1e-6)
    return np.stack([track["fx"][f] * X[:, 0] / z + track["cx"][f], track["fy"][f] * X[:, 1] / z + track["cy"][f]], 1)


def refit_pose(X, q, w, fx, fy, cx, cy, rounds=3):
    """The small rigid motion (A, b about the centre c of the seen vertices) that best brings X onto the pixels q:
    X' = A (X - c) + c + b. Depth and the turns out of the image plane are barely visible in a pixel or two of
    correction, so the solve is damped: what the pixels do not ask for stays where GNM put it."""
    c = X[w].mean(0)
    A, b = np.eye(3), np.zeros(3)
    Y = X.copy()
    for _ in range(rounds):
        P = Y[w]; D = P - c; Z = P[:, 2]
        r = np.concatenate([q[w, 0] - (fx * P[:, 0] / Z + cx), q[w, 1] - (fy * P[:, 1] / Z + cy)])
        ju = np.stack([fx / Z, np.zeros_like(Z), -fx * P[:, 0] / Z ** 2], 1)     # d pixel_x / d point
        jv = np.stack([np.zeros_like(Z), fy / Z, -fy * P[:, 1] / Z ** 2], 1)
        cols = []
        for k in range(3):                                               # a turn about axis k moves the point by e_k x D
            e = np.zeros(3); e[k] = 1.0
            dX = np.cross(e, D)
            cols.append(np.concatenate([(ju * dX).sum(1), (jv * dX).sum(1)]))
        for k in range(3):                                               # a shift along axis k
            cols.append(np.concatenate([ju[:, k], jv[:, k]]))
        J = np.stack(cols, 1)
        scale = np.linalg.norm(J, axis=0).clip(1e-9)
        Jn = J / scale
        p = np.linalg.solve(Jn.T @ Jn + 0.01 * np.eye(6), Jn.T @ r) / scale    # columns have length 1: weak directions are damped
        dR = rodrigues(p[:3])
        Y = (Y - c) @ dR.T + c + p[3:]
        A, b = dR @ A, dR @ b + p[3:]
    return A, b, c, Y


def frame_map(n, take_fps, n_video, video_fps):
    """The clip's frame for each frame of the take: the one on screen at that time."""
    return [min(n_video - 1, max(0, int(round(f / take_fps * video_fps)))) for f in range(n)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("avatar")
    ap.add_argument("--out", default=None)
    ap.add_argument("--hold", type=float, default=0.35, help="seconds: slower motion stays the tracker's, faster comes from the image")
    a = ap.parse_args()
    avatar = Path(a.avatar)
    g = GNMHead(ROOT / "models" / "gnm_head_web.bin")
    track = exporter.load_track(g, avatar, refined=False)
    clips = sorted(avatar.glob("clip.*"))
    if not clips:
        print("este avatar não guardou o clipe: sem a imagem não há como refinar", flush=True)
        return 2
    n, V = track["frames"], len(track["rest"])
    cap = cv2.VideoCapture(str(clips[0]))
    n_video, v_fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or track["fps"]
    VW, VH = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    k = np.array([VW / track["width"], VH / track["height"]])           # fitted-frame pixels -> the clip's pixels
    base = frame_map(n, track["fps"], n_video, v_fps)
    state = dict(cap=cap, pos=-1, frame=None, shift=0)

    def plate_at(f):
        want = min(n_video - 1, max(0, base[f] + state["shift"]))
        if want < state["pos"]:
            state["cap"].release(); state.update(cap=cv2.VideoCapture(str(clips[0])), pos=-1, frame=None)
        while state["pos"] < want:
            ok, got = state["cap"].read()
            state["pos"] += 1
            if ok:
                state["frame"] = cv2.cvtColor(got, cv2.COLOR_BGR2GRAY)
        return state["frame"]

    total = 4 * n
    done = [0]

    def tick():
        done[0] += 1
        print(f"passo {min(done[0], total)} de {total}", flush=True)

    skin = g.component_id == 0
    PX = np.zeros((n, V, 2), np.float32); VIS = np.zeros((n, V), bool)
    for f in range(n):
        X, px = posed(track, f)
        nrm = vertex_normals(X, g.triangles)
        cos = (nrm * -X).sum(1) / (np.linalg.norm(nrm, axis=1) * np.linalg.norm(X, axis=1)).clip(1e-9)
        PX[f] = px * k
        VIS[f] = skin & (cos > 0.35) & (PX[f, :, 0] > 2) & (PX[f, :, 0] < VW - 3) & (PX[f, :, 1] > 2) & (PX[f, :, 1] < VH - 3)
        tick()
    if VIS.sum(1).min() < 50 and VIS.sum(1).max() < 50:
        print("a malha não aparece no quadro: nada a refinar", flush=True)
        return 2

    # Is the stored clip in step with the track? A clip sampled by time can sit one frame off the frames that
    # were fitted; locked to the wrong frame, the mesh would take the motion of its neighbour. The right
    # pairing is the one where mesh and image move together.
    pairs = [int(f) for f in np.unique(np.linspace(0, n - 2, min(n - 1, 25)).astype(int))] if n > 2 else []
    scores = {}
    for shift in (0, -1, 1):
        state["shift"] = shift
        vals = []
        for f in pairs:
            idx = np.array([f, f + 1])
            vals.append(platelock.tremble([PX[idx]], VIS[idx], lambda j, idx=idx: plate_at(int(idx[j])))[0])
        scores[shift] = float(np.median(vals)) if vals else 0.0
    best = min(scores, key=scores.get)
    state["shift"] = best if best and scores[best] < 0.8 * scores[0] else 0
    if state["shift"]:
        print(f"clipe e tracking estavam {abs(state['shift'])} quadro fora de passo ({'clipe adiantado' if state['shift'] > 0 else 'clipe atrasado'}): "
              f"refino feito com o quadro certo", flush=True)

    Q, _ = platelock.lock(PX, VIS, plate_at, track["fps"], hold=a.hold, log=lambda *_: None, tick=tick)
    before, after = platelock.tremble([PX, Q], VIS, plate_at, tick)

    Rm = np.zeros((n, 3, 3)); T = np.zeros((n, 3))
    offset = np.zeros((n, V, 3), np.float16); px16 = np.zeros((n, V, 2), np.int16)
    turn, shift_mm, left = [], [], []
    for f in range(n):
        X, _ = posed(track, f)
        q = Q[f].astype(np.float64) / k                                  # back to the fitted frame's pixels
        fx, fy, cx, cy = track["fx"][f], track["fy"][f], track["cx"][f], track["cy"][f]
        w = VIS[f]
        if w.sum() >= 50:
            A, b, c, Y = refit_pose(X, q, w, fx, fy, cx, cy)
        else:
            A, b, c, Y = np.eye(3), np.zeros(3), np.zeros(3), X
        Rm[f] = A @ track["Rm"][f]
        T[f] = A @ (track["T"][f] - c) + c + b
        Z = np.maximum(Y[:, 2], 1e-6)
        r = q - np.stack([fx * Y[:, 0] / Z + cx, fy * Y[:, 1] / Z + cy], 1)          # what the pose alone does not explain
        dX = np.stack([r[:, 0] * Z / fx, r[:, 1] * Z / fy, np.zeros(V)], 1)          # at the vertex's own depth
        offset[f] = (dX @ Rm[f]).astype(np.float16)
        px16[f] = np.clip(np.round(r * 64), -32767, 32767).astype(np.int16)
        turn.append(float(np.degrees(np.arccos(np.clip((np.trace(A) - 1) / 2, -1, 1)))))
        shift_mm.append(float(np.linalg.norm(b) * 1000))
        left.append(float(np.median(np.linalg.norm(r[w], axis=1))) if w.any() else 0.0)
        tick()

    # what was written, read back: the refined pose plus the offsets must land on the locked pixels
    worst = 0.0
    for f in np.unique(np.linspace(0, n - 1, min(n, 9)).astype(int)):
        v = exporter.frame_vertices(track, f).astype(np.float64) + offset[f].astype(np.float64)
        got = pixels(v @ Rm[f].T + T[f], dict(track, Rm=Rm, T=T), f)
        worst = max(worst, float(np.abs(got - Q[f] / k)[VIS[f]].max()) if VIS[f].any() else 0.0)

    stats = dict(frames=n, vertices=V, clip=clips[0].name, clip_size=[VW, VH], fitted_size=[track["width"], track["height"]],
                 tremble_before_px=round(before, 3), tremble_after_px=round(after, 3), frame_shift=int(state["shift"]),
                 pose_turn_deg=round(float(np.median(turn)), 4), pose_shift_mm=round(float(np.median(shift_mm)), 3),
                 beyond_pose_px=round(float(np.median(left)), 3), moved_px=round(float(np.median(np.linalg.norm(Q - PX, axis=2)[VIS])), 3),
                 check_px=round(worst, 4), hold_s=a.hold)
    out = Path(a.out) if a.out else avatar / "refine.npz"
    np.savez_compressed(out, Rm=Rm, T=T, offset=offset, px=px16, stats=json.dumps(stats))
    print("resultado " + json.dumps(stats), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
