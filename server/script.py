"""Expression script: the 20 expressions of the data-capture plan as one 10 s GNM take.

Each pose is built from the class means of GNM's semantic expression sampler, masked with the
model's own regional split (left eye / right eye / lower face), plus a few solved controls where
the sampler has no class. Because the regions are independent in the model, an upper-face
expression and a lower-face one share a slot: 20 expressions fit in 11 slots.

    240 frames at 24 fps: 5 neutral | 11 x (6 rise, 9 hold, 6 fall) | 4 neutral

Between slots the weight dips to about 5 %, so the face comes back close to neutral each time. The
take carries raw expression coefficients on a neutral base and plays on any avatar. Rendered as
the bare mesh it is the motion reference handed to the video model that generates the data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gnmw import GNMHead
from sampler import Samplers

L, R, M = "left_eye_region", "right_eye_region", "lower_face_region"
EYES, ALL = (L, R), (L, R, M)
FPS, LEAD, RISE, HOLD, FALL, TAIL = 24, 5, 6, 9, 6, 4          # in frames
SLOT = RISE + HOLD + FALL

# The 20 expressions. ("class", sampler label, gain, regions) or ("ctl", control, gain)
EXPRESSIONS = {
    1: ("Sobrancelhas para cima", [("class", "surprise", 2.6, EYES)]),
    2: ("Sobrancelhas franzidas", [("class", "disgust", 2.0, EYES), ("ctl", "browDownL", 1.0), ("ctl", "browDownR", 1.0),
                                   ("ctl", "browKnitL", 1.0), ("ctl", "browKnitR", 1.0)]),
    3: ("Olhos apertados com força", [("class", "compress_face", 1.2, EYES)]),
    4: ("Olhos arregalados", [("ctl", "eyeWideL", 1.5), ("ctl", "eyeWideR", 1.5), ("class", "surprise", 0.8, EYES)]),
    5: ("Olhos fechados relaxados", [("class", "wink_left", 1.5, (L,)), ("class", "wink_right", 1.5, (R,))]),
    6: ("Piscar só o olho esquerdo", [("class", "wink_left", 1.5, (L,))]),
    7: ("Piscar só o olho direito", [("class", "wink_right", 1.5, (R,))]),
    8: ("Só a sobrancelha esquerda para cima", [("class", "surprise", 2.6, (L,))]),
    9: ("Só a sobrancelha direita para cima", [("class", "surprise", 2.6, (R,))]),
    10: ("Nariz enrugado", [("class", "snarl", 1.7, ALL)]),
    11: ("Sorriso fechado", [("ctl", "smileL", 0.8), ("ctl", "smileR", 0.8)]),
    12: ("Sorriso largo com dentes", [("class", "smile_wide", 1.6, (M,))]),
    13: ("Cantos da boca para baixo", [("class", "corners_down", 2.0, (M,))]),
    14: ("Bico", [("class", "pucker", 1.8, (M,))]),
    15: ("Lábios pressionados para dentro", [("class", "lips_roll_in", 1.3, (M,))]),
    16: ("Boca aberta relaxada", [("class", "stretch_face", 1.0, (M,))]),
    17: ("Grito", [("class", "stretch_face", 1.5, (M,))]),
    18: ("Funil", [("class", "funneler", 1.7, (M,))]),
    19: ("Bochechas infladas", [("class", "blow", 1.4, (M,))]),
    20: ("Gargalhada", [("class", "smile_wide", 1.3, ALL), ("class", "stretch_face", 0.7, (M,)), ("class", "squint", 0.8, EYES)]),
}
# Which expressions share each slot: one for the eye regions, one for the lower face.
SLOTS = [(1, 16), (2, 13), (3, 17), (4, 18), (5, 11), (6, 14), (7, 15), (8, 19), (9, 12), (10,), (20,)]


def pose(g: GNMHead, samplers: Samplers, controls: dict, parts) -> np.ndarray:
    null = samplers.expression_mean(None)
    e = np.zeros(g.expression_dim)
    for part in parts:
        if part[0] == "class":
            _, label, gain, regions = part
            d = (samplers.expression_mean(samplers.expression_labels.index(label)) - null) * gain
            for r in regions:
                a, n = g.regions[r]
                e[a:a + n] += d[a:a + n]
        else:
            _, name, gain = part
            c = controls[name]
            e[np.asarray(c["index"], int)] += np.asarray(c["value"], float) * gain
    return e


def envelope(frame: int) -> tuple[int, float]:
    """(slot index, weight 0..1) at a frame of the take."""
    x = frame - LEAD
    if x < 0:
        return 0, 0.0
    i, u = divmod(x, SLOT)
    if u < RISE:
        w = (u + 1) / (RISE + 1)
    elif u < RISE + HOLD:
        w = 1.0
    else:
        w = 1.0 - (u - RISE - HOLD + 1) / (FALL + 1)
    return i, w * w * (3 - 2 * w)


def build_take(g: GNMHead, samplers: Samplers, controls: dict) -> dict:
    poses = [sum(pose(g, samplers, controls, EXPRESSIONS[k][1]) for k in slot) for slot in SLOTS]
    active = np.nonzero(np.abs(np.stack(poses)).max(0) > 1e-6)[0]
    total = LEAD + len(SLOTS) * SLOT + TAIL
    frames = []
    for f in range(total):
        i, w = envelope(f)
        e = poses[i][active] * w if i < len(poses) else np.zeros(len(active))
        frames.append({"e": [round(float(x), 4) for x in e]})
    t = lambda fr: round(fr / FPS, 3)
    return {"name": "Roteiro de expressões", "fps": FPS, "active": active.tolist(), "frames": frames, "neutralBase": True,
            "script": {"seconds": t(total), "slots": [
                {"expressions": [{"number": k, "name": EXPRESSIONS[k][0]} for k in slot],
                 "start": t(LEAD + j * SLOT), "hold": [t(LEAD + j * SLOT + RISE), t(LEAD + j * SLOT + RISE + HOLD)],
                 "end": t(LEAD + (j + 1) * SLOT)} for j, slot in enumerate(SLOTS)]}}


def load_controls(models: Path) -> dict:
    return json.loads((Path(models) / "gnm_semantics.json").read_text())["controls"]
