"""Turn a tracked hand into numbers for the classifier.

Two steps:
    hand_features()   63 normalized coordinates; what collect.py stores in the CSV
    model_features()  25 finger-bend numbers computed from those; what the model sees

Shared by data collection, training and the live app. They must all compute
features *identically*, or the model sees different numbers live than it was
trained on. Storing the raw coordinates means the model's features can be
redesigned later without re-recording.
"""

from __future__ import annotations

import numpy as np

from gesture.tracking import MIDDLE_MCP, WRIST, Hand

# Gesture labels, in number-key order (key 0 = "none", key 1 = "point", ...).
LABELS = ["none", "point", "pinch", "two_fingers", "fist", "open_palm"]

NUM_FEATURES = 21 * 3


def hand_features(hand: Hand) -> np.ndarray:
    """63 numbers describing the hand's *shape*, independent of where it is.

    Uses MediaPipe's 3D world landmarks (meters) rather than image coords:
    in the flat image a tilted hand looks squashed (foreshortening), so the
    same gesture at different angles would give very different numbers.

    1. Subtract the wrist: every point is measured from the wrist, so the
       hand's position in the frame doesn't matter.
    2. Divide by hand size (wrist -> middle knuckle): big/small hands and
       MediaPipe's depth-estimate scale don't matter.
    3. Mirror left hands (flip x) so they look like right hands. A model
       trained on one hand then works on either.
    """
    pts = hand.world - hand.world[WRIST]
    size = np.linalg.norm(pts[MIDDLE_MCP])
    pts = pts / max(size, 1e-6)
    if hand.handedness == "Left":
        pts[:, 0] = -pts[:, 0]
    return pts.flatten().astype(np.float32)


# Landmark chains per finger: (base, joint, joint, tip). The wrist (0) is the
# first point of every chain.
FINGER_CHAINS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
FINGERTIPS = [4, 8, 12, 16, 20]

NUM_MODEL_FEATURES = 15 + 5 + 4 + 1


def model_features(coords: np.ndarray) -> np.ndarray:
    """What the classifier actually sees: 25 numbers about finger *bends*,
    computed from the 63 stored coordinates (hand_features output).

    Raw coordinates change whenever the hand rotates, even if the gesture
    doesn't, so the model learned "your hand at the angles you recorded".
    These describe the hand from its own point of view instead, so they stay
    the same however the hand is turned. On the other-day test this took
    accuracy from 85% to 100%.

      15  how bent each joint is: 3 per finger, as the cosine of the angle
          (-1 = straight, toward +1 = folded)
       5  how far each fingertip reaches from the wrist (curled = short)
       4  gaps between neighboring fingertips (e.g. point vs two fingers)
       1  thumb tip to index tip (pinch)

    Coordinates are already wrist-relative and scaled by hand size, so all
    of these are independent of position, distance and rotation.
    """
    pts = coords.reshape(21, 3)
    feats = []
    for chain in FINGER_CHAINS:
        joints = (0,) + chain
        for a, b, c in zip(joints, joints[1:], joints[2:]):
            u, v = pts[a] - pts[b], pts[c] - pts[b]
            feats.append(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
    feats += [np.linalg.norm(pts[t]) for t in FINGERTIPS]
    feats += [np.linalg.norm(pts[a] - pts[b]) for a, b in zip(FINGERTIPS, FINGERTIPS[1:])]
    feats.append(np.linalg.norm(pts[4] - pts[8]))
    return np.asarray(feats, dtype=np.float32)


def palm_shape(coords: np.ndarray) -> tuple[float, float, float]:
    """Measure a flat, closed palm directly (no model), from hand_features output.

    Returns (bend, gap, facing):
      bend    the most-bent joint of the 4 fingers (thumb ignored), as a
              cosine: -1 = every finger perfectly straight
      gap     widest gap between neighboring fingertips, in hand sizes
              (fingers touching ~0.25, spread ~0.4+)
      facing  how squarely the palm faces the camera: 1 = straight at it,
              0 = edge-on, negative = back of the hand
    """
    pts = coords.reshape(21, 3)
    bend = -1.0
    for chain in FINGER_CHAINS[1:]:
        joints = (0,) + chain
        for a, b, c in zip(joints, joints[1:], joints[2:]):
            u, v = pts[a] - pts[b], pts[c] - pts[b]
            bend = max(bend, float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)))
    gap = max(float(np.linalg.norm(pts[a] - pts[b])) for a, b in zip(FINGERTIPS[1:], FINGERTIPS[2:]))
    # Palm normal = cross product of wrist->index knuckle and wrist->pinky knuckle
    # (the wrist is the origin here). Its z part says which way the palm points.
    normal = np.cross(pts[5], pts[17])
    facing = float(normal[2] / (np.linalg.norm(normal) + 1e-9))
    return bend, gap, facing
