"""Turning noisy per-frame predictions into deliberate actions.

The classifier answers every frame, and a single frame can be wrong. These
pieces make sure an action happens only when you clearly mean it:

    GestureStabilizer  a gesture must be seen N frames in a row to count
    SwipeDetector      fast left/right wrist sweeps
    Cooldowns          minimum time between repeats of an action
    Keyboard           presses keys/shortcuts named in config.yaml
    load_config        reads and checks config.yaml
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import yaml
from pynput.keyboard import Controller as KeyController
from pynput.keyboard import Key

from gesture.features import LABELS

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

CONTINUOUS_ACTIONS = {"none", "pointer", "scroll"}
ONE_SHOT_ACTIONS = {"toggle_control", "key"}


class GestureStabilizer:
    """Debounces predictions: the stable value changes only after the same
    value has been seen `hold_frames` frames in a row.

    The app feeds it *modes* rather than raw gestures (point, pinch and none
    all count as "pointer"), so flicker between those doesn't change anything.
    """

    def __init__(self, hold_frames: int) -> None:
        self.hold_frames = hold_frames
        self.reset()

    def update(self, label: str) -> str:
        if label == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = label, 1
        self.changed = self._count >= self.hold_frames and label != self.stable
        if self.changed:
            self.stable = label
        return self.stable

    def reset(self) -> None:
        self.stable = "none"
        self.changed = False
        self._candidate: str | None = None
        self._count = 0


class SwipeDetector:
    """Detects fast horizontal wrist movement over a short time window.

    Keeps the last `window_s` seconds of wrist x positions (as fractions of
    the frame width). A swipe = the wrist moved at least `min_distance`
    across that window, at `min_speed` or faster. Also exposes `speed` so
    the app can tell when the hand is still.
    """

    def __init__(self, min_speed: float, min_distance: float, window_s: float = 0.3) -> None:
        self.min_speed, self.min_distance, self.window_s = min_speed, min_distance, window_s
        self._history: deque[tuple[float, float]] = deque()
        self.speed = 0.0

    def update(self, t: float, x: float) -> str | None:
        self._history.append((t, x))
        while t - self._history[0][0] > self.window_s:
            self._history.popleft()
        t0, x0 = self._history[0]
        dt, dx = t - t0, x - x0
        self.speed = abs(dx) / dt if dt > 0 else 0.0
        if dt > 0.05 and abs(dx) >= self.min_distance and self.speed >= self.min_speed:
            self._history.clear()  # one swipe per sweep
            # The frame is mirrored, so +x is to *your* right.
            return "swipe_right" if dx > 0 else "swipe_left"
        return None

    def reset(self) -> None:
        self._history.clear()
        self.speed = 0.0


class Cooldowns:
    """Remembers when each action last fired."""

    def __init__(self) -> None:
        self._last: dict[str, float] = {}

    def ready(self, name: str, cooldown: float) -> bool:
        """True (and starts the cooldown) if `name` hasn't fired in the last `cooldown` seconds."""
        now = time.monotonic()
        if now - self._last.get(name, -1e9) < cooldown:
            return False
        self._last[name] = now
        return True


def parse_key(name: str):
    """'cmd' -> Key.cmd, 'a' -> 'a'. Raises ValueError for unknown names."""
    if hasattr(Key, name):
        return getattr(Key, name)
    if len(name) == 1:
        return name
    raise ValueError(f"Unknown key name {name!r} in config.yaml")


class Keyboard:
    """Presses a shortcut: all keys down in order, then up in reverse (like a person would)."""

    def __init__(self) -> None:
        self._kb = KeyController()

    def tap(self, keys: list) -> None:
        for k in keys:
            self._kb.press(k)
        for k in reversed(keys):
            self._kb.release(k)


def _check_action(where: str, spec: dict, allowed: set[str]) -> None:
    action = spec.get("action")
    if action not in allowed:
        raise ValueError(f"config.yaml {where}: action {action!r} must be one of {sorted(allowed)}")
    if action == "key":
        if not spec.get("keys"):
            raise ValueError(f"config.yaml {where}: 'key' action needs a keys list")
        spec["keys"] = [parse_key(str(k)) for k in spec["keys"]]  # convert once, at load


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Load config.yaml and check it, so mistakes show up at startup with a
    clear message instead of as a crash mid-gesture."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for gesture, spec in cfg["gestures"].items():
        if gesture not in LABELS:
            raise ValueError(f"config.yaml: unknown gesture {gesture!r} (trained gestures: {LABELS})")
        _check_action(f"gestures.{gesture}", spec, CONTINUOUS_ACTIONS | ONE_SHOT_ACTIONS)
        conf = spec.get("min_confidence", cfg["timing"]["min_confidence"])
        if not 0 <= conf <= 1:
            raise ValueError(f"config.yaml gestures.{gesture}: min_confidence must be between 0 and 1")
        spec["min_confidence"] = conf  # fill in the default so the app needn't
    for name in ("swipe_left", "swipe_right"):
        _check_action(f"swipes.{name}", cfg["swipes"][name], ONE_SHOT_ACTIONS | {"none"})
    return cfg
