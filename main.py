"""Phase 5: gesture-driven control using the trained model and config.yaml.

Default mapping (edit config.yaml to change it):
    point/none   mouse mode: cursor follows your hand, thumb-index pinch clicks
                 (hold and move to drag), same feel as app_mouse.py
    two_fingers  scroll: hold your hand above/below where you started (joystick)
    fist         toggle control on/off (currently disabled in config.yaml)
    open_palm    play/pause media; flat hand, fingers together, palm to camera
    swipe L/R    switch desktops

Keys (camera window focused):
    c       toggle control on/off (same as a fist)
    q/Esc   quit

Tune camera/mouse behavior by editing the settings below.
"""

from __future__ import annotations

import sys
import time
from collections import deque

import cv2

from gesture.actions import (Cooldowns, GestureStabilizer, Keyboard, SwipeDetector,
                             load_config)
from gesture.camera import open_camera
from gesture.classifier import GestureClassifier
from gesture.drawing import draw_hand, draw_text, to_pixels
from gesture.features import hand_features, palm_shape
from gesture.fps import FPSCounter
from gesture.mouse import (MouseDriver, PinchDetector, ScreenMapper, Smoother, get_screen_size,
                           has_accessibility_permission)
from gesture.tracking import INDEX_MCP, INDEX_TIP, THUMB_TIP, WRIST, HandTracker

WINDOW = "Gesture Control (c = toggle, q = quit)"
ON_COLOR = (0, 220, 0)
OFF_COLOR = (0, 0, 255)

# --- Settings ---
CAMERA_INDEX = 0
CONTROL_HAND = "Right"   # "Right" or "Left": which hand controls the computer
REGION = 0.75            # fraction of the camera frame mapped to the full screen (box size)
SMOOTHING_ALPHA = 0.3    # lower = steadier but laggier, higher = snappier but jittery
POINTER = INDEX_MCP      # landmark that steers the cursor (knuckle stays put when pinching)
DRAG_SLOP_PX = 40        # screen px to move while pinched before a click becomes a drag
PINCH_CLOSE = 0.3        # pinch registers below this ratio (same as app_mouse.py)
PINCH_OPEN = 0.42        # pinch releases above this ratio
# open_palm only counts as a flat hand, fingers together, palm toward the camera.
# Measured from the fingers (not the model); live values are shown on screen.
PALM_MAX_BEND = -0.8     # every finger joint at least this straight (-1 = perfectly straight)
PALM_MAX_GAP = 0.33      # fingertips at most this far apart (touching ~0.25, spread ~0.4+)
PALM_MIN_FACING = 0.5    # palm faces the camera at least this much (1 = head-on)


class GestureController:
    """Decides, each frame, what the stable gesture should do.

    Continuous actions (cursor, click/drag, scroll) run every frame while the
    gesture is held. One-shot actions (toggle, key) fire once per hold, and
    only once the hand has been still for `still_time`. That's what keeps an
    open palm at the start of a swipe from also pausing your music.
    """

    def __init__(self, cfg: dict, screen_w: int, screen_h: int) -> None:
        self.cfg = cfg
        t = cfg["timing"]
        self.stabilizer = GestureStabilizer(t["hold_frames"])
        self.pinch = PinchDetector(PINCH_CLOSE, PINCH_OPEN)
        sw = cfg["swipes"]
        self.swipes = SwipeDetector(sw["min_speed"], sw["min_distance"])
        self.cooldowns = Cooldowns()
        self.keyboard = Keyboard()
        self.mapper = ScreenMapper(screen_w, screen_h, REGION)
        self.smoother = Smoother(SMOOTHING_ALPHA)
        self.mouse = MouseDriver(DRAG_SLOP_PX)
        self.active = False       # start OFF so nothing happens the moment the app opens
        self.last_event = ""      # shown on screen: the last one-shot action that fired
        self._armed = False       # a one-shot gesture is held and hasn't fired yet
        self._still_since: float | None = None
        self._block_until = 0.0     # one-shot actions blocked until this time (after a swipe)
        self.scroll_anchor: float | None = None  # hand height where scrolling started
        self._scroll_t = 0.0
        self._scroll_carry = 0.0
        self.palm = (0.0, 0.0, 0.0)   # latest palm_shape() reading, shown on screen
        self._recent_modes: deque[str] = deque(maxlen=8)  # unstabilized, for swipes

    def set_active(self, active: bool) -> None:
        self.active = active
        if not active:
            self.mouse.release()  # never leave the button held when control turns off
        self.smoother.reset()
        self.last_event = "control ON" if active else "control OFF"

    def hand_lost(self) -> None:
        """Reset everything so a returning hand starts fresh."""
        self.mouse.release()
        self.stabilizer.reset()
        self.pinch.reset()
        self.swipes.reset()
        self.smoother.reset()
        self._armed, self._still_since, self.scroll_anchor = False, None, None
        self._recent_modes.clear()

    def flat_palm(self, hand) -> bool:
        """Flat hand, fingers together, palm toward the camera (measured, not guessed)."""
        self.palm = palm_shape(hand_features(hand))
        bend, gap, facing = self.palm
        return bend <= PALM_MAX_BEND and gap <= PALM_MAX_GAP and facing >= PALM_MIN_FACING

    def mode_for(self, label: str, confidence: float) -> str:
        """Raw prediction -> mode. Unsure predictions count as "none", and every
        gesture whose action is "pointer" (point, pinch, none) is one mode, so
        flicker between them changes nothing."""
        gestures = self.cfg["gestures"]
        if confidence < gestures.get(label, {}).get("min_confidence", 1.0):
            label = "none"
        return "pointer" if gestures.get(label, {}).get("action") == "pointer" else label

    def update(self, hand, label: str, confidence: float, aspect: float) -> str:
        """Run one frame. Returns the stable mode ("pointer", "two_fingers", ...)."""
        now = time.monotonic()
        # open_palm comes from the finger measurements alone: a flat, closed
        # palm is open_palm whatever the model says, and the model's open_palm
        # (fingers spread, which is close to scroll) counts as a relaxed hand.
        if self.flat_palm(hand):
            label, confidence = "open_palm", 1.0
        elif label == "open_palm":
            label = "none"
        raw_mode = self.mode_for(label, confidence)
        self._recent_modes.append(raw_mode)
        mode = self.stabilizer.update(raw_mode)
        spec = {"action": "pointer"} if mode == "pointer" else self.cfg["gestures"].get(mode, {"action": "none"})
        action = spec["action"]

        if self.stabilizer.changed:
            self._armed = True
            self.scroll_anchor, self._scroll_carry = None, 0.0
            self.pinch.reset()
        # Measured every frame (also while OFF, so the on-screen line still works).
        pinched = self.pinch.update(hand, aspect) if action == "pointer" else False
        if action != "pointer":
            self.mouse.set_pressed(False)  # left mouse mode: never leave the button held

        swipe = self.swipes.update(now, float(hand.landmarks[WRIST, 0]))
        self._update_stillness(now)

        # One-shot actions. toggle_control works even while OFF, since that's
        # how you turn control back on.
        if (self._armed and action in ("toggle_control", "key")
                and self._still_for(now) >= self.cfg["timing"]["still_time"]):
            self._armed = False
            # Right after a swipe, the hand coming to rest isn't a new command.
            if now >= self._block_until and (action == "toggle_control" or self.active) and \
                    self.cooldowns.ready(mode, spec.get("cooldown", 1.0)):
                self._run_one_shot(mode, spec)

        if not self.active:
            return mode

        # Continuous actions.
        if action == "pointer":
            # Exactly app_mouse.py: the cursor always follows the knuckle, and
            # the geometric pinch (not the model) presses the button.
            px, py = hand.landmarks[POINTER, :2]
            self.mouse.move(*self.smoother.update(self.mapper.to_screen(px, py)))
            self.mouse.set_pressed(pinched)
        elif action == "scroll":
            self._scroll(float(hand.landmarks[POINTER, 1]), now)

        # Swipes, only during gestures that don't already use hand movement.
        # A quick swipe can finish before the stable mode catches up (it needs
        # hold_frames), so also accept it if most recent raw predictions were
        # an allowed gesture.
        sw = self.cfg["swipes"]
        recent_ok = sum(m in sw["allowed_during"] for m in self._recent_modes) * 2 >= len(self._recent_modes)
        if swipe and sw["enabled"] and (mode in sw["allowed_during"] or recent_ok) \
                and self.cooldowns.ready("swipe", sw["cooldown"]):
            # A fast swipe can finish before the model settles on "open_palm";
            # block one-shots for a moment so the palm resting afterwards
            # doesn't also fire play/pause.
            self._armed = False
            self._block_until = now + sw["cooldown"]
            self._run_one_shot(swipe, sw[swipe])
        return mode

    def _update_stillness(self, now: float) -> None:
        if self.swipes.speed < self.cfg["timing"]["still_speed"]:
            if self._still_since is None:
                self._still_since = now
        else:
            self._still_since = None

    def _still_for(self, now: float) -> float:
        return 0.0 if self._still_since is None else now - self._still_since

    def _scroll(self, y: float, now: float) -> None:
        """Joystick-style scrolling: the hand's height when scrolling starts is
        the neutral point. Hold your hand above or below it to keep scrolling,
        and further away scrolls faster. Back to neutral stops.

        (Before, scrolling followed hand *movement*, so a long scroll needed a
        long movement and ran your hand out of the frame.)

        Whole scroll steps only, so the fraction is carried to the next frame;
        otherwise slow speeds would never scroll at all.
        """
        t = self.cfg["timing"]
        if self.scroll_anchor is None:
            self.scroll_anchor, self._scroll_t, self._scroll_carry = y, now, 0.0
            return
        dt = min(now - self._scroll_t, 0.1)  # a slow frame shouldn't cause a big jump
        self._scroll_t = now
        offset = y - self.scroll_anchor
        beyond = abs(offset) - t["scroll_deadzone"]
        if beyond <= 0:
            self._scroll_carry = 0.0
            return
        self._scroll_carry += (1 if offset > 0 else -1) * beyond * t["scroll_speed"] * dt
        steps = int(self._scroll_carry)
        if steps:
            self.mouse.scroll(steps)
            self._scroll_carry -= steps

    def _run_one_shot(self, name: str, spec: dict) -> None:
        if spec["action"] == "toggle_control":
            self.set_active(not self.active)
        elif spec["action"] == "key":
            self.keyboard.tap(spec["keys"])
            self.last_event = name


def main() -> int:
    try:
        cfg = load_config()
        classifier = GestureClassifier()
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    try:
        cap = open_camera(CAMERA_INDEX)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1

    if not has_accessibility_permission():
        print("\n*** macOS is blocking mouse/keyboard control. ***\n"
              "Give the app you ran this from (Terminal, PyCharm, VS Code...) Accessibility permission:\n"
              "System Settings > Privacy & Security > Accessibility, turn it on, then quit and reopen that app.\n",
              file=sys.stderr)
    screen_w, screen_h = get_screen_size()
    controller = GestureController(cfg, screen_w, screen_h)
    fps = FPSCounter()

    cv2.namedWindow(WINDOW)
    try:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)  # keep it clickable for 'c'
    except cv2.error:
        pass

    print(f"Model: {classifier.info['model_type']} trained {classifier.info['trained_at']}. "
          f"Make a fist (or press 'c') to turn control on.")
    try:
        with HandTracker(max_hands=2) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Failed to read frame from camera.", file=sys.stderr)
                    return 1
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                hands = tracker.process(frame)
                hand = next((hd for hd in hands if hd.handedness == CONTROL_HAND), None)
                for hd in hands:
                    draw_hand(frame, hd)
                    wx, wy = to_pixels(hd, frame)[0]
                    draw_text(frame, hd.handedness, (wx - 30, wy + 30))

                x0, y0, x1, y1 = controller.mapper.box()
                cv2.rectangle(frame, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)),
                              ON_COLOR if controller.active else OFF_COLOR, 2)

                if hand is None:
                    controller.hand_lost()
                    draw_text(frame, f"show your {CONTROL_HAND.lower()} hand", (10, 90), scale=0.6)
                else:
                    label, conf = classifier.predict(hand)
                    mode = controller.update(hand, label, conf, w / h)
                    # Basic readout for testing; Phase 6 turns this into a proper overlay.
                    draw_text(frame, f"mode: {mode}   (raw: {label} {conf:.2f})", (10, 90), scale=0.6)
                    if mode == "pointer":  # same thumb-index line as app_mouse.py
                        pts = to_pixels(hand, frame)
                        color = (0, 255, 255) if controller.pinch.pinched else (200, 200, 200)
                        cv2.line(frame, tuple(pts[THUMB_TIP]), tuple(pts[INDEX_TIP]), color, 3, cv2.LINE_AA)
                    if controller.scroll_anchor is not None:
                        # Scroll neutral zone: hand inside the band = no scroll.
                        dz = cfg["timing"]["scroll_deadzone"]
                        top = int((controller.scroll_anchor - dz) * h)
                        bottom = int((controller.scroll_anchor + dz) * h)
                        cv2.rectangle(frame, (0, top), (w, bottom), (255, 200, 0), 2)
                    bend, gap, facing = controller.palm
                    draw_text(frame, f"palm: bend {bend:.2f} (<= {PALM_MAX_BEND})  gap {gap:.2f} (<= {PALM_MAX_GAP})"
                              f"  facing {facing:.2f} (>= {PALM_MIN_FACING})", (10, h - 15), scale=0.5)

                status = "CONTROL ON" if controller.active else "CONTROL OFF (fist or c)"
                draw_text(frame, status, (10, 60), color=ON_COLOR if controller.active else OFF_COLOR)
                draw_text(frame, f"FPS: {fps.tick():.1f}", (10, 30))
                if controller.last_event:
                    draw_text(frame, f"last: {controller.last_event}", (10, 120), scale=0.6)
                cv2.imshow(WINDOW, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    controller.set_active(not controller.active)
    finally:
        controller.mouse.release()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:  # Ctrl+C in the terminal: exit quietly (cleanup already ran in finally)
        sys.exit(0)
