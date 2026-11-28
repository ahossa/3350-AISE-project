"""Local webcam preview and keyboard controls for consecutive RPS-1 rounds."""

from concurrent.futures import ThreadPoolExecutor
import math
import os
import sys
import time

import cv2
import numpy as np

from rps1_capture import (BurstResult, WEBCAM_BURST_SAMPLES, WEBCAM_BURST_SECONDS,
                          WEBCAM_COUNTDOWN_SECONDS, open_webcam)


WINDOW = "RPS-1 Live"
SHAPE_NAMES = {"R": "Rock", "P": "Paper", "S": "Scissors"}
BACKGROUND = (28, 23, 16)
TEXT = (246, 244, 235)
MUTED = (188, 182, 162)
TEAL = (178, 226, 106)
AMBER = (100, 173, 255)


class LiveSession:
    """Keep timing, visibility and feedback state independent of the camera window."""

    def __init__(self, submit, private=True, record_opponent=None, choose_opening=None, *,
                 countdown=WEBCAM_COUNTDOWN_SECONDS, duration=WEBCAM_BURST_SECONDS,
                 sample_count=WEBCAM_BURST_SAMPLES):
        if countdown < 0 or duration <= 0 or sample_count < 1:
            raise ValueError("Invalid live capture timing.")
        self.submit = submit
        self.private = private
        self.record_opponent = record_opponent
        self.choose_opening = choose_opening
        self.countdown, self.duration, self.sample_count = countdown, duration, sample_count
        self.phase = "ready"
        self.round_number = 0
        self.opening = None
        self.result = None
        self.revealed = False
        self.feedback = None
        self.frames = []
        self.future = None
        self.countdown_end = self.capture_end = self.next_sample = self.last_sample = 0.0

    def handle_key(self, key, now):
        """Return False to close the window."""
        if key in (27, ord("q"), ord("Q")):
            return False
        key = ord(chr(key).lower()) if 65 <= key <= 90 else key
        if key == ord(" ") and self.phase in ("ready", "result"):
            self.round_number += 1
            self.phase = "countdown"
            self.countdown_end = now + self.countdown
            self.opening = self.result = self.feedback = None
            self.revealed = False
            self.frames.clear()
        elif key == ord("o") and self.phase in ("ready", "result") and self.can_show_opening:
            self.opening = self.choose_opening()
            self.phase = "ready"
            self.result = self.feedback = None
            self.revealed = False
        elif self.phase == "result" and self.result.recommendation is not None:
            if key in (10, 13):
                self.revealed = True
            elif key in (ord("1"), ord("2")) and self.can_record:
                side = "LEFT" if key == ord("1") else "RIGHT"
                self.record_opponent(self.result.recommendation, side)
                self.feedback = side
        return True

    @property
    def can_show_opening(self):
        return self.choose_opening is not None and not self.private

    @property
    def can_record(self):
        return self.revealed and self.record_opponent is not None and self.feedback is None

    def advance(self, frame, now):
        if self.phase == "countdown" and now >= self.countdown_end:
            self.phase = "capture"
            self.next_sample = now
            self.capture_end = now + self.duration
        if self.phase == "capture":
            if now >= self.capture_end:
                max_gap = max(.25, 2 * self.duration / self.sample_count)
                tail_gap = self.capture_end - self.last_sample
                if len(self.frames) < min(3, self.sample_count) or tail_gap > max_gap:
                    self.result = BurstResult(reason="The camera feed dropped during the capture.")
                    self.phase = "result"
                else:
                    self.future = self.submit(tuple(self.frames), f"live_round_{self.round_number}")
                    self.phase = "analysis"
                self.frames.clear()
            elif now >= self.next_sample and len(self.frames) < self.sample_count:
                self.frames.append(frame.copy())
                self.last_sample = now
                self.next_sample += self.duration / self.sample_count
        elif self.phase == "analysis" and self.future.done():
            try:
                self.result = self.future.result()
            except Exception as error:
                self.result = BurstResult(reason=f"Analysis failed: {error}")
            self.future = None
            self.revealed = not self.private and self.result.recommendation is not None
            self.phase = "result"

    def display(self, now):
        """Render instructions and results without exposing the sampled action while hidden."""
        if self.phase == "ready":
            heading = "Ready to play"
            detail = "Put two hands on each side of the frame."
            if self.opening is not None:
                left, right = (SHAPE_NAMES[shape] for shape in self.opening)
                detail = f"Opening pair: left {left} / right {right}"
            footer = "SPACE  Start round"
            if self.can_show_opening:
                footer += "    O  Suggest opening"
            return heading, detail, footer, TEAL
        if self.phase == "countdown":
            seconds = max(1, math.ceil(self.countdown_end - now))
            return f"Show four hands in {seconds}", "Hold your opening gestures through the capture.", "", TEAL
        if self.phase == "capture":
            return "Capturing - hold still", f"Sampled {len(self.frames)} of {self.sample_count} frames.", "", TEAL
        if self.phase == "analysis":
            return "Checking the four hands", "The camera preview is still live.", "", TEAL

        rec = self.result.recommendation
        if rec is None:
            return "Retake this round", self.result.reason, "SPACE  Retake", AMBER
        if not self.revealed:
            return ("Recommendation hidden", "Reveal on the player's screen or after both players commit.",
                    "ENTER  Reveal    SPACE  Next round", TEAL)

        kept = SHAPE_NAMES[rec.self_shapes[rec.keep_index]]
        heading = f"Keep your {rec.keep_label.lower()} hand - {kept}"
        detail = "    ".join(f"{hand.title()} {SHAPE_NAMES[shape]}  {prob:.0%}"
                            for hand, shape, prob in zip(rec.hand_labels, rec.self_shapes, rec.hand_probs))
        footer = "SPACE  Next round"
        if self.feedback is not None:
            detail += f"    Opponent choice recorded: image-{self.feedback.lower()}."
        elif self.can_record:
            footer += "    1  Opponent kept image-left    2  Image-right"
        elif self.can_show_opening:
            footer += "    O  Suggest opening"
        return heading, detail, footer, TEAL


def text_rows(text, max_width, scale, maximum_rows):
    """Wrap overlays to their measured width, including on narrower camera feeds."""
    rows = [""]
    for word in text.split():
        possible = (rows[-1] + " " + word).strip()
        width = cv2.getTextSize(possible, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
        if rows[-1] and width > max_width:
            if len(rows) == maximum_rows:
                rows[-1] += " ..."
                break
            rows.append(word)
        else:
            rows[-1] = possible
    return rows


def draw_preview(frame, session, now, self_side):
    """Letterbox the live feed and keep instructions outside the camera pixels."""
    preview_w, preview_h = 960, 540
    header, footer = 50, 126
    canvas = np.full((preview_h + header + footer, preview_w, 3), BACKGROUND, dtype=np.uint8)
    height, width = frame.shape[:2]
    scale = min(preview_w / width, preview_h / height)
    shown_w, shown_h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (preview_w - shown_w) // 2, header + (preview_h - shown_h) // 2
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    canvas[y:y + shown_h, x:x + shown_w] = cv2.resize(frame, (shown_w, shown_h), interpolation=interpolation)
    divider = y + shown_h // 2
    for left in range(x + 8, x + shown_w - 8, 22):
        cv2.line(canvas, (left, divider), (min(left + 10, x + shown_w - 1), divider), (218, 214, 199), 1)
    top, bottom = ("YOU", "OPPONENT") if self_side == "top" else ("OPPONENT", "YOU")
    for who, pos_y in ((top, y + 24), (bottom, y + shown_h - 12)):
        cv2.rectangle(canvas, (x + 9, pos_y - 17), (x + 108, pos_y + 4), BACKGROUND, cv2.FILLED)
        cv2.putText(canvas, who, (x + 14, pos_y), cv2.FONT_HERSHEY_SIMPLEX, .44, TEXT, 1, cv2.LINE_AA)

    title = "RPS-1 LIVE" if not session.round_number else f"RPS-1 LIVE   /   ROUND {session.round_number}"
    cv2.putText(canvas, title, (22, 32), cv2.FONT_HERSHEY_SIMPLEX, .62, TEXT, 2, cv2.LINE_AA)
    cv2.putText(canvas, "ESC  Close", (827, 32), cv2.FONT_HERSHEY_SIMPLEX, .47, MUTED, 1, cv2.LINE_AA)
    heading, detail, controls, accent = session.display(now)
    floor = header + preview_h
    cv2.rectangle(canvas, (0, floor), (preview_w, floor + 3), accent, cv2.FILLED)
    cv2.putText(canvas, heading, (22, floor + 34), cv2.FONT_HERSHEY_SIMPLEX, .79, accent, 2, cv2.LINE_AA)
    for index, line in enumerate(text_rows(detail, preview_w - 56, .53, 2)):
        cv2.putText(canvas, line, (22, floor + 61 + 21 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    .53, TEXT, 1, cv2.LINE_AA)
    cv2.putText(canvas, controls, (22, floor + 111), cv2.FONT_HERSHEY_SIMPLEX, .51, MUTED, 1, cv2.LINE_AA)
    return canvas


def run_live_webcam(analyze, camera_index=0, private=True, *, self_side="bottom", record_opponent=None, choose_opening=None):
    """Open one camera and process bursts on a worker until the preview closes."""
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise OSError("Live preview needs a local desktop display.")
    if hasattr(cv2, "currentUIFramework") and not cv2.currentUIFramework():
        raise OSError("Live preview needs a desktop build of OpenCV (opencv-python).")
    camera = open_webcam(camera_index)
    executor = ThreadPoolExecutor(max_workers=1)
    session = LiveSession(lambda frames, name: executor.submit(analyze, frames, name),
                          private, record_opponent, choose_opening)
    window_open = False
    visibility_supported = False
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        window_open = True
        cv2.resizeWindow(WINDOW, 960, 716)
        failed_reads = 0
        while True:
            ok, frame = camera.read()
            if ok and frame is not None:
                failed_reads = 0
                now = time.monotonic()
                session.advance(frame, now)
                cv2.imshow(WINDOW, draw_preview(frame, session, now, self_side))
            else:
                failed_reads += 1
                if failed_reads >= 15:
                    raise OSError("Lost the webcam feed. Check the camera connection and reopen the preview.")
            key = cv2.waitKey(1 if failed_reads == 0 else 30) & 0xff
            if not session.handle_key(key, time.monotonic()):
                break
            try:
                visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                if visibility_supported:
                    break
            else:
                if visible >= 0:
                    visibility_supported = True
                if visibility_supported and visible < 1:
                    break
    except cv2.error as error:
        raise OSError("OpenCV could not run the local preview. Use desktop Jupyter and opencv-python.") from error
    finally:
        camera.release()
        if window_open:
            try:
                cv2.destroyWindow(WINDOW)
            except cv2.error:
                pass
        executor.shutdown(wait=True, cancel_futures=True)
