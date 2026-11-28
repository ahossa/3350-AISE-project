"""Input sampling and temporal agreement for a four-hand RPS-1 round."""

from dataclasses import dataclass
import math
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


WEBCAM_COUNTDOWN_SECONDS = 3
WEBCAM_BURST_SECONDS = .9
WEBCAM_BURST_SAMPLES = 9


@dataclass
class BurstResult:
    perception: object = None
    recommendation: object = None
    sample_count: int = 0
    agreeing_count: int = 0
    processing_ms: float = 0.0
    reason: str = ""


def spatial_matches(detection_centres, known_centres, image_size, max_distance):
    """Match as many hands as possible within the spatial limit, then minimise distance."""
    if not len(detection_centres) or not len(known_centres):
        return []
    scale = np.asarray(image_size) / math.hypot(*image_size)
    delta = (np.asarray(detection_centres)[:, None] - np.asarray(known_centres)[None, :]) * scale
    distances = np.linalg.norm(delta, axis=2)
    penalty = (min(distances.shape) + 1) * max(1.0, max_distance)
    costs = np.where(distances <= max_distance, distances, penalty)
    rows, cols = linear_sum_assignment(costs)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if distances[i, j] <= max_distance]


def read_video_frames(path, start_seconds=0.0, duration=1.0, sample_count=9):
    """Decode the requested pre-commit window from a video file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found at {path}.")
    if start_seconds < 0 or duration <= 0 or sample_count < 1:
        raise ValueError("Use a nonnegative start, positive duration, and at least one sample.")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise OSError(f"OpenCV cannot open {path}.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0 else 30.0
        first = round(start_seconds * fps)
        window = max(1, round(duration * fps))
        offsets = set(np.linspace(0, window - 1, min(sample_count, window), dtype=int))
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        frames = []
        for index in range(window):
            if not capture.grab():
                break
            if index in offsets:
                ok, frame = capture.retrieve()
                if ok:
                    frames.append(frame)
        return frames
    finally:
        capture.release()


def open_webcam(camera_index):
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Could not open camera {camera_index}. Check camera access and the index.")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return capture


def webcam_burst(camera_index=0, countdown=WEBCAM_COUNTDOWN_SECONDS,
                 duration=WEBCAM_BURST_SECONDS, sample_count=WEBCAM_BURST_SAMPLES):
    """Capture a short burst while both players hold their opening gestures."""
    if countdown < 0 or duration <= 0 or sample_count < 1:
        raise ValueError("Invalid webcam sampling settings.")
    capture = open_webcam(camera_index)
    try:
        for _ in range(12):
            if not capture.grab():
                return []
        for seconds in range(countdown, 0, -1):
            print(f"Hold all four gestures. Capturing in {seconds} ...", flush=True)
            until = time.monotonic() + 1
            while time.monotonic() < until:
                if not capture.grab():
                    return []
        start = time.monotonic()
        frames = []
        interval = duration / sample_count
        while len(frames) < sample_count and time.monotonic() - start < duration:
            if not capture.grab():
                break
            if time.monotonic() - start >= len(frames) * interval:
                ok, frame = capture.retrieve()
                if not ok:
                    break
                frames.append(frame)
        return frames
    finally:
        capture.release()


def consensus_frame(perceptions, quality_issues, minimum=3, agreement=0.67,
                    maximum_motion=0.09, maximum_tail_gap=1):
    """Select a complete recent frame supported by the same four stable gestures."""
    if minimum < 1 or not 0 < agreement <= 1 or maximum_motion < 0 or maximum_tail_gap < 0:
        raise ValueError("Invalid consensus settings.")
    usable = []
    for index, perception in enumerate(perceptions):
        if quality_issues(perception):
            continue
        hands = perception.self_hands + perception.opp_hands
        shapes = tuple(hand.shape for hand in hands)
        centres = np.array([hand.center_norm for hand in hands])
        usable.append((index, perception, shapes, centres))
    required = max(minimum, math.ceil(agreement * len(perceptions)))
    if len(usable) < required:
        return None, 0, f"{len(usable)}/{len(perceptions)} frames passed the four-hand quality check."
    newest_index, newest, shapes, centres = usable[-1]
    if len(perceptions) - newest_index - 1 > maximum_tail_gap:
        return None, 0, "The final part of the capture did not show four readable hands."
    agreeing = []
    for _, perception, candidate_shapes, candidate_centres in reversed(usable):
        movement = np.linalg.norm(centres - candidate_centres, axis=1).max()
        if candidate_shapes != shapes or movement > maximum_motion:
            break
        agreeing.append(perception)
    if len(agreeing) < required:
        return None, len(agreeing), "Hands moved or changed gestures before a stable decision."
    return newest, len(agreeing), ""
