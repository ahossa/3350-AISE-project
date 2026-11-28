"""MediaPipe hand detection and geometric recovery shared by play and benchmarks."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from rps1_features import KNUCKLES

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except ImportError:
    mp = mp_python = mp_vision = None


GESTURE_SHAPES = {"Closed_Fist": "R", "Open_Palm": "P", "Victory": "S"}
ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


@dataclass(eq=False)
class Hand:
    """One detected hand. Landmarks are normalized: x in [0,1] of image width, y in [0,1] of height."""
    landmarks: np.ndarray                  # shape (21, 3): x, y, z (z = relative depth from MediaPipe)
    image_size: Tuple[int, int]            # (width, height) in pixels
    handedness: str = '?'                  # MediaPipe's left/right label (informational only)
    score: float = float('nan')            # MediaPipe handedness confidence
    source: str = 'mediapipe'
    # Filled in by the pipeline:
    player: Optional[str] = None           # 'self' or 'opponent'
    player_score: float = float('nan')     # > 0 means "looks like our hand"
    shape: Optional[str] = None            # 'R', 'P' or 'S'
    shape_conf: float = float('nan')
    shape_probs: Optional[Dict[str, float]] = None
    side: Optional[str] = None             # 'LEFT'/'RIGHT' physical hand (our hands only)
    gesture_scores: Optional[Dict[str, float]] = None
    gesture_label: Optional[str] = None

    @property
    def px(self) -> np.ndarray:
        """Landmarks in pixel coordinates (isotropic, so angles and distances are meaningful)."""
        w, h = self.image_size
        return self.landmarks[:, :2] * np.array([w, h], dtype=float)

    @property
    def center(self) -> np.ndarray:
        return self.px.mean(axis=0)

    @property
    def center_norm(self) -> np.ndarray:
        return self.landmarks[:, :2].mean(axis=0)

    def bbox(self, pad: float = 0.12) -> Tuple[float, float, float, float]:
        p = self.px
        (x0, y0), (x1, y1) = p.min(axis=0), p.max(axis=0)
        dx, dy = (x1 - x0) * pad + 4, (y1 - y0) * pad + 4
        w, h = self.image_size
        return max(0, x0 - dx), max(0, y0 - dy), min(w, x1 + dx), min(h, y1 + dy)

    @property
    def palm_axis(self) -> np.ndarray:
        """Vector from the wrist to the mean of the four knuckles (stable even for a closed fist)."""
        p = self.px
        return p[KNUCKLES].mean(axis=0) - p[0]

    @property
    def uprightness(self) -> float:
        """cos(angle between palm axis and image 'up'): +1 fingers up, -1 fingers down."""
        v = self.palm_axis
        return float(-v[1] / (np.linalg.norm(v) + 1e-9))

    @property
    def angle_deg(self) -> float:
        """Palm-axis angle measured from image 'up' (0 deg = upright, +-180 deg = upside down)."""
        v = self.palm_axis
        return float(np.degrees(np.arctan2(v[0], -v[1])))

def bbox_iou(a, b) -> float:
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_image(image) -> np.ndarray:
    """Accepts a path or a BGR numpy array; returns a BGR uint8 image.
    cv2.imread applies the EXIF orientation flag of phone photos automatically."""
    if isinstance(image, np.ndarray):
        img = image
    else:
        img = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f'Could not read {image}. (HEIC photos are not supported - export them as JPG.)')
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def points_from_view(points, region, angle, image_size):
    """Map landmarks from a rotated, possibly padded crop to full-frame coordinates."""
    x1, y1, x2, y2 = region
    width, height = image_size
    local_width, local_height = x2 - x1, y2 - y1
    points = points.copy()
    x, y = points[:, 0].copy(), points[:, 1].copy()
    if angle == 90:
        x, y = y, 1 - x
    elif angle == 180:
        x, y = 1 - x, 1 - y
    elif angle == 270:
        x, y = 1 - y, x
    points[:, 0] = (x * local_width + x1) / width
    points[:, 1] = (y * local_height + y1) / height
    points[:, 2] *= (local_height if angle in (90, 270) else local_width) / width
    return points


def crop_with_padding(image, region):
    """Use edge padding outside the source, leaving real pixels unchanged."""
    x1, y1, x2, y2 = region
    height, width = image.shape[:2]
    crop = image[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
    padding = max(0, -y1), max(0, y2 - height), max(0, -x1), max(0, x2 - width)
    if any(padding):
        crop = cv2.copyMakeBorder(crop, *padding, cv2.BORDER_REPLICATE)
    return crop


def same_hand(hand, other):
    """Use wrist and palm geometry to distinguish adjacent hands from duplicate views."""
    iou = bbox_iou(hand.bbox(0), other.bbox(0))
    palm_scale = max(np.linalg.norm(hand.palm_axis), np.linalg.norm(other.palm_axis), 1.0)
    wrist_distance = np.linalg.norm(hand.px[0] - other.px[0]) / palm_scale
    centre_distance = np.linalg.norm(hand.center - other.center) / palm_scale
    extent = max(np.ptp(hand.px, axis=0).max(), np.ptp(other.px, axis=0).max(), 1.0)
    return ((iou >= .32 and wrist_distance <= .95 and centre_distance <= 1.0)
            or (iou >= .20 and wrist_distance <= .50 and np.linalg.norm(hand.center - other.center) <= .30 * extent))


def merge_views(preferred, additional, *, legacy=False):
    """Keep the first reliable geometry and retain a recognized label from another view."""
    merged = list(preferred)
    for hand in additional:
        if legacy:
            duplicate = next((other for other in merged if bbox_iou(hand.bbox(0), other.bbox(0)) >= .35
                              and np.linalg.norm(hand.center_norm - other.center_norm) < .09), None)
        else:
            duplicate = next((other for other in merged if same_hand(hand, other)), None)
        if duplicate is None:
            merged.append(hand)
        elif duplicate.gesture_label is None and hand.gesture_label is not None:
            duplicate.gesture_label = hand.gesture_label
            duplicate.gesture_scores = hand.gesture_scores
    return merged


class MediaPipeHandDetector:
    def __init__(self, model_path=Path("models/hand_landmarker.task"), num_hands=4,
                 min_detection_confidence=.3, min_presence_confidence=.3,
                 tta="auto", max_side=1280, split_recovery=True, gestures=False,
                 crop_policy="adaptive", rotation_angles=(180,),
                 orient_crops=True, confirm_crops=True):
        if mp is None:
            raise RuntimeError("MediaPipe is not installed.")
        if not Path(model_path).is_file():
            raise FileNotFoundError(model_path)
        if tta not in {"auto", "always", "never"}:
            raise ValueError("tta must be auto, always, or never.")
        if crop_policy not in {"adaptive", "legacy"}:
            raise ValueError("crop_policy must be adaptive or legacy.")
        if any(angle not in ROTATIONS for angle in rotation_angles):
            raise ValueError("Rotation angles must be 90, 180, or 270 degrees.")
        settings = dict(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(model_path), delegate=mp_python.BaseOptions.Delegate.CPU
            ),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
        )
        self.gestures = gestures
        if gestures:
            self.task = mp_vision.GestureRecognizer.create_from_options(
                mp_vision.GestureRecognizerOptions(**settings)
            )
            self.infer = self.task.recognize
        else:
            self.task = mp_vision.HandLandmarker.create_from_options(
                mp_vision.HandLandmarkerOptions(**settings)
            )
            self.infer = self.task.detect
        self.num_hands, self.tta, self.max_side = num_hands, tta, max_side
        self.split_recovery = split_recovery
        self.crop_policy, self.rotation_angles = crop_policy, rotation_angles
        self.orient_crops, self.confirm_crops = orient_crops, confirm_crops
        model_name = "Gesture Recognizer" if gestures else "Hand Landmarker"
        crop_description = crop_policy if split_recovery else "off"
        if split_recovery and crop_policy == "adaptive" and confirm_crops:
            crop_description = "confirmed"
        self.name = f"MediaPipe {model_name} (rotation={tta}, crop recovery={crop_description})"

    def _pass(self, bgr, region, angle, source):
        height, width = bgr.shape[:2]
        crop = crop_with_padding(bgr, region)
        if self.max_side and max(crop.shape[:2]) > self.max_side:
            scale = self.max_side / max(crop.shape[:2])
            crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
                              interpolation=cv2.INTER_AREA)
        if angle:
            crop = cv2.rotate(crop, ROTATIONS[angle])
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = self.infer(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        hands = []
        for index, landmarks in enumerate(result.hand_landmarks):
            points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=float)
            if points.shape != (21, 3) or not np.isfinite(points).all():
                continue
            points = points_from_view(points, region, angle, (width, height))
            handedness = result.handedness[index] if index < len(result.handedness) else []
            category = handedness[0] if handedness else None
            hand = Hand(points, (width, height), getattr(category, "category_name", "?") or "?",
                        float(getattr(category, "score", np.nan)), source)
            if self.gestures and index < len(result.gestures):
                categories = result.gestures[index]
                if categories:
                    hand.gesture_scores = {GESTURE_SHAPES[c.category_name]: float(c.score)
                                           for c in categories if c.category_name in GESTURE_SHAPES}
                    hand.gesture_label = GESTURE_SHAPES.get(categories[0].category_name)
            hands.append(hand)
        return hands

    def _merge_crop(self, bgr, hands, candidates, legacy=False):
        if legacy or not self.confirm_crops:
            return merge_views(hands, candidates, legacy=legacy)
        for hand in candidates:
            if any(same_hand(hand, existing) for existing in hands) or self._confirm_candidate(bgr, hand):
                hands = merge_views(hands, [hand])
        return hands

    def _confirm_candidate(self, bgr, hand):
        x1, y1, x2, y2 = hand.bbox(0)
        side = max(x2 - x1, y2 - y1)
        if side < 12:
            return False
        margin = .35 * side
        region = (math.floor(x1 - margin), math.floor(y1 - margin),
                  math.ceil(x2 + margin), math.ceil(y2 + margin))
        angle = (-round(hand.angle_deg / 90) * 90) % 360 if self.orient_crops else 0
        return any(same_hand(hand, other) for other in self._pass(bgr, region, angle, "confirmation"))

    def _table_crops(self, bgr, hands, legacy=False):
        height, width = bgr.shape[:2]
        for upper in (True, False):
            if len(hands) >= self.num_hands and not legacy:
                return hands
            if sum((hand.center_norm[1] < .5) == upper for hand in hands) >= 2:
                continue
            y = (0, math.ceil(.62 * height)) if upper else (int(.38 * height), height)
            region = (0, y[0], width, y[1])
            angle = 180 if upper and self.orient_crops else 0
            candidates = self._pass(bgr, region, angle, "row crop")
            hands = self._merge_crop(bgr, hands, (h for h in candidates if (h.center_norm[1] < .5) == upper), legacy)
        if legacy and len(hands) >= self.num_hands:
            return hands
        for upper in (True, False):
            for left in (True, False):
                if len(hands) >= self.num_hands and not legacy:
                    return hands
                def in_cell(hand):
                    x, y = hand.center_norm
                    return (x < .5) == left and (y < .5) == upper

                if any(in_cell(hand) for hand in hands):
                    continue
                x1, x2 = (0, math.ceil(.60 * width)) if left else (int(.40 * width), width)
                y1, y2 = (0, math.ceil(.60 * height)) if upper else (int(.40 * height), height)
                angle = 180 if upper and self.orient_crops else 0
                candidates = self._pass(bgr, (x1, y1, x2, y2), angle, "quadrant crop")
                local = [hand for hand in candidates if in_cell(hand)]
                if len(local) == 1:
                    hands = self._merge_crop(bgr, hands, local, legacy)
        return hands

    def _additional_crops(self, bgr, hands):
        height, width = bgr.shape[:2]
        pad = max(2, round(.10 * min(height, width)))
        # Padding adds model margin around the visible edges. Overlapping side crops enlarge small hands.
        views = [
            ((-pad, -pad, width + pad, height + pad), 0, "padded frame", None),
            ((-pad, 0, math.ceil(.65 * width), height), 270, "left crop", True),
            ((int(.35 * width), 0, width + pad, height), 90, "right crop", False),
        ]
        for region, angle, source, left in views:
            if len(hands) >= self.num_hands:
                break
            candidates = self._pass(bgr, region, angle if self.orient_crops else 0, source)
            hands = self._merge_crop(bgr, hands, (hand for hand in candidates
                                if np.all((hand.center_norm >= 0) & (hand.center_norm <= 1))
                                and (left is None or (hand.center_norm[0] < .5) == left)))
        return hands

    def detect(self, image):
        bgr = load_image(image)
        height, width = bgr.shape[:2]
        full = (0, 0, width, height)
        hands = self._pass(bgr, full, 0, "full")
        legacy = self.crop_policy == "legacy"
        missing_gesture = self.gestures and any(hand.gesture_label is None for hand in hands)
        if self.tta == "always" or (self.tta == "auto" and (len(hands) < self.num_hands or missing_gesture)):
            for angle in self.rotation_angles:
                rotated = self._pass(bgr, full, angle, f"rotate {angle}")
                hands = merge_views(hands, rotated, legacy=legacy)
                if self.tta == "auto" and len(hands) >= self.num_hands:
                    break
        if self.split_recovery and len(hands) < self.num_hands and min(width, height) >= 4:
            hands = self._table_crops(bgr, hands, legacy=legacy)
            if not legacy:
                hands = self._additional_crops(bgr, hands)
        # Extra candidates remain visible so the quality check can reject ambiguous frames.
        return sorted(hands, key=lambda hand: (hand.center_norm[1] >= .5, hand.center_norm[0]))

    def close(self):
        self.task.close()
