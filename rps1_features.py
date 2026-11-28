"""Shared 62-feature representation for RPS-1 landmark classifiers."""

import numpy as np

FINGERS = {'thumb': (1, 2, 3, 4), 'index': (5, 6, 7, 8), 'middle': (9, 10, 11, 12),
           'ring': (13, 14, 15, 16), 'pinky': (17, 18, 19, 20)}
KNUCKLES = [5, 9, 13, 17]                  # MCP joints of the four fingers
TIPS = [4, 8, 12, 16, 20]

FEATURE_VERSION = 1

def canonicalize_landmarks(px: np.ndarray) -> np.ndarray:
    """Translate wrist to origin, rotate so the palm axis points up, scale palm length to 1,
    and mirror so the index knuckle is always to the right of the pinky knuckle."""
    P = px[:, :2] - px[0, :2]
    axis = P[KNUCKLES].mean(axis=0)
    scale = np.linalg.norm(axis) + 1e-9
    ang = np.arctan2(axis[0], -axis[1])               # angle of the palm axis from 'up'
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, s], [-s, c]])                   # rotates the palm axis onto (0, -1)
    P = (P @ R.T) / scale
    if P[5, 0] < P[17, 0]:
        P[:, 0] *= -1.0
    return P

def finger_extension_ratios(px: np.ndarray) -> np.ndarray:
    """For each finger: distance(wrist, tip) / distance(wrist, PIP joint). Extended finger > ~1.1,
    curled finger < ~1. Thumb: distance(tip, pinky knuckle) / distance(thumb MCP, pinky knuckle)."""
    p = px[:, :2]
    d = lambda a, b: float(np.linalg.norm(p[a] - p[b]) + 1e-9)
    thumb = d(4, 17) / d(2, 17)
    others = [d(0, tip) / d(0, pip) for (_, pip, _, tip) in (FINGERS[f] for f in ('index', 'middle', 'ring', 'pinky'))]
    return np.array([thumb] + others)

def finger_bend_cosines(px: np.ndarray) -> np.ndarray:
    """Cosine of the bend at each finger's PIP joint (1 = straight, < 0 = folded)."""
    p = px[:, :2]
    out = []
    for f in ('thumb', 'index', 'middle', 'ring', 'pinky'):
        a, b, c, _ = FINGERS[f]
        u, v = p[b] - p[a], p[c] - p[b]
        out.append(float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)))
    return np.array(out)

def hand_features(px: np.ndarray) -> np.ndarray:
    """62-dimensional feature vector: 42 canonical coordinates + 5 extension ratios
    + 10 fingertip-to-fingertip distances + 5 bend cosines."""
    C = canonicalize_landmarks(px)
    tips = C[TIPS]
    tip_d = [np.linalg.norm(tips[i] - tips[j]) for i in range(5) for j in range(i + 1, 5)]
    return np.concatenate([C.ravel(), finger_extension_ratios(px), tip_d, finger_bend_cosines(px)])


def gesture_probabilities(classifier, features):
    """Return class scores in R/P/S order for the notebook and public comparison."""
    if hasattr(classifier, 'predict_proba'):
        values = classifier.predict_proba(features)[0]
    else:
        logits = np.atleast_1d(classifier.decision_function(features)[0])
        if logits.size == 1:
            logits = np.array([-logits[0], logits[0]])
        values = np.exp(logits - logits.max())
        values /= values.sum()
    probabilities = dict.fromkeys(('R', 'P', 'S'), 0.0)
    probabilities.update({label: float(p) for label, p in zip(classifier.classes_, values)})
    return probabilities
