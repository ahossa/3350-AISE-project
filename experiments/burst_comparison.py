"""Run from the repository root with python experiments/burst_comparison.py.

Each nine-frame sequence is a controlled variation of one labelled still. Frames
share a scene and are correlated. Repeated identical frames reuse the detector
output because the project uses MediaPipe in stateless IMAGE mode. All choices
use the overhead-table detector and the deployed 50:50 combination of the
public and team-trained forests.
"""
import csv
import hashlib
import json
from collections import Counter

import cv2
import numpy as np

from notebook_runtime import ROOT, load_notebook_definitions


def complete(frame):
    return len(frame.self_hands) == len(frame.opp_hands) == 2


def consensus(frames, tail_grace):
    """The project's original nine-frame rule with configurable final-frame grace.

    https://github.com/ahossa/3350-AISE-project/blob/4ef0f1f4cce2bccf77ff4d33192a48e14c04b875/rps1_capture.py#L113-L140
    """
    usable = [(index, frame) for index, frame in enumerate(frames) if complete(frame)]
    # The prototype requires ceil(0.67 * 9) = 7 agreeing frames.
    if len(usable) < 7 or 8 - usable[-1][0] > tail_grace:
        return None
    latest = usable[-1][1]
    anchor = latest.self_hands + latest.opp_hands
    shapes = [hand.shape for hand in anchor]
    centers = np.array([hand.center_norm for hand in anchor])
    for _, frame in usable[-7:]:
        hands = frame.self_hands + frame.opp_hands
        offsets = np.array([hand.center_norm for hand in hands]) - centers
        if [hand.shape for hand in hands] != shapes or np.linalg.norm(offsets, axis=1).max() > 0.09:
            return None
    return latest


def outcome(system, frame, truth, visible):
    if frame is None or not complete(frame):
        return 'abstain'
    if not visible:
        return 'stale'
    decision = system.decide(frame, sample=False)
    return 'correct' if np.allclose(decision.hand_probs, truth) else 'wrong'


def score_window(system, name, condition, frames, truth, visible=True):
    return {
        'classifier': system.classifier.name,
        'detector_recovery': system.detector.recovery,
        'image': name,
        'condition': condition,
        'valid_at_endpoint': visible,
        'usable_frames': sum(complete(frame) for frame in frames),
        'last_frame_detections': len(frames[-1].hands),
        'single': outcome(system, frames[-1], truth, visible),
        'burst_grace': outcome(system, consensus(frames, tail_grace=1), truth, visible),
        'burst_strict': outcome(system, consensus(frames, tail_grace=0), truth, visible),
    }


def mask_one_hand(image, full, entry, match_hands):
    matches, extra, missing = match_hands(full.hands, entry['hands'], image.shape[:2][::-1])
    if len(matches) != 4 or extra or missing:
        raise ValueError('Need four matched hands to construct the occlusion control.')
    own = [j for j, label in enumerate(entry['hands']) if label['player'] == 'self']
    left = min(own, key=lambda j: entry['hands'][j]['x'])
    hand = next(full.hands[i] for i, j in matches if j == left)
    return mask_hands(image, [hand])


def mask_hands(image, hands):
    masked = image.copy()
    for hand in hands:
        x1, y1, x2, y2 = hand.bbox(pad=0.3)
        masked[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = 90
    return masked


def compare_photo(system, ns, path, entry):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Could not read {path}')
    labels = ns['expected_physical_labels'](entry)
    truth = ns['recommend']((labels['self_LEFT'], labels['self_RIGHT']),
                            tuple(labels['opponent']), sample=False).hand_probs
    fade = [system.perceive(cv2.convertScaleAbs(image, alpha=scale))
            for scale in np.linspace(1.0, 0.5, 9)]
    full, dim = fade[0], fade[-1]
    partial = system.perceive(mask_one_hand(image, full, entry, ns['match_hands']))
    windows = [
        ('unchanged', [full] * 9, True),
        ('fade_to_half_brightness', fade, True),
        ('brighten_from_half', fade[::-1], True),
        ('constant_half_brightness', [dim] * 9, True),
        ('one_hand_masked_last_frame', [full] * 8 + [partial], False),
        ('one_hand_masked_last_two', [full] * 7 + [partial] * 2, False),
        ('one_hand_masked_entire_burst', [partial] * 9, False),
    ]
    return [score_window(system, path.name, condition, frames, truth, visible)
            for condition, frames, visible in windows]


def make_system(ns, recovery):
    model_dir = ROOT / 'models'
    public_path = model_dir / 'rps_public_classifier.joblib'
    project_path = model_dir / 'rps_shape_classifier.joblib'
    manifest = json.loads((model_dir / 'public_classifier_training.json').read_text())
    if hashlib.sha256(public_path.read_bytes()).hexdigest() != manifest['model_sha256']:
        raise ValueError('Gesture model does not match the public training manifest.')
    project_digest = '957446c81034ef1f58269d3413593047034775923e8990a89c5dd9a874597336'
    if hashlib.sha256(project_path.read_bytes()).hexdigest() != project_digest:
        raise ValueError('Project model differs from the one used in the comparison.')
    load = ns['LandmarkMLClassifier'].load
    classifier = ns['CombinedShapeClassifier'](load(public_path), load(project_path))
    detector = ns['MediaPipeHandDetector'](model_dir / 'hand_landmarker.task', num_hands=4,
                                          tta='auto', recovery=recovery)
    return ns['RPS1System'](detector, classifier)


def main():
    ns = load_notebook_definitions()
    data = ROOT / 'data/test'
    labels = json.loads((data / 'labels.json').read_text())
    system = make_system(ns, recovery='table')
    try:
        rows = []
        for name, entry in labels.items():
            rows.extend(compare_photo(system, ns, data / name, entry))
        blank = system.perceive(np.full((720, 1280, 3), 90, dtype=np.uint8))
        rows.append(score_window(system, 'gray', 'hand_free', [blank] * 9, None, visible=False))
    finally:
        system.detector.close()
    output = ROOT / 'results/burst_comparison.csv'
    with output.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('condition, method, outcome counts')
    for condition in dict.fromkeys(row['condition'] for row in rows):
        group = [row for row in rows if row['condition'] == condition]
        for method in ('single', 'burst_grace', 'burst_strict'):
            print(condition, method, dict(Counter(row[method] for row in group)))


if __name__ == '__main__':
    main()
