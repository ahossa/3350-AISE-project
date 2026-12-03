"""Run the frozen model on the archived team photos in archive_evaluation.json.

From the project root, run `python experiments/team_archive.py`. The existing
team labels locate each gesture by quadrant. The bottom player is our player
after rotation. Each quadrant with exactly one detected centre can be scored.
"""
import csv
import hashlib
import json
import textwrap
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_CONFIG = {'self_side': 'bottom', 'mirrored': False, 'assignment_method': 'orientation',
                  'hands_per_player': 2}


class ArchiveUnavailable(RuntimeError):
    """The frozen archive check needs the packaged photos, splits and weights."""


def pixel_hash(image):
    """Include image dimensions so only identical decoded arrays match."""
    return hashlib.sha256(str(image.shape).encode() + image.tobytes()).digest()


def verify_selection(manifest):
    active = {pixel_hash(cv2.imread(str(path))) for folder in ('data/train', 'data/test', 'sample_images')
              for path in (ROOT / folder).glob('*.png')}
    selected = set()
    for path in (ROOT / 'data/originals/train').glob('*.png'):
        if path.name in manifest['images']:
            expected = manifest['images'][path.name]['sha256']
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ArchiveUnavailable(f'The archived photo {path.name} has changed.')
        image = cv2.imread(str(path))
        if all(pixel_hash(np.rot90(image, k)) not in active for k in range(4)):
            selected.add(path.name)
    for first, second in manifest['same_round_pairs']:
        if first in selected and second in selected:
            selected.remove(second)
        else:
            selected.difference_update((first, second))
    if selected != set(manifest['images']):
        raise ArchiveUnavailable('The active split or archive has changed since selection.')


def score_photo(system, recommend, name, entry, selected_frames=None):
    image = cv2.imread(str(ROOT / 'data/originals/train' / name))
    truth = entry['quadrants']
    if entry['player_axis'] == 'left_right':
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        # Old bottom-left, top-left, bottom-right, top-right become the new reading order.
        truth = ''.join(truth[i] for i in (2, 0, 3, 1))
    elif entry['player_axis'] != 'top_bottom':
        raise ValueError(f'Unknown player axis for {name}')

    frame = system.perceive(image)
    if selected_frames is not None:
        selected_frames[system.detector.recovery] = frame
    quadrants = defaultdict(list)
    for hand in frame.hands:
        x, y = hand.center_norm
        quadrants[2 * int(y >= 0.5) + int(x >= 0.5)].append(hand)
    matched = {i: hands[0] for i, hands in quadrants.items() if len(hands) == 1}
    correct_shapes = sum(hand.shape == truth[i] for i, hand in matched.items())
    correct_owners = sum(hand.player == ('opponent' if i < 2 else 'self') for i, hand in matched.items())
    correct_sides = sum(hand.side == ('LEFT' if i == 2 else 'RIGHT') for i, hand in matched.items() if i >= 2)
    expected = recommend(tuple(truth[2:]), tuple(truth[:2]), sample=False)
    decision = system.decide(frame, sample=False)
    return {
        'image': name, 'player_axis': entry['player_axis'],
        'expected_quadrants_after_rotation': truth,
        'observed_quadrants_after_rotation': ''.join(matched[i].shape if i in matched else '?' for i in range(4)),
        'detected': len(frame.hands), 'labelled': 4, 'quadrants_matched': len(matched),
        'correct_shapes': correct_shapes, 'correct_owners': correct_owners,
        'correct_physical_sides_self': correct_sides,
        'all_correct': int(len(frame.hands) == 4 and correct_shapes == correct_owners == 4 and correct_sides == 2),
        'answered': int(decision is not None),
        'expected_p_left': round(float(expected.hand_probs[0]), 6),
        'predicted_p_left': round(float(decision.hand_probs[0]), 6) if decision else '',
        'decision_equivalent': int(decision is not None and np.allclose(decision.hand_probs, expected.hand_probs)),
    }


def score_archive(systems, recommend, example_frames=None):
    """Score each supplied detector on the same frozen photos with the same gesture classifier."""
    manifest_path = ROOT / 'data/originals/archive_evaluation.json'
    if not manifest_path.is_file():
        raise ArchiveUnavailable('The archived team-photo manifest is missing.')
    manifest = json.loads(manifest_path.read_text())
    models = ROOT / 'models'
    for name, digest in manifest['frozen_models'].items():
        path = models / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ArchiveUnavailable(f'This audit requires the packaged weights for {name}.')
    verify_selection(manifest)
    for mode, system in systems.items():
        if system.detector.recovery != mode:
            raise ArchiveUnavailable(f'The requested {mode} detector mode is unavailable.')
    rows = []
    for name, entry in manifest['images'].items():
        for mode, system in systems.items():
            selected = example_frames.get(name) if example_frames is not None else None
            rows.append({'detector': mode, **score_photo(system, recommend, name, entry, selected)})
    return rows


def plot_archive_examples(frames, results, draw_hands):
    """Annotate already-scored frames and explain each decision using the photo labels."""
    import matplotlib.pyplot as plt

    modes = {'legacy': 'Original detector', 'table': 'Table recovery'}
    quadrants = ('upper-left', 'upper-right', 'lower-left', 'lower-right')
    shapes = {'R': 'Rock', 'P': 'Paper', 'S': 'Scissors'}
    rows = results.set_index(['image', 'detector'])
    fig, axes = plt.subplots(len(frames), len(modes), figsize=(10, 11), layout='constrained', squeeze=False)
    for row, (name, modes_found) in enumerate(frames.items()):
        for col, (mode, label) in enumerate(modes.items()):
            ax = axes[row, col]
            frame = modes_found[mode]
            obs = rows.loc[name, mode]
            draw_hands(ax, frame.image, frame.hands)
            verdict = 'Correct decision' if obs.decision_equivalent else 'Abstained' if not obs.answered else 'Decision error'
            ax.set_title(f'{name} · {label}\n{obs.quadrants_matched}/4 hands matched · {verdict}', fontsize=12)
            missing = [f'{position} {shapes[expected]}' for position, expected, observed in
                       zip(quadrants, obs.expected_quadrants_after_rotation, obs.observed_quadrants_after_rotation)
                       if observed == '?']
            note = ('Missing ' + ', '.join(missing)) if missing else 'All four gestures and owners match the team labels.'
            ax.text(.5, -.025, textwrap.fill(note, 49), ha='center', va='top', transform=ax.transAxes, fontsize=10)
    return fig


def main():
    if __package__:
        from .notebook_runtime import load_notebook_definitions
    else:
        from notebook_runtime import load_notebook_definitions
    ns = load_notebook_definitions()
    models = ROOT / 'models'
    load = ns['LandmarkMLClassifier'].load
    classifier = ns['CombinedShapeClassifier'](load(models / 'rps_public_classifier.joblib'),
                                                load(models / 'rps_shape_classifier.joblib'))
    with ExitStack() as cleanup:
        systems = {}
        for mode in ('legacy', 'table'):
            detector = ns['MediaPipeHandDetector'](models / 'hand_landmarker.task', num_hands=4,
                                                  tta='auto', recovery=mode)
            cleanup.callback(detector.close)
            systems[mode] = ns['RPS1System'](detector, classifier, ARCHIVE_CONFIG)
        rows = score_archive(systems, ns['recommend'])
    output = ROOT / 'results/team_archive.csv'
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} photo/detector comparisons. Results written to {output.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
