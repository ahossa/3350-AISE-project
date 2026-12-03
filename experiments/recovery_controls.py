"""Run from the repository root with python experiments/recovery_controls.py.

Replay both detector settings on identical images. For each of the 15 local
evaluation photos, mask each of four hands in turn, then all four together.
The all-masked photos preserve real background pixels outside the rectangles.
The three uniform controls are 1280 x 720. Counts concern simulated occlusion,
not new recordings of a player withdrawing a hand.
"""
import csv
import json
from contextlib import ExitStack

import cv2
import numpy as np

from burst_comparison import make_system, mask_hands
from notebook_runtime import ROOT, load_notebook_definitions


def test_cases(reference, match_hands):
    data = ROOT / 'data/test'
    for name, entry in json.loads((data / 'labels.json').read_text()).items():
        image = cv2.imread(str(data / name))
        if image is None:
            raise ValueError(f'Could not read {name}')
        labels = entry['hands']
        hands = reference.detector.detect(image)
        matches, extra, missing = match_hands(hands, labels, image.shape[:2][::-1])
        if len(matches) != 4 or extra or missing:
            raise ValueError(f'Need all four labelled hands to build controls for {name}.')
        for i, j in matches:
            masked = mask_hands(image, [hands[i]])
            remaining = [label for k, label in enumerate(labels) if k != j]
            yield name, 'one_hand_masked', str(j), masked, remaining
        yield name, 'all_hands_masked', 'all', mask_hands(image, hands), []
    for name, value in [('black', 0), ('gray', 127), ('white', 255)]:
        yield name, 'uniform', '', np.full((720, 1280, 3), value, np.uint8), []


def main():
    ns = load_notebook_definitions()
    match_hands = ns['match_hands']
    rows = []
    with ExitStack() as stack:
        systems = {}
        for mode in ('legacy', 'table'):
            systems[mode] = make_system(ns, recovery=mode)
            stack.callback(systems[mode].detector.close)
        for name, condition, masked, image, visible in test_cases(systems['legacy'], match_hands):
            row = dict(image=name, condition=condition, masked_label_index=masked,
                       expected_visible_hands=len(visible))
            for mode, system in systems.items():
                frame = system.perceive(image)
                if system.detector.recovery != mode:
                    raise RuntimeError(f'{mode} recovery unavailable for {name}.')
                matched, extra, missing = match_hands(frame.hands, visible, image.shape[:2][::-1])
                row[f'{mode}_detected'] = len(frame.hands)
                row[f'{mode}_matched_visible'] = len(matched)
                row[f'{mode}_unexpected'] = len(extra)
                row[f'{mode}_missed_visible'] = len(missing)
                row[f'{mode}_answered'] = int(system.decide(frame, sample=False) is not None)
            rows.append(row)
    path = ROOT / 'results/recovery_controls.csv'
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {len(rows)} paired controls to {path.relative_to(ROOT)}.')


if __name__ == '__main__':
    main()
