"""Compare the packaged classifiers on Roboflow Universe Rock Paper Scissors v3.

Use the Hugging Face CLI to download the CC BY 4.0 source data:
    hf download Xuban/rock-paper-scissors-roboflow --repo-type dataset --revision 425d28ee29ed2f13b0427b12bd70f49debb7fc45 --include 'images/*' 'labels/*' --local-dir /tmp/rps-roboflow

From the checkout with the notebook environment, run:
    python experiments/public_validation.py /tmp/rps-roboflow
    python experiments/public_validation.py /tmp/rps-roboflow --partition heldout

The held-out command screens the source's separate 1,485-photo train directory for
near copies of validation and earlier retained images before scoring.
These RPS models trained on other datasets. The 50:50 ensemble was frozen
after model selection on the 100-photo validation split. All source bytes and
bundled weights must match the recorded SHA-256 digests.

To repeat the exact-pixel overlap audit, add BOTH options to the held-out command:
    --training-fingerprints /path/to/training-fingerprints.txt.gz
    --kaggle-archive /path/to/rock-paper-scissors-dataset.zip
Use benchmarks/training-fingerprints.txt.gz from the pinned training commit
4ef0f1f4cce2bccf77ff4d33192a48e14c04b875 and the original project baseline
archive at https://www.kaggle.com/datasets/sanikamal/rock-paper-scissors-dataset.

The split digest and matching protocol come from the project's original
benchmark at github.com/ahossa/3350-AISE-project/tree/4ef0f1f/benchmarks.
We use MediaPipe Hand Landmarker in IMAGE mode with a four-hand cap, 0.3
detection and presence thresholds, a 1280 px maximum side and the existing
conditional 180-degree and 55% corner-crop retries (recovery='legacy').
The deployed game's additional table-specific recovery assumes overhead play.
Here the public images carry gesture boxes only, with no player or side labels.
"""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from notebook_runtime import ROOT, load_notebook_definitions


SPLITS = {
    'validation': ('val', '14da74defcc48df081ec47b39a15b02e529a3d3537644e5d1837f6f236b41acd'),
    'heldout': ('train', 'c929f84053d4f17cdaabcd76ddd6f5c66f718b592015bfa6c7513cab7955e43d'),
}
RETAINED_FILENAMES_SHA = 'b701a8ea8d9e50d250d48e2a57a79bb2778314d41940f3709fd2077806aca95b'
PUBLIC_FINGERPRINT_SHA = '52d4593c90c87a3d735faa9bd7aeab88a7235feb447ed3dc561b15379cd20bd4'
KAGGLE_ARCHIVE_SHA = '7b2c0a73a8c3bc7148a7bf8177698b18114573ad1450683f68113c18d487d120'
MODEL_DIGESTS = {
    'hand_landmarker.task': 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1',
    'rps_public_classifier.joblib': 'dfbeeaf6b9a19b54f2d26c759f26abb1d8dd2e0562f2adcc33963dddf61e218c',
    'rps_shape_classifier.joblib': '957446c81034ef1f58269d3413593047034775923e8990a89c5dd9a874597336',
}
CATEGORIES = {'0': 'R', '1': 'P', '2': 'S'}


def read_split(directory, partition):
    """Verify image/label bytes and convert normalized YOLO centres to corners."""
    digest = hashlib.sha256()
    split = []
    source_split, expected_digest = SPLITS[partition]
    for path in sorted((directory / 'images' / source_split).glob('*.jpg')):
        label_path = directory / 'labels' / source_split / (path.stem + '.txt')
        label_bytes = label_path.read_bytes()
        digest.update(path.name.encode() + b'\0' + path.read_bytes() + b'\0' + label_bytes)
        annotations = []
        for line in label_bytes.decode().splitlines():
            category, *coords = line.split()
            x, y, w, h = map(float, coords)
            box = np.clip([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 0, 1)
            annotations.append((CATEGORIES[category], box))
        split.append((path, annotations))
    if digest.hexdigest() != expected_digest:
        raise ValueError('Validation images or labels differ from the documented revision.')
    return split


def pixel_digest(image):
    """Match the pinned training workflow's hash of decoded BGR shape and pixels."""
    if image is None:
        raise ValueError('Could not decode an image during the overlap audit.')
    digest = hashlib.sha256(str(image.shape).encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def verify_archive(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected source artifact: {path.name}.')


def audit_overlap(directory, heldout, fingerprints, kaggle):
    """Refuse overlaps with sources used before freezing the ensemble or within this split."""
    verify_archive(fingerprints, PUBLIC_FINGERPRINT_SHA)
    verify_archive(kaggle, KAGGLE_ARCHIVE_SHA)
    public = set(gzip.decompress(fingerprints.read_bytes()).decode().splitlines())
    original = set()
    with ZipFile(kaggle) as archive:
        for name in archive.namelist():
            data = np.frombuffer(archive.read(name), dtype=np.uint8)
            original.add(pixel_digest(cv2.imdecode(data, cv2.IMREAD_COLOR)))
    team_folders = ('data/train', 'data/test', 'data/originals/train', 'sample_images')
    team = {pixel_digest(cv2.imread(str(path))) for name in team_folders for path in (ROOT / name).glob('*.png')}
    validation = {pixel_digest(cv2.imread(str(path))) for path, _ in read_split(directory, 'validation')}
    known = public | original | team | validation
    seen = set()
    for path, _ in heldout:
        key = pixel_digest(cv2.imread(str(path)))
        if key in seen or key in known:
            raise ValueError(f'{path.name} duplicates another image in the audit.')
        seen.add(key)
    print(f'Overlap audit: {len(seen)} unique holdout photos, 0 exact pixel matches with '
          f'{len(public)} public training input hashes, {len(original)} Kaggle images, '
          f'{len(team)} team images/original orientations or {len(validation)} validation images.')


def screening_features(gray):
    flat = gray.ravel() - gray.mean()
    flat /= max(float(np.linalg.norm(flat)), 1e-8)
    coefficients = cv2.dct(gray)[:8, :8].ravel()[1:]  # exclude the DC term
    code = np.packbits(coefficients > np.median(coefficients))
    return flat, code


def screen_related_frames(validation, candidates):
    """Remove near copies of validation and earlier retained frames, using pixels only.

    For each rotated/reflected 64x64 grayscale thumbnail, flag a pair when its
    63-bit DCT perceptual hashes differ by at most 12 bits OR their centered
    intensity correlation is at least .90. Keep the first eligible filename.
    """
    records = list(validation) + list(candidates)
    thumbs = []
    for path, _ in records:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        thumbs.append(cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32))
    vectors, codes = map(np.stack, zip(*(screening_features(im) for im in thumbs)))
    n_val = len(validation)
    related = np.zeros((len(candidates), len(records)), dtype=bool)
    for mirror in (False, True):
        for k in range(4):
            rotated = (np.rot90(gray[:, ::-1] if mirror else gray, k).copy() for gray in thumbs[n_val:])
            vv, hh = map(np.stack, zip(*(screening_features(im) for im in rotated)))
            for start in range(0, len(candidates), 96):
                sl = slice(start, start + 96)
                hamming = np.bitwise_count(hh[sl, None] ^ codes[None, :]).sum(axis=2)
                related[sl] |= (hamming <= 12) | (vv[sl] @ vectors.T >= .90)
    keep = []
    near_validation = 0
    for i, row in enumerate(related):
        if row[:n_val].any():
            near_validation += 1
        elif not row[n_val:][keep].any():
            keep.append(i)
    print(f'Image-only screen: {len(candidates)} source photos, {near_validation} resemble '
          f'validation, {len(candidates) - near_validation - len(keep)} resemble earlier retained '
          f'holdout images, {len(keep)} kept.', flush=True)
    return [candidates[i] for i in keep]


def match_annotations(hands, annotations, bbox_iou):
    """Pair tight landmark boxes with annotation boxes at IoU >= 0.25."""
    if not hands or not annotations:
        return {}
    boxes = []
    for hand in hands:
        xy = hand.landmarks[:, :2]
        boxes.append((*xy.min(axis=0), *xy.max(axis=0)))
    scores = np.array([[bbox_iou(box, target) for _, target in annotations] for box in boxes])
    # Maximize the number of eligible pairs first, then their total IoU.
    rows, cols = linear_sum_assignment(np.where(scores >= 0.25, -scores, scores.size + 1))
    return {j: i for i, j in zip(rows, cols) if scores[i, j] >= 0.25}


def evaluate(split):
    models_dir = ROOT / 'models'
    for filename, expected in MODEL_DIGESTS.items():
        if hashlib.sha256((models_dir / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen benchmark weights differ for {filename}.')
    notebook = load_notebook_definitions()
    load = notebook['LandmarkMLClassifier'].load
    classifiers = {
        'Public RF': load(models_dir / 'rps_public_classifier.joblib'),
        'Project RF': load(models_dir / 'rps_shape_classifier.joblib'),
    }
    detector = notebook['MediaPipeHandDetector'](
        models_dir / 'hand_landmarker.task', num_hands=4, tta='auto', max_side=1280, crop_frac=0.55,
        min_detection_confidence=0.3, min_presence_confidence=0.3, recovery='legacy')
    examples = []
    detections = 0
    try:
        for index_in_split, (path, annotations) in enumerate(split, 1):
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f'Could not decode {path}.')
            hands = detector.detect(frame)
            detections += len(hands)
            matches = match_annotations(hands, annotations, notebook['bbox_iou'])
            landmarks = [hand.px for hand in hands]
            predictions = {name: model.predict_many_px(landmarks) for name, model in classifiers.items()}
            for index, (label, _) in enumerate(annotations):
                hand = matches.get(index)
                outputs = {} if hand is None else {name: values[hand][0] for name, values in predictions.items()}
                if hand is not None:
                    mean = {shape: sum(values[hand][2][shape] for values in predictions.values()) / 2
                            for shape in notebook['SHAPES']}
                    outputs['Equal mean'] = max(mean, key=mean.get)
                examples.append((label, outputs))
            if index_in_split % 100 == 0:
                print(f'Evaluated {index_in_split}/{len(split)} images.', flush=True)
    finally:
        detector.close()

    rows = []
    for name in [*classifiers, 'Equal mean']:
        for category in ['all', 'R', 'P', 'S']:
            group = [(truth, pred) for truth, pred in examples if category == 'all' or truth == category]
            matched = sum(bool(pred) for _, pred in group)
            correct = sum(pred.get(name) == truth for truth, pred in group)
            rows.append(dict(classifier=name, annotated_class=category, annotations=len(group),
                             matched=matched, correct=correct,
                             correct_over_matched=round(correct / matched, 4) if matched else '',
                             correct_over_annotations=round(correct / len(group), 4),
                             total_images=len(split), total_detections=detections))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path, help='Root of the pinned YOLO dataset (images/ and labels/).')
    parser.add_argument('--partition', choices=SPLITS, default='validation')
    parser.add_argument('--training-fingerprints', type=Path)
    parser.add_argument('--kaggle-archive', type=Path)
    args = parser.parse_args()
    split = read_split(args.dataset, args.partition)
    if args.training_fingerprints or args.kaggle_archive:
        if args.partition != 'heldout' or not (args.training_fingerprints and args.kaggle_archive):
            parser.error('The overlap audit requires --partition heldout and both source archives.')
        audit_overlap(args.dataset, split, args.training_fingerprints, args.kaggle_archive)
    if args.partition == 'heldout':
        split = screen_related_frames(read_split(args.dataset, 'validation'), split)
        names = ''.join(path.name + '\n' for path, _ in split)
        if hashlib.sha256(names.encode()).hexdigest() != RETAINED_FILENAMES_SHA:
            raise ValueError('Retained filenames differ from the reported holdout experiment.')
    rows = evaluate(split)
    output = ROOT / 'results' / f'public_{args.partition}.csv'
    output.parent.mkdir(exist_ok=True)
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(output.read_text(), end='')
