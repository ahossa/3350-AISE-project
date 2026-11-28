"""Train on public gesture photos and test both classifiers on shared landmarks."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from typing import NamedTuple
from zipfile import ZipFile

import cv2
import joblib
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.processors.classifier_options import ClassifierOptions
import numpy as np
from scipy.optimize import linear_sum_assignment
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from rps1_features import FEATURE_VERSION, gesture_probabilities, hand_features


SEED = 3350
CLASSES = ("R", "P", "S")
DRG = {"rock": "R", "paper": "P", "scissors": "S"}
HAGRID = {"fist": "R", "palm": "P", "peace": "S", "peace_inverted": "S"}
GESTURES = {"Closed_Fist": "R", "Open_Palm": "P", "Victory": "S"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def file_digest(path):
    digest = sha256()
    with Path(path).open("rb") as contents:
        for block in iter(lambda: contents.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_digest(image):
    digest = sha256()
    digest.update(str(image.shape).encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def json_output(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


class Detection(NamedTuple):
    points: np.ndarray
    label: str
    raw_label: str


def recognizer(model, max_hands=4, game_only=False):
    classifier_options = {}
    if game_only:
        classifier_options["canned_gesture_classifier_options"] = ClassifierOptions(
            category_allowlist=list(GESTURES), score_threshold=0.0, max_results=1
        )
    options = vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model),
                                          delegate=mp_python.BaseOptions.Delegate.CPU),
        num_hands=max_hands,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        **classifier_options,
    )
    return vision.GestureRecognizer.create_from_options(options)


def detect(task, image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = task.recognize(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    detections = []
    for index, landmarks in enumerate(result.hand_landmarks):
        points = np.array([[point.x, point.y] for point in landmarks])
        if points.shape != (21, 2) or not np.isfinite(points).all():
            continue
        top = result.gestures[index][0] if index < len(result.gestures) and result.gestures[index] else None
        raw_label = top.category_name if top else "Empty"
        detections.append(Detection(points, GESTURES.get(raw_label, "?"), raw_label))
    return detections


def corners(x, y, w, h):
    return np.array([x, y, x + w, y + h])


def valid_box(box):
    return (np.isfinite(box).all() and (box[2:] > box[:2]).all()
            and (box >= -0.01).all() and (box <= 1.01).all())


def fit_features(points, shape):
    return hand_features(points * [shape[1], shape[0]])


def overlap(points, box):
    lo, hi = points.min(axis=0), points.max(axis=0)
    inter = np.maximum(0, np.minimum(hi, box[2:]) - np.maximum(lo, box[:2])).prod()
    union = (hi - lo).prod() + (box[2:] - box[:2]).prod() - inter
    return float(inter / union) if union > 0 else 0.0


def crop_around(image, box):
    """Use HaGRID's gesture box to keep unrelated secondary hands out of training."""
    height, width = image.shape[:2]
    size = box[2:] - box[:2]
    start = np.maximum(0, np.floor((box[:2] - 0.3 * size) * [width, height])).astype(int)
    end = np.minimum([width, height], np.ceil((box[2:] + 0.3 * size) * [width, height])).astype(int)
    if (end - start < 12).any():
        return None, None
    x, y = start
    right, bottom = end
    crop = image[y:bottom, x:right]
    target = (box * [width, height, width, height] - np.tile(start, 2)) / np.tile(end - start, 2)
    scale = max(1.0, 240 / max(crop.shape[:2]))
    if scale > 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return crop, target


def drg_examples(archive):
    for name in sorted(archive.namelist()):
        parts = PurePosixPath(name)
        if len(parts.parts) == 2 and parts.parent.name in DRG and parts.suffix.lower() in IMAGE_SUFFIXES:
            yield name, DRG[parts.parent.name], "drg", None


def hagrid_examples(archive, cap_per_class):
    """Sample subjects with known target boxes, including both Scissors variants."""
    rng = np.random.default_rng(SEED)
    for kind, label in HAGRID.items():
        annotation_file = next(n for n in archive.namelist() if n.endswith(f"/ann_train_val/{kind}.json"))
        annotations = json.loads(archive.read(annotation_file))
        entries = []
        for name in sorted(archive.namelist()):
            path = PurePosixPath(name)
            if path.parent.name != f"train_val_{kind}" or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            note = annotations.get(path.stem, {})
            boxes = [corners(*box) for box, named in zip(note.get("bboxes", []), note.get("labels", []))
                     if named == kind]
            if len(boxes) != 1 or not valid_box(boxes[0]) or not note.get("user_id"):
                continue
            entries.append((name, label, note["user_id"], boxes[0]))
        cap = cap_per_class // 2 if label == "S" else cap_per_class
        for i in rng.permutation(len(entries))[:cap]:
            yield entries[i]


def training_hand(task, image, target):
    if image is None:
        return None
    points = [hand.points for hand in detect(task, image)]
    if target is None:
        return points[0] if len(points) == 1 else None
    candidates = [item for item in points if overlap(item, target) >= .25]
    return max(candidates, key=lambda item: overlap(item, target)) if candidates else None


def training_rows(task, archive_path, dataset, cap, seen):
    rows, counts = [], Counter()
    with ZipFile(archive_path) as archive:
        examples = drg_examples(archive) if dataset == "drg" else hagrid_examples(archive, cap)
        for name, label, group, box in examples:
            counts[f"{label}:considered"] += 1
            encoded = np.frombuffer(archive.read(name), np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                counts["decode_failed"] += 1
                continue
            fingerprint = image_digest(image)
            if fingerprint in seen:
                counts["duplicate_pixels"] += 1
                continue
            seen.add(fingerprint)
            source_image = image
            target = None
            if box is not None:
                image, target = crop_around(image, box)
            points = training_hand(task, image, target)
            recovered = False
            if points is None and image is not None:
                rotated = cv2.rotate(image, cv2.ROTATE_180)
                rotated_target = None if target is None else 1 - target[[2, 3, 0, 1]]
                back = training_hand(task, rotated, rotated_target)
                if back is not None:
                    points = 1 - back
                    recovered = True
            if points is None and box is not None:
                image = source_image
                points = training_hand(task, image, box)
                recovered = points is not None
            if points is None:
                counts[f"{label}:no_landmarks"] += 1
                continue
            if recovered:
                counts[f"{label}:recovered"] += 1
            rows.append((fit_features(points, image.shape), label, group, dataset, fingerprint))
            counts[f"{label}:used"] += 1
    print(f"{dataset}: {dict(counts)}", flush=True)
    return rows, dict(counts)


def weighted_samples(rows, indices):
    keys = [(rows[i][3], rows[i][1]) for i in indices]
    counts = Counter(keys)
    return np.array([len(indices) / (len(counts) * counts[key]) for key in keys])


def write_fingerprints(path, fingerprints):
    lines = "\n".join(sorted(fingerprints)) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(lines.encode(), mtime=0))
    else:
        path.write_text(lines)


def read_fingerprints(path):
    contents = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
    return set(contents.splitlines())


def train(args):
    digest = {name: file_digest(path) for name, path in [
        ("drg", args.drg), ("hagrid", args.hagrid), ("gesture_recognizer", args.gesture_model)]}
    with recognizer(args.gesture_model, max_hands=2) as task:
        seen = set()
        drg, drg_counts = training_rows(task, args.drg, "drg", args.cap, seen)
        hagrid, hagrid_counts = training_rows(task, args.hagrid, "hagrid", args.cap, seen)
    rows = drg + hagrid
    x = np.array([row[0] for row in rows])
    y = np.array([row[1] for row in rows])
    groups = [row[2] for row in hagrid]
    if not drg or len(set(groups)) < 5 or set(y) != set(CLASSES):
        raise ValueError("Insufficient training data from both sources.")
    hg_development, hg_validation = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
                                         .split(hagrid, groups=groups))
    development = np.r_[np.arange(len(drg)), hg_development + len(drg)]
    validation = hg_validation + len(drg)
    assert {groups[i] for i in hg_development}.isdisjoint(groups[i] for i in hg_validation)
    candidates = {
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=SEED)),
        "Random forest": RandomForestClassifier(n_estimators=250, random_state=SEED, n_jobs=4),
    }
    fit_scores = {}
    for name, model in candidates.items():
        weights = weighted_samples(rows, development)
        weight_param = {"svc__sample_weight": weights} if name == "SVM (RBF)" else {"sample_weight": weights}
        model.fit(x[development], y[development], **weight_param)
        accuracy = balanced_accuracy_score(y[validation], model.predict(x[validation]))
        fit_scores[name] = float(accuracy)
        print(f"{name}: HaGRID subject-held-out balanced accuracy {accuracy:.4f}", flush=True)

    name = max(fit_scores, key=fit_scores.get)
    model = candidates[name]
    weights = weighted_samples(rows, np.arange(len(rows)))
    weight_param = {"svc__sample_weight": weights} if name == "SVM (RBF)" else {"sample_weight": weights}
    model.fit(x, y, **weight_param)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "name": f"ML: {name} (DrGFreeman + HaGRID)",
                 "feature_version": FEATURE_VERSION, "sklearn_version": sklearn.__version__},
                args.model, compress=3)
    write_fingerprints(args.fingerprints, seen)
    json_output(args.summary, {
        "seed": SEED, "sha256": digest, "selected_model": name, "model_sha256": file_digest(args.model),
        "versions": {"mediapipe": mp.__version__, "opencv": cv2.__version__, "scikit-learn": sklearn.__version__},
        "hagrid_requested_cap_per_class": args.cap, "training_hands": len(y),
        "class_counts": dict(Counter(y)), "source_counts": {"drg": drg_counts, "hagrid": hagrid_counts},
        "selection_validation_hands": len(validation), "selection_validation_subjects": len(set(groups[i] for i in hg_validation)),
        "selection_validation_classes": dict(Counter(y[validation])), "balanced_accuracy": fit_scores,
    })


def match_boxes(detections, boxes, min_overlap=0.25):
    if not detections or not boxes:
        return {}
    scores = np.array([[overlap(hand.points, box) for box in boxes] for hand in detections])
    # The penalty makes one more valid match worth more than any reduction in total distance.
    rows, cols = linear_sum_assignment(np.where(scores >= min_overlap, -scores, scores.size + 1))
    return {int(j): int(i) for i, j in zip(rows, cols) if scores[i, j] >= min_overlap}


def yolo_annotations(label_file):
    boxes = []
    for line in label_file.read_text().splitlines():
        category, x, y, width, height = line.split()
        if category not in ("0", "1", "2"):
            raise ValueError(f"Unknown category {category} in {label_file.name}")
        named = CLASSES[int(category)]
        x, y, width, height = map(float, (x, y, width, height))
        box = corners(x - width / 2, y - height / 2, width, height)
        if not valid_box(box):
            raise ValueError(f"Invalid box in {label_file.name}")
        boxes.append((named, box.clip(0, 1)))
    return boxes


def score_predictions(images, observations, key):
    matched = [row for row in observations if row["matched"]]
    truth = [row["label"] for row in matched]
    predictions = [row[key] for row in matched]
    correct = sum(a == b for a, b in zip(truth, predictions))
    return {
        "correct": correct,
        "matched_accuracy": accuracy_score(truth, predictions) if matched else None,
        "matched_macro_f1": f1_score(truth, predictions, labels=CLASSES, average="macro", zero_division=0) if matched else None,
        "correct_over_all_annotations": correct / len(observations),
        "withheld_prediction_on_matched": predictions.count("?"),
        "image_all_annotations_correct": sum(all(row[key] == row["label"] for row in rows)
                                             for rows in images.values() if rows),
        "class_counts": {
            label: {"matched": truth.count(label),
                    "correct": sum(a == b == label for a, b in zip(truth, predictions)),
                    "annotations": sum(row["label"] == label for row in observations)}
            for label in CLASSES
        },
        "matched_confusion": {
            label: {pred: sum(a == label and b == pred for a, b in zip(truth, predictions))
                    for pred in (*CLASSES, "?")} for label in CLASSES
        },
    }


def paired_bootstrap(images, replicates=4000):
    counts = []
    for rows in images.values():
        matched = [row for row in rows if row["matched"]]
        difference = sum(int(row["trained"] == row["label"])
                         - int(row["pretrained"] == row["label"]) for row in matched)
        counts.append((difference, len(matched)))
    rng = np.random.default_rng(SEED)
    counts = np.asarray(counts)
    sampled = rng.integers(0, len(counts), (replicates, len(counts)))
    totals = counts[sampled].sum(axis=1)
    valid = totals[:, 1] > 0
    return np.quantile(totals[valid, 0] / totals[valid, 1], [0.025, 0.975]).tolist() if valid.any() else None


def evaluate(args):
    model = joblib.load(args.model)
    if model["feature_version"] != FEATURE_VERSION:
        raise ValueError("The classifier was trained on a different feature representation.")
    if model.get("sklearn_version") != sklearn.__version__:
        raise ValueError("Use the scikit-learn version recorded with the trained model.")
    train_fingerprints = read_fingerprints(args.fingerprints)
    manifest = sha256()
    images, seen = {}, set()
    counts = Counter()
    folder = args.roboflow / "images" / args.split
    label_dir = args.roboflow / "labels" / args.split
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise ValueError(f"No benchmark images in {folder}")
    default_categories = Counter()
    game_only_categories = Counter()
    with recognizer(args.gesture_model) as task, recognizer(args.gesture_model, game_only=True) as game_only:
        for path in files:
            label_file = label_dir / f"{path.stem}.txt"
            annotations = yolo_annotations(label_file)
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unreadable test image {path.name}, check the dataset download.")
            manifest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0" + label_file.read_bytes())
            fingerprint = image_digest(image)
            counts["input_images"] += 1
            if fingerprint in train_fingerprints:
                counts["identical_to_training_archive"] += 1
                continue
            if fingerprint in seen:
                counts["duplicate_test_pixels"] += 1
                continue
            seen.add(fingerprint)
            detections = detect(task, image)
            alternative = detect(game_only, image)
            if len(alternative) != len(detections) or any(
                    not np.allclose(a.points, b.points, atol=1e-6)
                    for a, b in zip(detections, alternative)):
                raise RuntimeError(f"The pretrained classifier settings changed the landmarks for {path.name}.")
            mapping = match_boxes(detections, [box for _, box in annotations])
            counts["detections"] += len(detections)
            counts["images_with_gesture_annotations"] += bool(annotations)
            counts["unmatched_detections"] += len(detections) - len(mapping)
            results = []
            for index, (label, _) in enumerate(annotations):
                if index in mapping:
                    hand = detections[mapping[index]]
                    candidate = alternative[mapping[index]]
                    default_categories[hand.raw_label] += 1
                    game_only_categories[candidate.raw_label] += 1
                    probs = gesture_probabilities(model["pipeline"], [fit_features(hand.points, image.shape)])
                    prediction = max(probs, key=probs.get)
                    results.append({"label": label, "pretrained": hand.label, "pretrained_game_only": candidate.label,
                                    "trained": str(prediction), "matched": True})
                else:
                    results.append({"label": label, "pretrained": "-", "pretrained_game_only": "-",
                                    "trained": "-", "matched": False})
            images[path.name] = results
    observations = [row for rows in images.values() for row in rows]
    if not observations:
        raise ValueError("No eligible labeled test gestures.")
    matched = sum(row["matched"] for row in observations)
    trained_only = sum(row["trained"] == row["label"] != row["pretrained"] for row in observations)
    pretrained_only = sum(row["pretrained"] == row["label"] != row["trained"] for row in observations)
    summary = {
        "split": args.split, "dataset_revision": args.dataset_revision, "dataset_manifest_sha256": manifest.hexdigest(),
        "model_sha256": file_digest(args.model), "gesture_model_sha256": file_digest(args.gesture_model),
        "counts": {**counts, "evaluated_images": len(images), "gesture_annotations": len(observations),
                   "matched_annotations": matched},
        "iou_minimum": 0.25,
        "trained": score_predictions(images, observations, "trained"),
        "pretrained": score_predictions(images, observations, "pretrained"),
        "pretrained_game_only": score_predictions(images, observations, "pretrained_game_only"),
        "pretrained_output_categories": {"default": dict(default_categories), "game_only": dict(game_only_categories)},
        "paired": {"trained_only_correct": trained_only, "pretrained_only_correct": pretrained_only,
                   "accuracy_difference_ci95_by_image_bootstrap": paired_bootstrap(images)},
    }
    json_output(args.summary, summary)
    print(f"{len(images)} images; {matched}/{len(observations)} annotated hands shared.", flush=True)
    for name in ("trained", "pretrained", "pretrained_game_only"):
        print(f"{name}: {summary[name]['correct']} correct", flush=True)


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Fit model from DrGFreeman and HaGRID ZIPs.")
    training.add_argument("--drg", type=Path, required=True)
    training.add_argument("--hagrid", type=Path, required=True)
    training.add_argument("--cap", type=int, default=1000, help="HaGRID candidate limit per R/P/S class.")
    testing = commands.add_parser("evaluate", help="Compare on the fixed Roboflow YOLO-format split.")
    testing.add_argument("--roboflow", type=Path, required=True)
    testing.add_argument("--split", default="val")
    testing.add_argument("--dataset-revision", required=True)
    for command in (training, testing):
        command.add_argument("--gesture-model", type=Path, required=True)
        command.add_argument("--model", type=Path, default=Path("models/rps_shape_classifier.joblib"))
        command.add_argument("--fingerprints", type=Path, required=True)
        command.add_argument("--summary", type=Path, required=True)
    return root


if __name__ == "__main__":
    arguments = parser().parse_args()
    if arguments.command == "train":
        if arguments.cap < 2:
            raise ValueError("--cap must be at least 2.")
        train(arguments)
    else:
        evaluate(arguments)
