"""Audit hand detection and recovery against the pinned Roboflow labels."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment

from rps1_detector import MediaPipeHandDetector
from rps1_features import FEATURE_VERSION, gesture_probabilities, hand_features
from rps1_public_benchmark import (Detection, IMAGE_SUFFIXES, file_digest, image_digest,
                                   json_output, match_boxes, overlap, yolo_annotations)


CONFIGS = {
    "full_frame": dict(tta="never", split_recovery=False),
    "rotation_180": dict(tta="auto", split_recovery=False),
    "rotation_quarter_turns": dict(tta="auto", split_recovery=False, rotation_angles=(180, 90, 270)),
    "previous_detector": dict(tta="auto", crop_policy="legacy"),
    "crop_recovery": dict(tta="never", split_recovery=True, orient_crops=False, confirm_crops=False),
    "rotation_and_crops": dict(tta="auto", split_recovery=True, confirm_crops=False),
    "confirmed_recovery": dict(tta="auto", split_recovery=True, confirm_crops=True),
}


def detect(detector, image):
    start = perf_counter()
    hands = detector.detect(image)
    elapsed_ms = (perf_counter() - start) * 1000
    return hands, elapsed_ms


def strict_matches(hands, boxes):
    detections = [Detection(hand.landmarks[:, :2], "", "") for hand in hands]
    return match_boxes(detections, boxes)


def point_fraction(hand, box):
    points = hand.landmarks[:, :2]
    return float(((points >= box[:2]) & (points <= box[2:])).all(axis=1).mean())


def containment_matches(hands, boxes, strict):
    """Diagnostic only. Assign unused detections whose landmarks are largely inside a box."""
    remaining_hands = [i for i in range(len(hands)) if i not in strict.values()]
    remaining_boxes = [j for j in range(len(boxes)) if j not in strict]
    if not remaining_hands or not remaining_boxes:
        return {}
    coverage = np.array([[point_fraction(hands[i], boxes[j]) for j in remaining_boxes] for i in remaining_hands])
    penalty = coverage.size + 1
    rows, cols = linear_sum_assignment(np.where(coverage >= .60, -coverage, penalty))
    return {remaining_boxes[j]: remaining_hands[i] for i, j in zip(rows, cols) if coverage[i, j] >= .60}


def record_run(result, hands, matches, alternate, annotations, runtime, forest):
    result["times_ms"].append(runtime)
    result["counts"]["detections"] += len(hands)
    result["counts"]["matches"] += len(matches)
    result["counts"]["unmatched_detections"] += len(hands) - len(matches)
    result["counts"]["additional_containment_matches"] += len(alternate)
    result["counts"]["photos_with_all_hands_matched"] += len(matches) == len(annotations)
    for label_index, hand_index in matches.items():
        hand, (true_label, _) = hands[hand_index], annotations[label_index]
        probabilities = gesture_probabilities(forest, hand_features(hand.px)[None, :])
        label = max(probabilities, key=probabilities.get)
        result["counts"]["correct_gestures"] += label == true_label
        result["matched_by_class"][true_label] += 1
        result["matched_by_pass"][hand.source] += 1


def summarize(result, total_annotations):
    counts = result["counts"]
    return {
        **counts,
        "recall_iou_025": counts["matches"] / total_annotations,
        "matched_fraction_of_detections": counts["matches"] / counts["detections"] if counts["detections"] else None,
        "recall_including_containment": (counts["matches"] + counts["additional_containment_matches"]) / total_annotations,
        "correct_gestures_over_all_annotations": counts["correct_gestures"] / total_annotations,
        "p50_inference_ms": float(np.median(result["times_ms"])),
        "p95_inference_ms": float(np.quantile(result["times_ms"], .95)),
        "matched_by_class": result["matched_by_class"],
        "matched_by_pass": result["matched_by_pass"],
    }


def audit(args):
    model = joblib.load(args.model)
    if model["feature_version"] != FEATURE_VERSION:
        raise ValueError("The model uses a different feature representation.")
    image_dir = args.roboflow / "images" / args.split
    label_dir = args.roboflow / "labels" / args.split
    paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"No images in {image_dir}")
    results = {name: {"counts": Counter(), "times_ms": [], "matched_by_class": Counter(),
                      "matched_by_pass": Counter()} for name in CONFIGS}
    manifest = sha256()
    samples = set()
    total_annotations = 0
    miss_rows = []
    detected_again = {name: Counter() for name in CONFIGS}
    with ExitStack() as stack:
        detectors = {}
        for name, options in CONFIGS.items():
            detector = MediaPipeHandDetector(args.gesture_model, gestures=True, max_side=None, **options)
            stack.callback(detector.close)
            detector.detect(cv2.imread(str(paths[0])))
            detectors[name] = detector
        for index, path in enumerate(paths, 1):
            label_path = label_dir / f"{path.stem}.txt"
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unreadable test image {path.name}")
            manifest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0" + label_path.read_bytes())
            fingerprint = image_digest(image)
            if fingerprint in samples:
                raise ValueError(f"Duplicate images in the pinned split: {path.name}")
            samples.add(fingerprint)
            annotations = yolo_annotations(label_path)
            boxes = [box for _, box in annotations]
            total_annotations += len(boxes)
            matches = {}
            for name, detector in detectors.items():
                hands, runtime = detect(detector, image)
                strict = strict_matches(hands, boxes)
                alternate = containment_matches(hands, boxes, strict)
                record_run(results[name], hands, strict, alternate, annotations, runtime, model["pipeline"])
                matches[name] = (hands, strict, alternate)

            original_hands, original, geometric_only = matches["full_frame"]
            for name, (_, recovered, _) in matches.items():
                detected_again[name]["baseline_misses_recovered"] += len(set(recovered) - set(original))
                detected_again[name]["baseline_matches_lost"] += len(set(original) - set(recovered))
            for j, (label, box) in enumerate(annotations):
                if j in original:
                    continue
                has_centre = any(((hand.center_norm >= box[:2]) & (hand.center_norm <= box[2:])).all()
                                 for hand in original_hands)
                row = {
                    "image": path.name, "annotation_index": j, "label": label,
                    "near_frame_edge": min(*box[:2], *(1 - box[2:])) < .025,
                    "best_full_frame_iou": round(max((overlap(h.landmarks[:, :2], box) for h in original_hands), default=0), 3),
                    "full_frame_has_landmark_centre": has_centre,
                    "full_frame_containment_match": j in geometric_only,
                }
                for name, (hands, strict, _) in matches.items():
                    row[name] = hands[strict[j]].source if j in strict else ""
                miss_rows.append(row)
            if index % 20 == 0:
                print(f"Evaluated {index}/{len(paths)} images.", flush=True)

    summary = {name: {**summarize(result, total_annotations), **detected_again[name]}
               for name, result in results.items()}
    if args.baseline_summary:
        expected = json.loads(args.baseline_summary.read_text())
        assert expected["dataset_manifest_sha256"] == manifest.hexdigest()
        assert expected["counts"]["matched_annotations"] == summary["full_frame"]["matches"]
        assert expected["trained"]["correct"] == summary["full_frame"]["correct_gestures"]
    json_output(args.output, {
        "dataset_revision": args.dataset_revision,
        "split": args.split,
        "dataset_manifest_sha256": manifest.hexdigest(),
        "gesture_model_sha256": file_digest(args.gesture_model),
        "classifier_sha256": file_digest(args.model),
        "images": len(paths),
        "annotations": total_annotations,
        "strict_iou": .25,
        "diagnostic_containment": .60,
        "configs": summary,
    })
    with args.misses.open("w", newline="") as file:
        if miss_rows:
            writer = csv.DictWriter(file, fieldnames=miss_rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(miss_rows)
    for name, result in summary.items():
        print(f"{name}: {result['matches']}/{total_annotations} matches, "
              f"{result['unmatched_detections']} unmatched, "
              f"{result['p50_inference_ms']:.0f} ms median", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roboflow", required=True, type=Path)
    parser.add_argument("--split", default="val")
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--gesture-model", required=True, type=Path)
    parser.add_argument("--model", default=Path("models/rps_shape_classifier.joblib"), type=Path)
    parser.add_argument("--baseline-summary", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--misses", required=True, type=Path)
    audit(parser.parse_args())
