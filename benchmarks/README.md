# Public-data classifier and Roboflow comparison

The notebook's `ml` option loads [the trained public-data classifier](../models/rps_shape_classifier.joblib). The full results and data fingerprints are in [training.json](training.json) and [roboflow-val.json](roboflow-val.json). Check the training result for the scikit-learn version before loading the model.

## Results

The random forest was fit on **4,977** usable hands. The model-selection split held out 369 HaGRID subjects and 574 hands. The forest's balanced accuracy there was 99.8%. Rotation and full-image retries recovered 288 HaGRID fists.

The fixed Roboflow set had **100 images and 160 annotated hands**. All classifiers were compared on the same **130** matched annotations. No exact decoded image appeared in both the training inputs and the test set.

| Classifier | Correct on shared matches | Correct on all annotations | Unknown on matched hands |
|---|---:|---:|---:|
| Trained random forest | 125/130 (96.2%) | 125/160 (78.1%) | 0 |
| Pretrained MediaPipe, default | 13/130 (10.0%) | 13/160 (8.1%) | 117 |
| Pretrained MediaPipe, R/P/S allowlist | 92/130 (70.8%) | 92/160 (57.5%) | 0 |

The R/P/S allowlist reruns the pretrained gesture head restricted to those three classes with its score threshold set to zero. The benchmark verifies identical landmarks for the two MediaPipe configurations. This sensitivity check reports the effect of offering the pretrained head the same three-label choice as the trained head. The notebook's live confidence and retake rules are outside this comparison.

## What the tests measure

- **Training.** Use a single copy of the top-level DrGFreeman archive directories. Sample up to 1,000 candidate images per R/P/S class from the 384p HaGRID subset. HaGRID `fist`, `palm`, `peace`, and `peace_inverted` map to the three game gestures. Crop by the individual annotated gesture box. Retry missed detections with a 180-degree rotation, then in the full frame for HaGRID. Keep a single usable set of landmarks per image and remove exact pixel duplicates. During model selection, HaGRID subjects used for validation are absent from the fitting fold. The final classifier is refit on all usable public training samples, with weights balancing source and class.
- **Roboflow.** Use only the 100-image validation split of the public Xuban mirror of **Roboflow Universe Rock Paper Scissors v3** (revision `425d28ee29ed2f13b0427b12bd70f49debb7fc45`). The SXSW export returned HTTP 403 in this environment. This is a separate Roboflow dataset with annotated gesture boxes. Its images and labels are excluded from model selection and training.
- **Comparison.** Run MediaPipe Gesture Recognizer once per image with a four-hand cap and match its landmark boxes to ground-truth boxes at IoU ≥ 0.25, one to one. Feed the same landmarks to the trained classifier. Count `None` and out-of-game pretrained classes as incorrect for an annotated R/P/S hand. Report accuracy and macro F1 on matched annotations and correct predictions divided by all annotations, including shared detection misses. An image bootstrap estimates uncertainty in the paired accuracy difference.
- **Scope.** The public test concerns hands annotated in still images. The original recordings provide the overhead camera, player ownership, physical left/right, and temporal consistency outcomes for RPS-1. The public comparison does not use the notebook's full-frame recovery passes or retake thresholds.

## Reproduce

Save the public archives and the MediaPipe model locally. Use the same packages recorded in `training.json`. Model weights are in `models/` and benchmark outputs are in this directory. Dataset photographs are kept in the source archives and local download folders.

- [DrGFreeman original dataset](https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors) and [creator documentation](https://github.com/DrGFreeman/rps-cv-data-science), CC BY-SA 4.0.
- [HaGRID paper and data](https://github.com/hukenovs/hagrid) and [384p sample by cj-mills](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p), CC BY-SA 4.0.
- [Original Roboflow Universe dataset](https://universe.roboflow.com/rock-paper-scissors-2/rock-paper-scissors-bwev7) and [Xuban mirror](https://huggingface.co/datasets/Xuban/rock-paper-scissors-roboflow), CC BY 4.0. Get `images/val/` and `labels/val/` from the pinned mirror revision.
- [MediaPipe Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer) and its [pinned model file](https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task).

From the repository root, evaluate the committed model:

```sh
python rps1_public_benchmark.py evaluate \
  --roboflow /path/to/roboflow-mirror \
  --dataset-revision 425d28ee29ed2f13b0427b12bd70f49debb7fc45 \
  --gesture-model models/gesture_recognizer.task \
  --fingerprints benchmarks/training-fingerprints.txt.gz \
  --summary /tmp/roboflow-val.json
```

To refit both training candidates and regenerate the weights:

```sh
python rps1_public_benchmark.py train \
  --drg /path/to/drgfreeman.zip --hagrid /path/to/hagrid-sample-30k-384p.zip \
  --gesture-model models/gesture_recognizer.task \
  --model /tmp/rps_shape_classifier.joblib \
  --fingerprints /tmp/training-fingerprints.txt.gz \
  --summary /tmp/rps-public-training.json
```

## Detector recovery on the fixed Roboflow split

The original full-frame pass left **30 of 160 annotated hands unmatched**, across 25 images. They included 14 rocks, 10 scissors, and six papers. Sixteen already had an unused landmark detection with at least 60% of its points inside the annotation. Nine annotation boxes came within 2.5% of the frame border. These tallies describe overlapping cases.

The overlays showed several distinct cases. Both landmarks on `val_053.jpg` were inside boxes that included much more image area than the hand keypoints. `val_066.jpg` contains an edge-cut scissors gesture with no baseline landmarks. `val_042.jpg` contains an unmatched annotation only 5 × 9 pixels wide and tall. [Per-annotation audit](detector-misses.csv)

The comparison reuses the same 100 photos, labels, trained classifier, and 0.25 box-IoU criterion. The **strict matches** column uses that original rule. **With containment** additionally matches unused detections with at least 60% of their landmarks inside an unused annotation. This second count diagnoses box disagreement. An unmatched prediction may be a second view of a hand, an erroneous landmark cluster, or a real hand outside the labeled gestures. Timing is median detector inference per image on the benchmark machine, and varies with the number of recovery passes.

| Configuration | Strict matches | With containment | Correct gestures | Unmatched predictions | Median ms |
|---|---:|---:|---:|---:|---:|
| Full frame only | 130/160 | 146/160 | 125 | 20 | 21 |
| + full-frame 180° | 132/160 | 149/160 | 127 | 21 | 43 |
| + full-frame quarter turns | 134/160 | 151/160 | 128 | 21 | 88 |
| Previous notebook detector | 135/160 | 154/160 | 129 | 41 | 129 |
| Adaptive crops only, no rotations | 138/160 | 157/160 | 131 | 38 | 172 |
| 180° + oriented crops | 138/160 | 157/160 | 131 | 43 | 195 |
| 180° + confirmed oriented crops | 136/160 | 153/160 | 131 | 31 | 204 |

The notebook uses **confirmed oriented crops** with the 180° fallback. It recovered six original strict misses and lost no original strict matches. Compared with the previous notebook detector, it produced ten fewer unmatched predictions and two more correct gesture labels. The unconfirmed crop-only setting gave two more strict matches than the new default and the same number of correct gesture labels, with seven more unmatched predictions. Keeping the confirmation step reduces the chance that extra candidates cause the four-hand quality check to reject a round.

The public split guided this recovery work. The team's overhead photos and video clips will measure how it behaves in the intended setup. [Machine-readable results](detector-recovery.json)

Run the detector comparison from the repository root:

```sh
python rps1_detection_benchmark.py \
  --roboflow /path/to/roboflow-mirror \
  --dataset-revision 425d28ee29ed2f13b0427b12bd70f49debb7fc45 \
  --gesture-model models/gesture_recognizer.task \
  --baseline-summary benchmarks/roboflow-val.json \
  --output /tmp/detector-recovery.json --misses /tmp/detector-misses.csv
```
