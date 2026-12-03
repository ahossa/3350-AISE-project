# Models

The notebook runs with the five files shipped in this directory. Set `SHAPE_MODEL` in §2.5 to choose the hand-shape classifier. All options use the same MediaPipe landmarks.

| File | Role |
| --- | --- |
| `hand_landmarker.task` | Locates hands and supplies their 21 landmarks. Section 2.0 can download this model if it is missing. |
| `rps_public_classifier.joblib` | Public random forest. Predicts rock, paper or scissors from 62 landmark features. |
| `public_classifier_training.json` | Public dataset counts, selection scores, software versions and SHA-256 digests. The loader verifies the weights against this record. |
| `rps_shape_classifier.joblib` | Project baseline trained on the team's photos and external Kaggle images. |
| `classifier_choice.json` | Project model selection, cross-validation scores and tuned geometric-rule threshold. Section 2.6 can regenerate both project baseline files. |

The default `combined` mode gives the public and project models equal weight. Each predicts three scores on the same hand landmarks. The notebook averages each gesture's two scores and selects the highest. The project model contributes what it learned from the team's 60 labelled training hands and the external Kaggle images. The original weights stay fixed, and §3.6 compares the alternatives on the same detections.

In `recovery='table'` mode, §2.5 can reuse the 21-point landmark network already inside `hand_landmarker.task` to check an empty table quadrant. The OpenCV pass uses a square RGB crop and maps the predicted coordinates into the original image. It reads the landmark, hand-presence and handedness outputs in the order defined by MediaPipe. [MediaPipe landmark head implementation](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarks_detector_graph.cc)

## Public training

The public forest used 2,097 usable hands from DrGFreeman and 2,880 from HaGRID. It was compared with an RBF-SVM on 574 hands from 369 held-out HaGRID subjects. After selection, the forest was refit on all 4,977 public hands, weighted by source and class. Section 3.6 evaluates the frozen forest on 15 team test photos.

To reproduce the public training run, use the linked training commit and the archive hashes and versions in `public_classifier_training.json`. The command there takes the two ZIP archives, the MediaPipe Gesture Recognizer model and output paths for the weights, fingerprints and manifest. The original public artifact is named `rps_shape_classifier.joblib` in that commit. Its bytes are identical to this branch's `rps_public_classifier.joblib`. [Pinned training instructions and dataset links](https://github.com/ahossa/3350-AISE-project/blob/4ef0f1f4cce2bccf77ff4d33192a48e14c04b875/benchmarks/README.md#reproduce) · [Training implementation](https://github.com/ahossa/3350-AISE-project/blob/4ef0f1f4cce2bccf77ff4d33192a48e14c04b875/rps1_public_benchmark.py)

The external datasets are available under CC BY-SA 4.0. [DrGFreeman](https://github.com/DrGFreeman/rps-cv-data-science) · [HaGRID](https://github.com/hukenovs/hagrid) · [HaGRID sample](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p)
