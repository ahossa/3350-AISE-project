# AISE 3350A — RPS-1 group project (code)

Everything is in **`AISE3350_RPS1_Project.ipynb`**. The code is complete. The written report sections are left as `✍️ TODO (report)` placeholders, and the photo-dependent parts wait for your photos.

## Folder layout
```
AISE3350_RPS1_Project.ipynb   notebook: code + report skeleton
requirements.txt
models/          hand_landmarker.task (auto-downloaded) + trained classifier (created by §2.6)
data/train/      photos for training/tuning  + labels.json (created by the labelling tool)
data/originals/  untouched copies of photos that were rotated afterwards (not used by the code)
data/test/       held-out photos for evaluation + labels.json
data/external/   optional Kaggle Rock-Paper-Scissors images
sample_images/   the 5 demonstration photos + expected_labels.json
captures/        webcam photos (created automatically)
results/         every table (CSV) and figure (PNG) the notebook produces
```

## Setup
1. `pip install -r requirements.txt` (Python 3.10–3.12; if `pip install mediapipe` fails, use Python 3.11 or 3.12).
2. Open the notebook **from this folder** and choose *Run All*. The first run downloads MediaPipe's hand model (~7.5 MB) into `models/`. If the download fails (offline, or a certificate error), download `hand_landmarker.task` from the URL printed in §2.0 and put it in `models/`.

## What runs right now, without any photos
* Stage-2 solver (closed form + linear programming), checked on all 81 display combinations.
* Stage-1 analysis (beyond the lecture): show RP, RS or PS with probability 1/3 each; never show identical shapes.
* Strategy tests: sampling-frequency test + 300-run replication study, expected payoff against named opponents (exact and Monte-Carlo with 95% CIs), worst-case analysis, and equilibrium vs. adaptive exploitation.
* Synthetic geometry tests: feature invariance, player-assignment rules vs. hand rotation, classifier vs. landmark noise.
* Manual play (`play_manual`) and the full display, including private mode and `reveal`.

## What the team still needs to do
1. **Take photos** following the protocol in §2.5: the camera looks down, your hands enter from the **bottom** of the frame, the four hands are separated, and conditions vary. Put photos in `data/train/` and `data/test/` (from *different* sessions), and 5 demo photos in `sample_images/`. Use JPG/PNG, not HEIC.
2. **Check the detector first** on 2–3 photos (§3.3 with `PLAY_SOURCE = 'file'`). The MediaPipe wrapper was tested with mocked output, but not yet on your real photos. If upside-down hands or fists are missed, change `tta='auto'` to `tta='always'` in the first cell of §2.5, or lower `min_detection_confidence`.
3. **Label** the photos: set `RUN_LABELING_TRAIN / _TEST / _SAMPLES = True` in §2.5 and run that cell. For each numbered detection, type a token such as `sP oR sS oP` (s = self, o = opponent; x = not a hand).
4. *(Optional)* Download the Kaggle RPS dataset into `data/external/` and set `USE_EXTERNAL_DATASET = True` (§2.6).
5. **Train**: §2.6 trains automatically when no saved model exists (set `RETRAIN = True` to retrain after adding photos).
6. **Evaluate**: §3.6 runs automatically once `data/test/labels.json` exists (tables, confusion matrices, CIs, error gallery, latency).
7. **Write the report**: search the notebook for `TODO (report)`. The title cell needs names and student numbers.
8. **Before submitting**: *Restart Kernel & Run All*, keep the outputs, and upload the notebook, `requirements.txt`, `models/` (all three files), and `sample_images/` (5 photos + `expected_labels.json`). Including `data/test/` lets the instructor re-run the evaluation.

## Main settings
| Setting | Where | Meaning |
|---|---|---|
| `CAPTURE_CONFIG` | §2.0 | which image edge is ours, mirrored image, assignment rule (`orientation` / `position` / `hybrid`) |
| `DEMO_INDEX` | §3.2 | which of the 5 sample images to load (0–4) |
| `PLAY_SOURCE`, `PRIVATE` | §3.3 | `manual` / `file` / `webcam`; hide the sampled choice until you set `REVEAL_NOW = True` in the reveal cell |
| `RUN_LABELING_*` | §2.5 | start the labelling tool |
| `USE_EXTERNAL_DATASET`, `RETRAIN` | §2.6 | training options |
| `SEED` | §2.0 | seed for every test/simulation (live play is unseeded on purpose) |

## Known limitations to check and discuss
* The upright/upside-down rule assumes the capture set-up above. The synthetic tests show it is reliable up to ±90° of hand rotation and degrades beyond that.
* LEFT/RIGHT mapping assumes uncrossed arms and a non-mirrored image (set `mirrored=True` for selfie previews).
* MediaPipe's own left/right "handedness" label is ignored; it assumes mirrored selfie images.
* A recommendation is produced only when exactly 2 + 2 hands are found; otherwise the notebook warns and suggests `play_manual`.
