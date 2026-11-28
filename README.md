# AISE 3350A RPS-1 group project

Open **AISE3350_RPS1_Project.ipynb** from the project folder after installing `requirements.txt`. The notebook uses the capture, detector, features, live preview, and strategy modules alongside it. The bundled MediaPipe Hand Landmarker works offline. Setup also tries to download Google's pinned Gesture Recognizer, verifies its checksum, and uses it when available. Set `DOWNLOAD_GESTURE_MODEL = False` for offline setup. If the download fails, place the file from `GESTURE_MODEL_URL` in `models/gesture_recognizer.task`.

## Play consecutive rounds with a live camera

Open the notebook in local desktop Jupyter, run setup, then set `PLAY_SOURCE = 'live'` in §3.3 and run that cell once. Focus the window named **RPS-1 Live**. The preview remains visible while the notebook processes each burst.

| Key | Action |
|---|---|
| **Space** | Start, retake, or advance to the next round. Both players hold their opening hands through the countdown and capture. |
| **Enter** | Show a hidden move on the assisted player's screen, or reveal for a group after both players commit. |
| **O** | Suggest an opening pair when `PRIVATE = False`. Use this only with a display visible to the assisted player. |
| **1 / 2** | After a reveal in bounded mode, record that the opponent kept the image-left or image-right hand. |
| **Esc** | Close the window and release the camera. |

The usual `PRIVATE = True` setting hides the sampled move until Enter. Set `PRIVATE = False` when only the assisted player can see the preview and needs the recommendation before committing. If the camera is unavailable, check permissions and `CAMERA_INDEX`.

## Single rounds and recordings

1. **Opening pair.** Set `SUGGEST_OPENING = True` in §2.2 and run that cell before displaying your hands. It samples Rock–Paper, Rock–Scissors, and Paper–Scissors equally and randomizes the physical hand order.
2. **Read the hands.** In §3.3 set `PLAY_SOURCE` to `file` for a photo, `webcam` for a short burst, `video` for a clip, or `manual` for four typed gestures. For a clip, set the path, start time, and window so both players hold their opening poses throughout. Keep the camera overhead and unmirrored, wrists visible, and hands separated.
3. **Reveal after commitment.** Keep `PRIVATE = True` for a match. After both players commit, run the reveal cell with `REVEAL_NOW = True`, then reset the flag. The notebook displays the sampled physical hand to keep.
4. **Optional repeated-play adaptation.** Set `STRATEGY_MODE = 'bounded'`. After the reveal, set `OPPONENT_KEPT_SIDE` to `LEFT` or `RIGHT` from the camera's view and run the result cell. The model stays in memory for the match. Run `match_opponent = OpponentModel(budget=0.05)` to reset it for another opponent. Nash is the default and the fallback until enough pre-outcome forecasts improve on the equilibrium forecast. The 0.05 payoff bound assumes correct gesture labels.

The video paths require recent agreement on the four gesture labels and their positions. When the full frame misses a hand, a rotated pass and overlapping crops can recover it. A new crop-only hand needs a confirming pass. A rejected round prompts a retake or manual entry. Video is sampled locally. The notebook can save annotated previews during public play.

## Public-data classifier

The feature branch includes a landmark classifier trained on DrGFreeman and HaGRID. Set `SHAPE_CLASSIFIER = 'ml'` in §2.0 to run it. The default still uses pretrained MediaPipe when available. See the [public comparison and reproduction commands](benchmarks/README.md) for the exact benchmark data and compatible scikit-learn version.

See the [detector recovery audit](benchmarks/README.md#detector-recovery-on-the-fixed-roboflow-split) for the fixed-set rotation and crop comparisons.

## Collect and evaluate

- Use the §2.5 labeling tool to enter all four centres and gesture labels from the original photo. Include capture-session IDs and put different sessions in `data/train/` and `data/test/`. Recheck older labels against the photos, including hands the model previously missed.
- Put five labeled demos in `sample_images/` and `sample_images/expected_labels.json`. Keep these demos separate from the held-out evaluation.
- For each pre-withdrawal test clip, add an entry to `data/video_test/labels.json` using the same format as a photo. The key is the video filename. Add `start_seconds` and `duration` to select a section when needed.
- §3.6 reports detection, player assignment, classification, decision agreement, accepted coverage, and payoff floor loss. Use `data/validation/` for separate development sessions and set `RUN_PIPELINE_COMPARISON = True` to compare classifiers, player assignment rules, and recovery paths. Video results include agreement for the burst and for the final sampled frame. Choose settings on development sessions before reporting the final holdout.
- Optional external training images go in `data/external/{rock,paper,scissors}/` or `data/external/hagrid/{fist,palm,peace,peace_inverted}/`. The HaGRID adapter ignores its `rock` class. Set `USE_EXTERNAL_DATASET = True` in §2.6 to use them.

Use the notebook's synthetic strategy and geometry results to verify the logic. Report actual capture performance using the team's data. Submit the notebook, its five imported Python modules, the demo photos and labels, the supporting model files or download instructions, and the completed report. Run `python -m unittest discover -s tests` for the focused regression checks, then restart the kernel and run the notebook top to bottom.

- [Google Gesture Recognizer documentation](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer)
- [Safe opponent exploitation paper](https://www.cs.cmu.edu/~sandholm/safeExploitation.teac15.pdf)
- [HaGRID dataset](https://github.com/hukenovs/hagrid)
