# RPS-1 project: what to do next

**Due:** Thursday, December 3, 11:59 p.m. (72-hour grace period, until December 6).

**The notebook** is `AISE3350_RPS1_Project.ipynb`. The photo list is `photo_shot_list.md`.

| Step | What | Needs |
|---|---|---|
| 0 | Set up your computer | Nothing |
| 1 | Add photos and check detection | Training photos |
| 2 | Label the training photos | Step 1 working |
| 3 | Train the classifier | Step 2 |
| 4 | Take and evaluate test photos | Step 3 |
| 5 | Add the 5 sample photos | Step 3 |
| 6 | Write the report | Results from steps 3–5 (some parts can start now) |
| 7 | Final check and submit | Everything |

---

## Step 0: Set up your computer (once)

1. Get the latest version of the project from GitHub.
2. Install Python 3.12.
3. Open a terminal in the project folder and run:

Mac:

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/jupyter lab AISE3350_RPS1_Project.ipynb
```

Windows:

```bash
py -3.12 -m venv .venv
```

```bash
.venv\Scripts\pip install -r requirements.txt
```

```bash
.venv\Scripts\jupyter lab AISE3350_RPS1_Project.ipynb
```

4. In Jupyter, choose **Run → Run All Cells**. It should finish without errors. The first run downloads the hand model if you don't have it.

---

## Step 1: Add photos and check detection

1. Put the training photos in `data/train/`.
2. Name them `train_01.jpg`, `train_02.jpg`, and so on. **Rename before labelling.**
3. Use JPG or PNG. iPhone HEIC files won't load. On a Mac, this converts them:

```bash
for f in data/train/*.(heic|HEIC)(N); do sips -s format jpeg "$f" --out "${f%.*}.jpg"; done
```

4. In section **3.3**, set these, then run that cell:

```python
PLAY_SOURCE = 'file'
PLAY_FILE   = TRAIN_DIR / 'train_01.jpg'
PRIVATE     = False
```

5. Look at the picture. Try at least 3 different photos, including some with fists.

| Check | Good result |
|---|---|
| Hands found | All 4 |
| Players | Bottom hands say YOU (blue), top hands say OPP (orange) |
| Shapes | Rock, Paper or Scissors matches the real hand |

**For better detection**
- Seat the players at the **top and bottom** of the picture, never the left and right.
- Show the back of the hand from above. For scissors, spread both fingers so the camera sees them; a hand on its side is often read as Rock.

**If hands are often missed**, stop before taking more photos. In section 2.5, try changing `tta='auto'` to `tta='always'` (slower). A few wrong shapes are normal at this stage, because the classifier isn't trained yet.

---

## Step 2: Label the training photos

Labelling means telling the computer the right answer for every hand.

1. In section **2.5**, set `RUN_LABELING_TRAIN = True`.
2. Run that cell (run the cells above it first if you just opened the notebook).
3. A photo appears with each found hand numbered `#1`, `#2`, ... Type one code per number, **in number order**, separated by spaces.

| Code | Meaning |
|---|---|
| `sR` `sP` `sS` | Bottom player: Rock, Paper, Scissors |
| `oR` `oP` `oS` | Top player (opponent): Rock, Paper, Scissors |
| `x` | That detection is not a hand |

Example: `oP oR sP sS`

4. **Missed hands:** type the codes for hands that weren't found, or press Enter if none were. Add the position as `oR@0.3,0.2`, meaning 30% across from the left and 20% down from the top. Positions matter for test and sample photos.
5. **Conditions:** type them like `bright,plain,straight`. Pressing Enter reuses the last answer.
6. Set `RUN_LABELING_TRAIN = False` when done.

**Tips**
- Pressing Enter at the first question accepts the computer's guess as the truth. Only do that if every hand is correct.
- Type `skip` to skip a photo, or `quit` to stop. Progress is saved after each photo.
- To redo a photo, delete its entry from `data/train/labels.json` and run the cell again.
- Only one person should label at a time, to avoid file conflicts.

---

## Step 3: Train the classifier

1. **Optional:** download the [Kaggle Rock-Paper-Scissors dataset](https://www.kaggle.com/datasets/sanikamal/rock-paper-scissors-dataset), extract it into `data/external/`, and set `USE_EXTERNAL_DATASET = True` in section **2.6**.
2. Set `RETRAIN = True`.
3. Choose **Run All Cells**.
4. Check section 2.6 for the number of hands, the table comparing classifiers, and the threshold plot.
5. Set `RETRAIN = False` again.

You need at least 15 labelled hands covering all three shapes. More is better.

---

## Step 4: Test photos

1. Take 20 **new** photos in a different session, ideally another day (see the shot list).
2. Put them in `data/test/` as `test_01.jpg` to `test_20.jpg`.
3. In section 2.5, set `RUN_LABELING_TEST = True`, label them as in step 2, then set it back to `False`.
4. Choose **Run All Cells**. Section **3.6** now shows accuracy tables, charts and examples of mistakes.

**Important:** never train on test photos. After seeing the test results, don't change settings or retrain to improve the score. If you have to, say so in the report.

---

## Step 5: The 5 sample photos

The instructor uses these to check the project.

1. Take 5 new photos (`demo_1.jpg` to `demo_5.jpg` in the shot list) and put them in `sample_images/`.
2. Set `RUN_LABELING_SAMPLES = True`, label them, then set it back to `False`. Check these labels very carefully.
3. Run All, then look at section **3.2**. Change `DEMO_INDEX` from 0 to 4 to view each photo.

A wrong result is acceptable if you explain why it happened.

---

## Step 6: Write the report

Search the notebook for `TODO` and replace each one.

| Section | Include | Can start now? |
|---|---|---|
| Title | Names, student numbers, short contribution statement | Yes |
| Introduction | Why RPS-1, the rules, what you built | Yes |
| Methods: strategy | Payoff matrix, the 2/3 and 1/3 example, both solvers | Yes |
| Methods: vision | Why MediaPipe, camera setup, how players are told apart | Yes |
| Results | What each table and graph shows | After steps 3–5 |
| Discussion | Successes, failures and causes, limitations, societal and economic impact | After step 4 |
| Conclusion | What you learned, difficulties, future work | Last |
| Team contributions | Who did what, and shared tasks | Last |
| Bibliography | All sources, including the dataset if used | Any time |

**Easy to miss**
- Societal impact needs **numbers** (with uncertainty), not just opinions.
- Include a block diagram of the system.
- Check the strategy against the September 15 lecture notes.
- Describe the test set: how many photos, conditions and limitations.
- Every member must understand the whole project.

---

## Step 7: Final check and submit

1. Check these settings:

| Setting | Value |
|---|---|
| `RUN_LABELING_TRAIN`, `_TEST`, `_SAMPLES` | `False` |
| `RETRAIN` | `False` |
| `PLAY_SOURCE` | `'manual'` |
| `PRIVATE`, `REVEAL_NOW` | `False` |

2. Choose **Restart Kernel and Run All Cells**. Check there are no errors, then save with the outputs.
3. Upload to OWL:
   - the notebook
   - `requirements.txt`
   - `models/`: `hand_landmarker.task`, `rps_shape_classifier.joblib`, `classifier_choice.json`
   - `sample_images/`: the 5 photos and `expected_labels.json`
   - `data/test/` (optional, lets the instructor re-run your evaluation)
