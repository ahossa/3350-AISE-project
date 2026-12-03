# AISE 3350A · Rock-Paper-Scissors-Minus-One

The notebook contains the project report and the Python implementation. From an overhead photo, it identifies two hands per player, reads their gestures, solves the resulting two-player game and samples which physical hand our player should keep. [Open the notebook](AISE3350_RPS1_Project.ipynb)

## Run the project

From the folder containing the notebook, create a Python 3.12 environment and launch JupyterLab.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/jupyter lab AISE3350_RPS1_Project.ipynb
```

On Windows, use `py -3.12 -m venv .venv`, then run `.venv\Scripts\python -m pip install -r requirements.txt` and `.venv\Scripts\jupyter lab AISE3350_RPS1_Project.ipynb`. Select the environment’s Python kernel and choose **Restart Kernel and Run All Cells**. The repository includes the hand landmarker, trained classifiers, labels and photos used by the default run.

| To check | Where | What to do |
|---|---|---|
| One of the five demonstration photos | §3.2 | Set `DEMO_INDEX` to 0–4 and rerun that cell. Compare the two physical hands and the opponent’s shapes with the printed labels. The next cell checks all five photos together. |
| A round from your own photo | §3.3 | Set `PLAY_SOURCE = 'file'` and `PLAY_FILE` to its path. Face the players across the top and bottom of the frame with wrists visible and arms uncrossed. |
| A live round | §3.3 | Use `PLAY_SOURCE = 'webcam'` for a single capture. Use the live-window cell for continuous play. For a competitive round, pass `private=True` to the live-window call and press R after both players commit. |
| Strategy and perception tests | §§3.4–3.6 | Check the solver on known hands, then the geometry tests and the labelled-photo results. Tables and figures are also written to `results/`. |

## Which data trained the gesture classifier?

The default averages the two forests’ predicted probabilities for each gesture with equal weight, then selects the highest-scoring gesture. Each forest receives the same 21 landmarks from MediaPipe.

| Classifier | Fitting data | Where to verify it |
|---|---|---|
| Public random forest | 4,977 usable hands. DrGFreeman supplied 2,097 and HaGRID supplied 2,880. Public model selection held out HaGRID subjects before the final fit. | [Public training record](models/public_classifier_training.json) |
| Original project random forest | 494 usable hands. The 15 team training photos supplied 60 and the external Kaggle images supplied 434. | [Training run](https://github.com/ahossa/3350-AISE-project/blob/8e5e8913fe1b6dee107db9f0c3c5deda749427a4/AISE3350_RPS1_Project.ipynb?plain=1#L2317) · [Model selection](models/classifier_choice.json) |

The active folders contain 15 team training photos, 15 evaluation photos and five demonstrations with expected labels. Eight additional team archive photos remained for a harder check after duplicate photos and known same-round partners were excluded. The 15 evaluation photos influenced the choice of default. Some depict the same round, and the split has no participant or session IDs. [Team photo evaluation](data/test/README.md) · [Archive selection](data/originals/README.md) · [Demo labels](sample_images/expected_labels.json)

| Gesture classification | Project forest | Public forest | Combined default |
|---|---:|---:|---:|
| Original 15 team evaluation photos | 59/60 | 60/60 | 60/60 |
| 100 Roboflow photos used for model comparison, including missed hands | 134/160 | 130/160 | 134/160 |
| 966 additional Roboflow photos screened for near duplicates, including missed hands | 1,151/1,331 | 1,141/1,331 | 1,154/1,331 |

Both public comparisons use the general-image detector (`recovery='legacy'`). On the 966-photo transfer check, it matched 1,177 annotated hands. The combined forest classified 1,154 of those correctly (98.05%). Counting all 1,331 annotations gives 86.7%. The public photos have gesture labels only. [Public comparison](results/public_validation.csv) · [Transfer check](results/public_heldout.csv) · [Model sources](models/README.md)

For overhead gameplay, the table-specific recovery step retries incomplete scenes. The counts below hold the combined classifier fixed. A correct decision means the two physical hands receive the same keep probabilities as the labelled scene. A scene with too few hands counts as a missed decision.

| Overhead evaluation | Original detector | With table recovery |
|---|---:|---:|
| Correct decisions on 15 original evaluation photos | 15/15 | 15/15 |
| Correct decisions across 75 cases, comprising those originals and four transformations per photo | 65/75 | 70/75 |
| Hands localized in eight archive photos | 22/32 | 28/32 |
| Correct decisions on those archive photos | 0/8 | 4/8 |

The five instructor demos still yield the expected hands. The archive prompted the detector change, and four of its eight scenes still required a retake. Accuracy on a new table or with new players remains an open question. [Team results](results/eval_metrics.csv) · [Transformation results](results/eval_stress.csv) · [Archive results](results/team_archive.csv) · [Demonstrations](results/sample_images_results.csv)

See the team guide to add labelled photos, rerun a baseline or prepare the complete submission folder. [Team guide](TEAM_GUIDE.md)
