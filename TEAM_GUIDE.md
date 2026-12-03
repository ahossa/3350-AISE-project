# RPS-1 team guide

## Reproduce the reported run

1. Launch JupyterLab from the project root and choose **Restart Kernel and Run All Cells**. Keep the three `RUN_LABELING_*` flags, `RETRAIN`, `RUN_LIVE` and `REVEAL_NOW` set to `False`. The saved single-round example reads `data/train/train_2.png` and uses private mode. [Installation](README.md#run-the-project)
2. In §2.5, check that `SHAPE_MODEL = 'combined'` loaded both stored forests and selected their equal-weight average. The overhead gameplay detector uses `recovery='table'` to retry incomplete scenes. In §3.2, check the five filenames against their expected physical labels. Select any individual photo with `DEMO_INDEX`. The sampled hand can change when its probability is strictly between zero and one.
3. Review the pure-strategy and mixed-strategy checks in §3.4 and the geometry tests in §3.5. In §3.6, verify the counts against the 15 test photos and their 60 annotated hands. Check the final environment record for the package versions and selected classifier. [Expected demo labels](sample_images/expected_labels.json) · [Test annotations](data/test/labels.json) · [Environment](results/environment.json)

## Add and label photos

Use an overhead camera, with our player at the bottom and the opponent at the top. Include all four wrists and keep arms uncrossed. `CAPTURE_CONFIG` in §2.0 defines the orientation, mirroring and ownership rule. Record who played, the capture session and changes in the setup when evaluating generalization.

| Purpose | Location | Labelling flag in §2.5 |
|---|---|---|
| Develop the original project classifier | `data/train/` | `RUN_LABELING_TRAIN` |
| Evaluate new scenes after classifier settings are frozen | `data/test/` | `RUN_LABELING_TEST` |
| Provide the instructor’s five individually loadable examples | `sample_images/` | `RUN_LABELING_SAMPLES` |

Save images as JPG or PNG and settle their filenames before labelling. Enable the flag for the relevant folder and run the labelling cell. For each numbered detection, enter `sR`, `sP` or `sS` for our rock, paper or scissors, or `oR`, `oP` or `oS` for the opponent. Enter `x` for a false detection. Record a missed hand with a position such as `oR@0.3,0.2` and enter the lighting, background and orientation. Inspect each gesture before accepting the suggested labels. Return the flag to `False` and review the JSON changes with the photos.

Keep everyone’s captures from a new test session together. Establish expected labels independently before comparing predictions. If a test set informs the next model choice, disclose that use and reserve another session for the next evaluation.

## Compare or retrain a classifier

`SHAPE_MODEL` in §2.5 selects `'combined'` (default), `'public'`, `'project'` or `'rule'`. The §3.6 comparison runs the available classifiers on shared detections. That comparison isolates gesture recognition from failures to find a hand.

Section 2.6 can retrain the **original project classifier** from `data/train/` and optionally `data/external/`. To repeat its original training mix, obtain the external Kaggle data, extract the gesture folders under `data/external/`, leave `USE_EXTERNAL_DATASET = True` and set `RETRAIN = True`. This writes new project weights and model-choice metadata, changing one component of the combined classifier. Return `RETRAIN` to `False` afterward. Training with only the project photos produces a different baseline. The larger public forest has a separate training procedure and source manifest. [External dataset setup](data/external/README.md) · [Model sources and reproduction](models/README.md)

The notebook reruns the brightness, resolution and rotation comparisons and separately evaluates eight archived team photos. Keep the whole `data/originals/` folder and the archive evaluation script together. The notebook checks all 35 archived files against the active photos to reproduce the eight-photo selection. [Archive selection](data/originals/README.md) · [Archive evaluation script](experiments/team_archive.py)

The optional external tests use the general-image detector (`recovery='legacy'`). The validation script lists the pinned source data and commands for the 100-photo comparison and the separate, near-duplicate-screened transfer check. The separate burst experiment uses simulated sequences derived from still photos. [Public validation script](experiments/public_validation.py) · [Burst comparison script](experiments/burst_comparison.py) · [Burst results](results/burst_comparison.csv)

## Package for OWL

Submit the executed notebook with its written report, the five sample images and expected labels, and the supporting files needed for a fresh run. Preserve the repository’s relative paths. The complete run uses the following files.

| Include | Why |
|---|---|
| `AISE3350_RPS1_Project.ipynb`, `requirements.txt`, `README.md` | Report, executable code, dependencies and setup |
| `models/` | MediaPipe weights, both gesture classifiers and the records that identify them |
| `sample_images/` | Five labelled examples the instructor can load individually |
| `data/train/`, `data/test/` | Bundled file-play example, project training photos and labels, and the broader evaluation set |
| `data/originals/` | Archive photos and selection manifest used by Run All |
| `results/` | Reported tables, plots and environment details for comparison with a rerun |
| `experiments/` | Run All imports `team_archive.py` for the archive check. The directory also includes the external validation and simulated-burst scripts. |

Open the packaged copy from its own folder and repeat the run above. Confirm the team roster and contribution statements in the title and §6 before submission. The brief allows an optional demonstration video. The stated deadline is December 3, 2026 at 11:59 p.m. Eastern, with the automatic grace period ending December 6 at 11:59 p.m. Eastern.
