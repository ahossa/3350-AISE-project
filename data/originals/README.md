# Archived team photos

The 35 square PNGs in `train/` come from the team's original overhead photo handoff. The filenames here retain the handoff numbering. A file with the same name in `data/train/` can show a different photo. The three active notebook folders contain 35 photos including ten later replacements. [Photo update](https://github.com/ahossa/3350-AISE-project/commit/773a2e8)

## Checking the archived photos

From the repository root, run `python experiments/team_archive.py`. The script reproduces the selection from decoded image content, verifies both classifier files and the hand-landmarker weights, and writes one row per evaluated photo and detector mode to `results/team_archive.csv`.

Of the 35 archived photos, 25 duplicate an active training, evaluation or demonstration image, sometimes after a quarter-turn. The team recorded two more as same-round burst partners of active images. The eight remaining photos and their original quadrant labels appear in the manifest. The team had these images during earlier development and screening. This audit covers additional pictures from their collection under the documented capture setup. [Photo selection and team labels](archive_evaluation.json)

For a photo labelled `left_right`, rotate it 90° clockwise and assign the bottom player to our team. Each of the four visible hands is scored against the label for its quadrant, using the detected hand centre. A missing or ambiguous quadrant stays in the four-hand denominator. The decision comparison uses the correct and predicted probabilities of keeping each physical hand. Recommendations require a complete four-hand scene. The original detector and the revised table recovery use identical classifier weights. Failures observed in the initial archive audit motivated the additional detector pass, so the table result measures improvement on these development cases. [Experiment](../../experiments/team_archive.py) · [Per-photo results](../../results/team_archive.csv)
