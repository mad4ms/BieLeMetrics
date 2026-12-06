# BieLeMetrics: Expected Goals in Professional Handball

Code for the paper

> Michael Adams, Alexander David, Marc Hesse and Ulrich Rückert. 2023.
> **Expected Goals Prediction in Professional Handball using Synchronized
> Event and Positional Data.** In *Proceedings of the 6th International
> Workshop on Multimedia Content Analysis in Sports (MMSports '23)*,
> Ottawa, Canada. ACM, 83–91.
> [doi:10.1145/3606038.3616152](https://doi.org/10.1145/3606038.3616152)

BieLeMetrics (Bielefeld Lemgo Metrics) synchronises the official event data
of the Handball-Bundesliga (Sportradar) with the positional data of players
and ball (Kinexon), finds the moment of every throw in the tracking data,
describes the situation at that moment and trains an expected goals (xG)
model on it.

![A saved shot, rendered from the synchronised data](./assets/events/videos/demo.gif)

## Method

1. **Download.** For every game, the Sportradar timeline and the Kinexon
   positions of players and ball are fetched.
2. **Synchronisation.** For each shot the 15 seconds of tracking data
   before the tagged time are cut out; both sources are compared on local
   time in Germany. In this scene the throw is the last peak of the speed at
   which ball and thrower separate, where the ball is still within 1.2 m of
   the thrower and at least 1.5 s before the tagged time.
3. **Features** at the moment of the throw: distances of the thrower to the
   goal, the goalkeeper, the nearest opponent and the nearest teammate;
   distance of the goalkeeper to the goal; angle to the goal; speed of
   thrower and ball; defenders within 1.5 m and between thrower and goal;
   scoring rates of team and thrower and the save rate of the goalkeeper so
   far in the match.
4. **Model.** Goals against all other shots, classes balanced by
   undersampling, trained with
   [MLJAR AutoML](https://github.com/mljar/mljar-supervised) (XGBoost,
   CatBoost, Random Forest).

## Data

The data are not part of this repository. Event and positional data of the
Handball-Bundesliga are licensed by Sportradar and Kinexon; downloading them
needs your own access to both APIs. The pipeline works on this layout, which
the download step creates:

```text
data/
├── raw/gameday_<nn>/sportradar/<date>_gd_<nn>_id_<match id>_teams_<home>_vs_<away>_sportradar.json
├── raw/gameday_<nn>/kinexon/<date>_gd_<nn>_id_<match id>_teams_<home>_vs_<away>_kinexon.csv
├── events/match_<match id>/    tracking scene and event file of every event
├── processed/                  one feature file per game, input of the model
└── ml_stuff/                   AutoML results
```

## Installation

Python 3.10 or newer. The Kinexon and Sportradar API wrappers are git
submodules.

```bash
git clone --recurse-submodules https://github.com/mad4ms/BieLeMetrics.git
cd BieLeMetrics
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-ml.txt
```

`requirements.txt` holds the pipeline, `requirements-ml.txt` adds model
training and `requirements-dev.txt` the test tools.

The download step reads its credentials from a `.env` file in the
repository root:

```bash
# Kinexon
ENDPOINT_KINEXON_SESSION=""
ENDPOINT_KINEXON_MAIN=""
ENDPOINT_KINEXON_API=""
USERNAME_KINEXON_SESSION=""
USERNAME_KINEXON_MAIN=""
PASSWORD_KINEXON_SESSION=""
PASSWORD_KINEXON_MAIN=""
API_KEY_KINEXON=""
# Sportradar
API_KEY_SPORTRADAR=""
# Optional: Nextcloud as shared storage; without it the files stay local
ENDPOINT_STORAGE_NEXTCLOUD=""
USERNAME_STORAGE_NEXTCLOUD=""
PASSWORD_STORAGE_NEXTCLOUD=""
PATH_STORAGE_IN_NEXTCLOUD=""
```

## Usage

All commands run from the repository root.

```bash
# 1. Download one game, or all games listed in a CSV (columns ID, Game Day)
python src/download_game_by_id.py sr:sport_event:42307421
python src/download_gamedays.py games_23-24.csv

# 2. Synchronise and extract the features of one game, one game day or all
python src/process_game.py <sportradar.json> <kinexon.csv>
python src/process_gamedays.py 1
python src/process_gamedays_parallel.py --first 1 --last 20

# 3. Train the xG model on data/processed
python src/helper_ml/train_xg_model.py
```

`process_game.py --plot-syncing` plots the throw detection of every shot,
`--render` renders it as a video like the one above. The notebook
`notebooks/nb_ml_0_EDA_features.ipynb` explores the features and trains the
model interactively.

## Repository layout

```text
src/
├── download_*.py, process_*.py   command line entry points
├── core/                         game, event and shot features
├── processing/                   per-game processing, throw detection, plots
├── helper_download/              API access and storage
├── helper_ml/                    model training
├── utils/                        configuration and time conversion
└── libs_external/                Kinexon and Sportradar API wrappers (submodules)
tests/                            unit tests and a synthetic end-to-end game
config_fields_kinexon.cfg         column mapping of the Kinexon export
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests need neither data nor credentials; one of them runs a synthetic
game through the whole pipeline.

## Citation

```bibtex
@inproceedings{adams2023expected,
  author    = {Adams, Michael and David, Alexander and Hesse, Marc and R{\"u}ckert, Ulrich},
  title     = {Expected Goals Prediction in Professional Handball using Synchronized Event and Positional Data},
  booktitle = {Proceedings of the 6th International Workshop on Multimedia Content Analysis in Sports},
  series    = {MMSports '23},
  pages     = {83--91},
  publisher = {ACM},
  address   = {Ottawa, ON, Canada},
  year      = {2023},
  doi       = {10.1145/3606038.3616152}
}
```

## License

MIT, see [LICENSE](LICENSE).
