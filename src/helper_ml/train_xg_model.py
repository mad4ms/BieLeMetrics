"""Train the expected goals model on the extracted shot features with MLJAR."""

import argparse
from glob import glob

import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from supervised.automl import AutoML

FEATURES = [
    "distance_player_to_goal",  # distance between player and goal
    "distance_player_to_goalkeeper",  # distance between player and goalkeeper
    "distance_goalkeeper_to_goal",  # distance between goalkeeper and goal
    "angle_player_to_goal",  # angle of the player relative to the goal
    "speed_player",  # speed of the player at the throw
    "distance_player_to_nearst_opponent",  # distance to the nearest defender
    "distance_player_to_nearest_teammate",  # distance to the nearest teammate
    "num_opponents_close_to_player",  # defenders within 1.5 m
    "efficiency_shots_team",  # team's scoring rate so far in the match
    "efficiency_shots_player",  # player's scoring rate so far in the match
    "efficiency_goalkeeper",  # goalkeeper's save rate so far in the match
]

TARGET_COLUMN = "event_type"

RELEVANT_EVENT_TYPES = [
    "score_change",
    "shot_off_target",
    "shot_blocked",
    "shot_saved",
    "seven_m_missed",
]


def load_features(path_processed: str) -> pd.DataFrame:
    """Load and filter the feature files of all processed games."""
    list_files = glob(f"{path_processed}/**/*_features.csv", recursive=True)
    if not list_files:
        raise FileNotFoundError(f"No feature files in {path_processed}")

    df = pd.concat(
        (pd.read_csv(file) for file in list_files), ignore_index=True
    )
    df = df[df[TARGET_COLUMN].isin(RELEVANT_EVENT_TYPES)]
    df = df.dropna(subset=FEATURES + [TARGET_COLUMN])
    print(f"Shots with complete features: {len(df)}")

    # Shots from within 20 m with the goalkeeper within 20 m of the goal
    df = df[df["distance_player_to_goal"] < 20]
    df = df[df["distance_goalkeeper_to_goal"] < 20]
    print(f"Shots after distance filter: {len(df)}")
    return df


def train(path_processed: str, path_out: str, time_limit_s: int) -> None:
    df = load_features(path_processed)

    X = df[FEATURES]
    y = (df[TARGET_COLUMN] == "score_change").astype(int)
    print(y.value_counts())

    # Balance goals and non-goals
    rus = RandomUnderSampler(sampling_strategy=1, random_state=42)
    X_res, y_res = rus.fit_resample(X, y)
    print(y_res.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
    )

    automl = AutoML(
        results_path=path_out,
        algorithms=["Xgboost", "CatBoost", "Random Forest"],
        total_time_limit=time_limit_s,
        explain_level=2,
        mode="Explain",
        random_state=42,
    )
    automl.fit(X_train, y_train)

    y_pred = automl.predict(X_test)
    y_proba = automl.predict_proba(X_test)[:, 1]

    print(f"\nAccuracy: {accuracy_score(y_test, y_pred)}")
    print(f"Precision: {precision_score(y_test, y_pred)}")
    print(f"Recall: {recall_score(y_test, y_pred)}")
    print(f"F1 Score: {f1_score(y_test, y_pred)}")
    print(f"ROC AUC: {roc_auc_score(y_test, y_proba)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--out", default="data/ml_stuff/automl")
    parser.add_argument(
        "--time-limit", type=int, default=5 * 60, help="seconds"
    )
    args = parser.parse_args()
    train(args.processed, args.out, args.time_limit)


if __name__ == "__main__":
    main()
