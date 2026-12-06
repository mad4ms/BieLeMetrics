import os
import json
from typing import Tuple, Dict
from configparser import ConfigParser
import pandas as pd

from src.utils.time_utils import epoch_ms_to_local_naive, utc_to_local_naive
from src.processing.helper_processing.helper_game_processing import (
    add_missing_goalkeeper_to_events,
    add_scores_to_events,
    calc_attack_direction,
    insert_names_competitors,
    calc_team_shot_efficiency,
    calc_player_shot_efficiency,
    insert_player_ids,
    calc_goalkeeper_efficiency,
)


PATH_REPOSITORY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)


def _to_json_value(value):
    """Serialise numpy scalars written by the pandas based steps."""
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable"
    )


class Game:
    def __init__(self, path_file_sportradar: str, path_file_kinexon: str):
        """
        Initialize the Game object with paths to Sportradar and Kinexon data.
        """
        self.path_file_sportradar = path_file_sportradar
        self.path_file_kinexon = path_file_kinexon

        # Extract match ID from Kinexon file path
        self.match_id = self._extract_match_id()

        # Generate event path and ensure directory exists
        self.path_events = self._generate_event_path()
        os.makedirs(self.path_events, exist_ok=True)

        # Load configurations and Sportradar data
        self.kinexon_config = self._load_config(
            os.path.join(PATH_REPOSITORY, "config_fields_kinexon.cfg")
        )
        self.dict_sportradar = self._load_sportradar_json()

        # Load Kinexon data, prefer Parquet for performance
        self.df_kinexon = self._load_kinexon_data()

        # Ensure data integrity
        assert not self.df_kinexon.empty, "Kinexon dataframe is empty"
        assert self.dict_sportradar, "Sportradar JSON is empty"

        # Clean the data if necessary
        self.df_kinexon, self.dict_sportradar = self.clean_game_data()

        # Create event-specific Kinexon snippets
        self.dict_kinexon_path_by_event_id = {}
        self.check_game_data()
        self.filter_invalid_events()
        self.create_kinexon_snippets_from_events()
        # with kinexon snippets, add additional event data
        self.process_additional_event_data()
        # and save updated Sportradar events
        self.create_sportradar_event_from_events()

    def _extract_match_id(self) -> str:
        """
        Extract the match ID from the Kinexon file path.
        """
        return self.path_file_kinexon.split("_id_")[1].split("_")[0]

    def _generate_event_path(self) -> str:
        """
        Generate the event directory path from Kinexon file path.
        """
        base_path = self.path_file_kinexon.split("raw")[0]
        return os.path.join(base_path, "events", f"match_{self.match_id}")

    def _load_config(self, config_path: str) -> Dict[str, str]:
        """
        Load and parse configuration file for column mappings.
        """
        config = ConfigParser()
        config.read(config_path)
        return {k: v for k, v in config.items("fields")}

    def _load_sportradar_json(self) -> Dict:
        """
        Load the Sportradar JSON data from the provided file path.
        """
        with open(self.path_file_sportradar, "r", encoding="utf-8") as file:
            return json.load(file)

    def _load_kinexon_data(self) -> pd.DataFrame:
        """
        Load Kinexon data, using Parquet if available, else fallback to CSV.
        """
        parquet_path = self.path_file_kinexon.replace(".csv", ".parquet")
        if os.path.exists(parquet_path):
            return pd.read_parquet(parquet_path, engine="pyarrow")

        df_kinexon = pd.read_csv(self.path_file_kinexon)

        # Attempt to save as Parquet for future use
        try:
            df_kinexon.to_parquet(parquet_path)
        except Exception:
            df_kinexon["league id"] = df_kinexon["league id"].astype(str)
            df_kinexon.to_parquet(parquet_path)

        return df_kinexon

    def clean_game_data(self) -> Tuple[pd.DataFrame, Dict]:
        """
        Clean the Kinexon data based on the loaded configuration.
        """
        # Retain only columns present in the configuration and rename
        df_kinexon_cleaned = self.df_kinexon[
            [
                col
                for col in self.df_kinexon.columns
                if col in self.kinexon_config
            ]
        ].rename(columns=self.kinexon_config)

        # Local time of every sample. The epoch timestamp is unambiguous;
        # the formatted local time is the fallback (day first: 24.08.2023).
        if "timestamp" in df_kinexon_cleaned.columns:
            df_kinexon_cleaned["time"] = epoch_ms_to_local_naive(
                df_kinexon_cleaned["timestamp"]
            )
        else:
            df_kinexon_cleaned["time"] = pd.to_datetime(
                df_kinexon_cleaned["time"], dayfirst=True
            )

        # Flensburg: the Kinexon origin is shifted by 12 m along y
        if (
            self.dict_sportradar["sport_event"]["venue"]["id"]
            == "sr:venue:2009"
        ):
            print("Flensburg venue detected, adjusting y-coordinates.")
            df_kinexon_cleaned["pos_y"] = df_kinexon_cleaned["pos_y"].apply(
                lambda x: x - 12
            )

        # Sportradar data does not require cleaning at this point
        return df_kinexon_cleaned, self.dict_sportradar

    def filter_invalid_events(self) -> None:
        """Keep only timeline events with a competitor and a match time."""
        self.dict_sportradar["timeline"] = [
            dict_event
            for dict_event in self.dict_sportradar["timeline"]
            if "competitor" in dict_event and "match_time" in dict_event
        ]

    def check_game_data(self) -> None:
        """Print the offset between the tracking data and match start/end."""
        event_match_start = None
        event_match_end = None
        for dict_event in self.dict_sportradar["timeline"]:
            if dict_event["type"] == "match_started":
                event_match_start = dict_event
            elif dict_event["type"] == "match_ended":
                event_match_end = dict_event

        if not event_match_start or not event_match_end:
            print("Match start or end event not found.")
            return

        kinexon_start_time = self.df_kinexon["time"].iloc[0]
        kinexon_end_time = self.df_kinexon["time"].iloc[-1]
        event_start_time = utc_to_local_naive(event_match_start["time"])
        event_end_time = utc_to_local_naive(event_match_end["time"])

        print(
            f"Offset match start: {kinexon_start_time - event_start_time} "
            f"(Kinexon {kinexon_start_time}, event {event_start_time})"
        )
        print(
            f"Offset match end: {kinexon_end_time - event_end_time} "
            f"(Kinexon {kinexon_end_time}, event {event_end_time})"
        )

    def create_kinexon_snippets_from_events(self) -> None:
        """
        Create event-specific Kinexon snippets and save them to CSV files.
        """
        for dict_event in self.dict_sportradar["timeline"]:
            event_id = dict_event["id"]
            path_event = os.path.join(
                self.path_events, f"event_{event_id}_positions.csv"
            )

            # Skip if the event file already exists
            if os.path.exists(path_event):
                dict_event["path_kinexon"] = path_event
                self.dict_kinexon_path_by_event_id[event_id] = (
                    dict_event  # Update the dictionary
                )
                continue

            # The scene: 15 seconds of tracking data up to the tagged time
            event_time_tagged = utc_to_local_naive(dict_event.get("time"))
            event_time_start = event_time_tagged - pd.Timedelta(seconds=15)

            # Find the closest timestamps in the Kinexon data
            idx_start = (
                (self.df_kinexon["time"] - event_time_start).abs().idxmin()
            )
            idx_tagged = (
                (self.df_kinexon["time"] - event_time_tagged).abs().idxmin()
            )
            data_kinexon = self.df_kinexon.loc[idx_start:idx_tagged]
            if len(data_kinexon) > 1:
                data_kinexon.to_csv(path_event, index=False)
                dict_event["path_kinexon"] = path_event
            else:
                print(f"\t>>> No snippet data found for event {event_id}.")
                continue

            # Update the event-to-Kinexon path dictionary
            self.dict_kinexon_path_by_event_id[event_id] = dict_event

        print(f">>> Saved Kinexon data for match {self.match_id}.")

    def create_sportradar_event_from_events(self) -> None:
        """
        Saves the enriched Sportradar event to a JSON file.
        """
        for dict_event in self.dict_sportradar["timeline"]:
            event_id = dict_event["id"]
            path_event = os.path.join(
                self.path_events, f"event_{event_id}_sportradar.json"
            )
            # Skip if the event file already exists
            if os.path.exists(path_event):
                continue

            # Save the Sportradar event to a JSON file
            with open(path_event, "w", encoding="utf-8") as file:
                json.dump(
                    dict_event,
                    file,
                    ensure_ascii=False,
                    indent=4,
                    default=_to_json_value,
                )

        print(f">>> Saved Sportradar data for match {self.match_id}.")

    def process_additional_event_data(self):
        """
        Process and add additional event data like goalkeepers, scores, and attack directions.
        """
        add_missing_goalkeeper_to_events(self.dict_kinexon_path_by_event_id)
        add_scores_to_events(self.dict_kinexon_path_by_event_id)
        calc_attack_direction(self.dict_kinexon_path_by_event_id)
        insert_names_competitors(
            self.dict_kinexon_path_by_event_id, self.dict_sportradar
        )
        insert_player_ids(
            self.dict_kinexon_path_by_event_id, self.dict_sportradar
        )

        calc_team_shot_efficiency(
            self.dict_kinexon_path_by_event_id, self.dict_sportradar
        )
        calc_player_shot_efficiency(
            self.dict_kinexon_path_by_event_id, self.dict_sportradar
        )

        calc_goalkeeper_efficiency(
            self.dict_kinexon_path_by_event_id, self.dict_sportradar
        )
