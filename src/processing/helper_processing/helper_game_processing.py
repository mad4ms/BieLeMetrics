import os

import numpy as np
import pandas as pd


RELEVANT_EVENT_TYPES = [
    "score_change",
    "shot_off_target",
    "shot_blocked",
    "shot_saved",
    "seven_m_missed",
]


def _bare_id(value) -> str | None:
    """Return the numeric part of an id such as 'sr:player:123'."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return str(value).split(":")[-1]


def _read_scene(dict_event: dict) -> pd.DataFrame | None:
    """Read the tracking scene of an event, if there is one."""
    path_scene = dict_event.get("path_kinexon")
    if not path_scene or not os.path.exists(path_scene):
        return None
    df_scene = pd.read_csv(path_scene)
    df_scene["league_id"] = df_scene["league_id"].astype(str)
    return df_scene


def add_missing_goalkeeper_to_events(dict_event_id_kinexon_path: dict) -> None:
    """
    Add the goalkeeper to shot events that do not name one.

    Goalkeepers are collected per team from the events that name them; an
    event without one gets the defending team's goalkeeper who is on court
    in its tracking scene.
    """
    goalkeeper_ids = {"home": [], "away": []}
    list_events_without_goalkeeper = []

    for dict_event in dict_event_id_kinexon_path.values():
        if dict_event["type"] not in RELEVANT_EVENT_TYPES:
            dict_event["id_goalkeeper"] = None
            continue

        team_defense = (
            "away" if dict_event.get("competitor") == "home" else "home"
        )
        id_goalkeeper = None
        for player in dict_event.get("players", []):
            if player.get("type") in ["goalkeeper", "saved"]:
                id_goalkeeper = _bare_id(player["id"])
                if id_goalkeeper not in goalkeeper_ids[team_defense]:
                    goalkeeper_ids[team_defense].append(id_goalkeeper)

        dict_event["id_goalkeeper"] = id_goalkeeper
        if id_goalkeeper is None:
            list_events_without_goalkeeper.append(dict_event)

    for dict_event in list_events_without_goalkeeper:
        df_kinexon_event = _read_scene(dict_event)
        if df_kinexon_event is None:
            print(f"! File for event {dict_event['id']} not found.")
            continue

        team_defense = (
            "away" if dict_event.get("competitor") == "home" else "home"
        )
        for id_goalkeeper in goalkeeper_ids[team_defense]:
            df_goalkeeper = df_kinexon_event[
                df_kinexon_event["league_id"] == id_goalkeeper
            ]
            if not df_goalkeeper.empty:
                dict_event["id_goalkeeper"] = id_goalkeeper
                dict_event["name_goalkeeper"] = df_goalkeeper[
                    "full_name"
                ].values[0]
                break


def add_scores_to_events(dict_event_id_kinexon_path: dict) -> None:
    """
    Add scores to the events in the timeline.
    """
    home_score = 0
    away_score = 0

    for event_id, dict_event in dict_event_id_kinexon_path.items():
        if "home_score" in dict_event:
            home_score = dict_event.get("home_score", home_score)
            away_score = dict_event.get("away_score", away_score)

        dict_event["home_score"] = home_score
        dict_event["away_score"] = away_score


def calc_attack_direction(dict_event_id_kinexon_path: dict) -> None:
    """
    Calculate the attack direction based on the goalkeeper's position.
    """
    list_goalkeeper_home_ids = []
    list_goalkeeper_positions_home = []

    # First, determine the goalkeeper IDs for the home team
    for event_id, dict_event in dict_event_id_kinexon_path.items():
        if (
            "id_goalkeeper" not in dict_event
            or "competitor" not in dict_event
            or not "match_time" in dict_event
        ):
            # remove events without goalkeeper or competitor from the list
            continue
        if (
            dict_event["competitor"] == "home"
            and dict_event["match_time"] <= 30
        ):
            if dict_event["id_goalkeeper"] not in list_goalkeeper_home_ids:
                # append the goalkeeper ID to the list
                list_goalkeeper_home_ids.append(dict_event["id_goalkeeper"])

    # Now iterate over all events and determine attack direction
    for event_id, dict_event in dict_event_id_kinexon_path.items():
        if not dict_event.get("id_goalkeeper"):
            continue

        df_kinexon_event = _read_scene(dict_event)
        if df_kinexon_event is None:
            print(f"! File for event {event_id} not found.")
            continue

        df_goalkeeper = df_kinexon_event[
            df_kinexon_event["league_id"]
            == _bare_id(dict_event["id_goalkeeper"])
        ]

        if df_goalkeeper.empty:
            continue

        last_goalkeeper_position = df_goalkeeper.iloc[-1]
        if (
            dict_event["id_goalkeeper"] in list_goalkeeper_home_ids
            and dict_event["match_time"] <= 30
        ):
            list_goalkeeper_positions_home.append(
                last_goalkeeper_position["pos_x"]
            )

    if not list_goalkeeper_positions_home:
        return

    avg_pos_home_goalkeeper = sum(list_goalkeeper_positions_home) / len(
        list_goalkeeper_positions_home
    )
    attack_direction = "right" if avg_pos_home_goalkeeper < 20 else "left"

    for event_id, dict_event in dict_event_id_kinexon_path.items():
        if not "match_time" in dict_event or not "competitor" in dict_event:
            continue
        if (
            dict_event["match_time"] <= 30
            and dict_event["competitor"] == "home"
        ):
            dict_event["attack_direction"] = attack_direction
        elif (
            dict_event["match_time"] <= 30
            and dict_event["competitor"] == "away"
        ):
            dict_event["attack_direction"] = (
                "left" if attack_direction == "right" else "right"
            )
        elif (
            dict_event["match_time"] > 30
            and dict_event["competitor"] == "home"
        ):
            dict_event["attack_direction"] = (
                "left" if attack_direction == "right" else "right"
            )
        elif (
            dict_event["match_time"] > 30
            and dict_event["competitor"] == "away"
        ):
            dict_event["attack_direction"] = attack_direction


def insert_names_competitors(
    dict_event_id_kinexon_path: dict, dict_sportradar: dict
) -> None:
    """
    Insert the names of the competitors into the events.
    """
    # name team home from dict_sportradar
    list_competitors = dict_sportradar["sport_event"]["competitors"]

    for competitor in list_competitors:
        if competitor["qualifier"] == "home":
            name_home = competitor["name"]
        else:
            name_away = competitor["name"]

    for event_id, dict_event in dict_event_id_kinexon_path.items():
        dict_event["name_team_home"] = name_home
        dict_event["name_team_away"] = name_away


def insert_player_ids(
    dict_event_id_kinexon_path: dict, dict_sportradar: dict
) -> None:
    """
    Insert the player IDs into the events.
    """
    for event_id, dict_event in dict_event_id_kinexon_path.items():
        if "players" in dict_event:
            for player in dict_event["players"]:
                if player["type"] == "shot":
                    dict_event["name_player"] = player["name"]
                    dict_event["id_player"] = player["id"]
                elif player["type"] == "blocked":
                    dict_event["name_blocker"] = player["name"]
                    dict_event["id_blocker"] = player["id"]
                elif player["type"] in ["saved", "goalkeeper"]:
                    dict_event["name_goalkeeper"] = player["name"]
                    dict_event["id_goalkeeper"] = _bare_id(player["id"])

        if "scorer" in dict_event:
            dict_event["name_player"] = dict_event["scorer"]["name"]
            dict_event["id_player"] = dict_event["scorer"]["id"]


def calc_team_shot_efficiency(
    dict_event_id_kinexon_path: dict, dict_sportradar: dict
) -> None:
    """
    Calculate the cumulative team shot efficiency up until each event based on shots on target and goals.
    """

    # Convert the sportradar "timeline" data to a DataFrame
    df_sportradar = pd.DataFrame(dict_sportradar["timeline"])

    # Filter out irrelevant events
    df_sportradar = df_sportradar[
        df_sportradar["type"].isin(RELEVANT_EVENT_TYPES)
    ]

    # Add a cumulative count of shots for each team (competitor), excluding the current event
    df_sportradar["cumulative_shots"] = df_sportradar.groupby(
        "competitor"
    ).cumcount()

    # Add cumulative goals, but shift the count by one to exclude the current event
    df_sportradar["cumulative_goals"] = df_sportradar.groupby("competitor")[
        "type"
    ].transform(lambda x: (x == "score_change").shift(1).cumsum())

    # Calculate cumulative shot efficiency for each event (up to the previous event)
    df_sportradar["shot_efficiency"] = df_sportradar.apply(
        lambda row: (
            row["cumulative_goals"] / row["cumulative_shots"]
            if row["cumulative_shots"] > 0
            else 0
        ),
        axis=1,
    )

    # Now assign the efficiency to each event in dict_event_id_kinexon_path
    for event_id, dict_event in dict_event_id_kinexon_path.items():
        if "competitor" not in dict_event:
            continue
        competitor = dict_event["competitor"]

        # Find the row corresponding to this event for the same competitor
        df_competitor = df_sportradar[
            df_sportradar["competitor"] == competitor
        ]

        # Get the shot efficiency up until this event (latest row)
        latest_event = df_competitor[df_competitor["id"] == event_id]

        # Assign shot efficiency to the current event in the dictionary
        if not latest_event.empty:
            dict_event["shot_efficiency"] = latest_event[
                "shot_efficiency"
            ].values[0]

            if not np.isnan(latest_event["cumulative_shots"].values[0]):
                dict_event["total_shots"] = int(
                    latest_event["cumulative_shots"].values[0]
                )
            else:
                dict_event["total_shots"] = None

            if not np.isnan(latest_event["cumulative_goals"].values[0]):
                dict_event["total_goals"] = int(
                    latest_event["cumulative_goals"].values[0]
                )
            else:
                dict_event["total_goals"] = None
        else:
            dict_event["shot_efficiency"] = (
                None  # Handle cases where event_id is not found
            )
            dict_event["total_shots"] = None
            dict_event["total_goals"] = None

        # Print the result for debugging or logging purposes
        print(
            f"Event ID: {event_id} - Type: {dict_event['type']} - Competitor {competitor} shot efficiency: {dict_event['shot_efficiency']} ({dict_event['total_goals']} of {dict_event['total_shots']} shots)."
        )


def calc_player_shot_efficiency(
    dict_event_id_kinexon_path: dict, dict_sportradar: dict
) -> None:
    """
    Calculate the cumulative shot efficiency for each player up until each event based on their shots on target and goals.
    """

    df_sportradar = pd.DataFrame(dict_event_id_kinexon_path.values())
    if df_sportradar.empty or "id_player" not in df_sportradar:
        return

    # Filter out irrelevant events
    df_sportradar = df_sportradar[
        df_sportradar["type"].isin(RELEVANT_EVENT_TYPES)
    ]

    # print unique player names
    print(df_sportradar["name_player"].unique())

    # Make sure the DataFrame index is properly set
    df_sportradar = df_sportradar.reset_index(drop=True)

    # Add a cumulative count of shots and goals for each player
    # Add a cumulative count of shots and goals for each player
    df_sportradar["cumulative_shots_player"] = df_sportradar.groupby(
        "id_player"
    ).cumcount()  # No "+1" to exclude the current event
    df_sportradar["cumulative_goals_player"] = df_sportradar.groupby(
        "id_player"
    )["type"].transform(lambda x: (x == "score_change").shift(1).cumsum())

    # Calculate shot efficiency using past data only, but prevent division by zero
    df_sportradar["shot_efficiency_player"] = df_sportradar[
        "cumulative_shots_player"
    ]

    df_sportradar["shot_efficiency_player"] = df_sportradar.apply(
        lambda row: (
            row["cumulative_goals_player"] / row["cumulative_shots_player"]
            if row["cumulative_shots_player"] > 0
            else 0
        ),
        axis=1,
    )

    # Now assign the efficiency to each event in dict_event_id_kinexon_path
    for event_id, dict_event in dict_event_id_kinexon_path.items():
        if "id_player" not in dict_event:
            continue
        player_id = dict_event["id_player"]
        player_name = dict_event.get("name_player")

        # Find the row corresponding to this event for the same player
        df_player = df_sportradar[df_sportradar["id_player"] == player_id]

        # Get the shot efficiency up until this event (latest row)
        latest_event = df_player[df_player["id"] == event_id]

        # Assign shot efficiency to the current event in the dictionary
        if not latest_event.empty:
            dict_event["shot_efficiency_player"] = latest_event[
                "shot_efficiency_player"
            ].values[0]
            if not np.isnan(latest_event["cumulative_shots_player"].values[0]):
                # also total shots and goals
                dict_event["total_shots_player"] = int(
                    latest_event["cumulative_shots_player"].values[0]
                )
            else:
                dict_event["total_shots_player"] = None

            if not np.isnan(latest_event["cumulative_goals_player"].values[0]):
                dict_event["total_goals_player"] = int(
                    latest_event["cumulative_goals_player"].values[0]
                )
            else:
                dict_event["total_goals_player"] = None
        else:
            dict_event["shot_efficiency_player"] = (
                None  # Handle cases where event_id is not found
            )
            dict_event["total_shots_player"] = None
            dict_event["total_goals_player"] = None

        print(
            f"Event ID: {event_id} - Type: {dict_event['type']} -  Player {player_id} ({player_name}) shot efficiency: {dict_event['shot_efficiency_player']}"
        )  # noqa


def calc_goalkeeper_efficiency(
    dict_event_id_kinexon_path: dict, dict_sportradar: dict
) -> None:
    """
    Calculate each goalkeeper's save rate up until each event.

    The save rate is saves / (saves + goals conceded) over the goalkeeper's
    previous shots on target in the match; the current event is excluded.
    """
    df_events = pd.DataFrame(dict_event_id_kinexon_path.values())
    if df_events.empty or "id_goalkeeper" not in df_events:
        return

    df_events = df_events[
        df_events["type"].isin(RELEVANT_EVENT_TYPES)
    ].reset_index(drop=True)
    df_events["id_goalkeeper_bare"] = df_events["id_goalkeeper"].map(_bare_id)

    grouped = df_events.groupby("id_goalkeeper_bare")["type"]
    df_events["cumulative_shots_saved"] = grouped.transform(
        lambda x: (x == "shot_saved").shift(1, fill_value=False).cumsum()
    )
    df_events["cumulative_goals_conceded"] = grouped.transform(
        lambda x: (x == "score_change").shift(1, fill_value=False).cumsum()
    )
    shots_on_target = (
        df_events["cumulative_shots_saved"]
        + df_events["cumulative_goals_conceded"]
    )
    df_events["goalkeeper_efficiency"] = (
        df_events["cumulative_shots_saved"]
        / shots_on_target.where(shots_on_target > 0)
    ).fillna(0.0)

    df_events = df_events.set_index("id")
    for event_id, dict_event in dict_event_id_kinexon_path.items():
        if not dict_event.get("id_goalkeeper"):
            continue

        if event_id in df_events.index and not pd.isna(
            df_events.at[event_id, "id_goalkeeper_bare"]
        ):
            row = df_events.loc[event_id]
            dict_event["goalkeeper_efficiency"] = float(
                row["goalkeeper_efficiency"]
            )
            dict_event["total_shots_saved"] = int(
                row["cumulative_shots_saved"]
            )
            dict_event["total_goals_conceded"] = int(
                row["cumulative_goals_conceded"]
            )
        else:
            dict_event["goalkeeper_efficiency"] = None
            dict_event["total_shots_saved"] = None
            dict_event["total_goals_conceded"] = None
            continue

        print(
            f"Event ID: {event_id} - Type: {dict_event['type']} - Goalkeeper "
            f"{dict_event['id_goalkeeper']} ({dict_event.get('name_goalkeeper')}) "
            f"save rate: {dict_event['goalkeeper_efficiency']:.2f} with "
            f"{dict_event['total_shots_saved']} saves and "
            f"{dict_event['total_goals_conceded']} goals conceded."
        )
