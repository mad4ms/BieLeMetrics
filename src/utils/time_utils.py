"""Time conversion shared by the synchronisation steps.

Sportradar tags events in UTC. Kinexon exports its positions with an epoch
timestamp in milliseconds (``ts in ms``) and a formatted local time. Both
sides are brought to naive local time in Germany (Europe/Berlin), which is
the clock the Kinexon export shows, so that daylight saving time is
respected for every game of the season.
"""

import pandas as pd

TIMEZONE_VENUE = "Europe/Berlin"


def utc_to_local_naive(value) -> pd.Timestamp:
    """Convert a Sportradar time stamp (ISO 8601, UTC) to naive Berlin time."""
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    return timestamp.tz_convert(TIMEZONE_VENUE).tz_localize(None)


def epoch_ms_to_local_naive(values: pd.Series) -> pd.Series:
    """Convert Kinexon epoch milliseconds to naive Berlin time."""
    return (
        pd.to_datetime(values, unit="ms", utc=True)
        .dt.tz_convert(TIMEZONE_VENUE)
        .dt.tz_localize(None)
    )
