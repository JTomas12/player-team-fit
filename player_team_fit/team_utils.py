# fine_tuning/team_utils.py
import re

import pandas as pd


def get_teams_from_events_file(events_path: str) -> pd.DataFrame:
    df = pd.read_feather(events_path)

    teams = df[["team_id", "team_name"]].dropna().drop_duplicates().copy()

    teams["team_id"] = teams["team_id"].astype(int)
    teams = teams.sort_values("team_name").reset_index(drop=True)
    return teams


def slugify_team_name(name: str) -> str:
    name = name.lower().strip()
    name = re.sub(r"[^\w\s-]", "", name)
    name = re.sub(r"\s+", "_", name)
    return name
