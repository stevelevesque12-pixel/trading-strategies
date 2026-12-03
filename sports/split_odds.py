"""Split one Sports Interaction odds CSV (all sports, long format) into what each system reads.

    python -m sports.split_odds <odds.csv>

Long format, one row per selection:
    sport,league,date,game,start_time_ET,team,player,market,line,selection,odds
Writes, for the file's date:
  NHL shots          -> sports/nhl_props/odds/nhl_sog_<date>.csv        (wide over/under)
  NBA props          -> sports/nba_props/odds/nba_<date>.csv            (wide over/under)
  NFL props          -> <hedge-fund repo>/props/receptions/slates/<date>_si_odds.csv (wide board format)
  MLB, soccer, tennis and NFL 1st Drive Outcome -> sports.odds_journal (every selection, graded later)
Prints the paths so the pick / record commands can be run on them. The older wide format
(sport,...,line,over_odds,under_odds) is still accepted for NHL/NBA/NFL props.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from . import odds_journal

ROOT = Path(__file__).resolve().parent
NFL_SLATES = Path("/home/user/ai-personal-hedge-fund/props/receptions/slates")
PROP_SPORTS = {"NHL", "NBA"}
NFL_PROPS = {"Receptions", "Pass Attempts", "Pass Completions"}


def to_wide(df: pd.DataFrame) -> pd.DataFrame:
    """Long Over/Under rows -> one row per player/market/line with over_odds and under_odds."""
    d = df[df["selection"].str.lower().isin(["over", "under"])].copy()
    d["side"] = d["selection"].str.lower() + "_odds"
    keys = ["sport", "date", "game", "start_time_ET", "team", "player", "market", "line"]
    d[keys] = d[keys].fillna("")
    w = d.groupby(keys + ["side"])["odds"].first().unstack("side").reset_index()
    w = w.dropna(subset=["over_odds", "under_odds"])
    return w[keys + ["over_odds", "under_odds"]]


def main(path: str) -> None:
    df = pd.read_csv(path)
    df["sport"] = df["sport"].str.strip()
    if "selection" not in df.columns:            # older wide file: props only
        wide, other = df, pd.DataFrame()
    else:
        df["odds"] = pd.to_numeric(df["odds"], errors="coerce")
        props = df[df["sport"].isin(PROP_SPORTS) | ((df["sport"] == "NFL") & df["market"].isin(NFL_PROPS))]
        wide = to_wide(props.fillna({"team": "", "start_time_ET": ""})) if len(props) else props
        other = df.drop(props.index)
    date = str(df["date"].min())
    if len(wide):
        wide = wide.copy()
        t = pd.to_datetime(wide["start_time_ET"], format="%H:%M", errors="coerce")
        wide["start_time_ET"] = t.dt.strftime("%-I:%M %p").fillna(wide["start_time_ET"])
    nhl = wide[wide["sport"] == "NHL"] if len(wide) else wide
    if len(nhl):
        p = ROOT / f"nhl_props/odds/nhl_sog_{date}.csv"
        nhl.drop(columns=["sport", "market"]).to_csv(p, index=False)
        print("NHL", len(nhl), "lines ->", p)
    nba = wide[wide["sport"] == "NBA"] if len(wide) else wide
    if len(nba):
        p = ROOT / f"nba_props/odds/nba_{date}.csv"
        nba.drop(columns=["sport"]).to_csv(p, index=False)
        print("NBA", len(nba), "lines ->", p)
    nfl = wide[wide["sport"] == "NFL"] if len(wide) else wide
    if len(nfl) and NFL_SLATES.exists():
        p = NFL_SLATES / f"{date}_si_odds.csv"
        pd.DataFrame({"game": nfl["game"], "market": nfl["market"], "selection": nfl["player"], "line": nfl["line"],
                      "over_or_side1_dec": nfl["over_odds"], "under_or_side2_dec": nfl["under_odds"]}).to_csv(p, index=False)
        print("NFL", len(nfl), "prop lines ->", p)
    if len(other):
        tmp = ROOT / "odds_journal" / "incoming" / f"{date}.csv"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        other.to_csv(tmp, index=False)
        n = odds_journal.record(str(tmp))
        print("journal:", len(n), "selections:", n.groupby("sport").size().to_dict(), "->", odds_journal.LOG)


if __name__ == "__main__":
    main(sys.argv[1])
