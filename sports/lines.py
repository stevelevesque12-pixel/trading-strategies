"""What-could-have-been log: every line in every odds file, both sides, priced and graded.

    python -m sports.lines record nhl sports/nhl_props/odds/nhl_sog_2026-12-01.csv
    python -m sports.lines record nba sports/nba_props/odds/nba_2026-12-01.csv
    python -m sports.lines backfill     # every saved odds file not yet in the log
    python -m sports.lines grade        # fill results for finished games
    python -m sports.lines report       # what works and what doesn't

Each line is priced only with games played BEFORE its slate date, so backfilled days are as honest as
live ones. Every side is scored at a flat $10 so any filter (edge, market, side, line, picked or not)
can be tested after the fact. Logs: sports/{nhl,nba}_props/lines_log.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LOGS = {"nhl": ROOT / "nhl_props/lines_log.csv", "nba": ROOT / "nba_props/lines_log.csv"}
ODDS = {"nhl": ROOT / "nhl_props/odds", "nba": ROOT / "nba_props/odds"}
PAPER = {"nhl": ROOT / "nhl_props/paper_bets.csv", "nba": ROOT / "nba_props/paper_bets.csv"}
STAT = {"nhl": "sog", "nba": None}


def _before(df: pd.DataFrame, date: str) -> pd.DataFrame:
    return df[df["date"] < pd.Timestamp(date)]


def price_nhl(odds_csv: str) -> pd.DataFrame:
    from .nhl_props.data import load_games
    from .nhl_props.model import Params, prob_over, walk_forward
    from .nhl_props.paper import slate_date
    from .nhl_props.slate import match_players, parse_odds
    date = slate_date(odds_csv)
    games, skaters, goalies = load_games()
    games, skaters = _before(games, date), _before(skaters, date)
    goalies = goalies[goalies["game_id"].isin(games["game_id"])]
    p = Params()
    eng, _, _ = walk_forward(games, skaters, goalies, p)
    odds = match_players(parse_odds(odds_csv), eng)
    rows = []
    for r in odds.itertuples():
        if r.player_id is None or pd.isna(r.player_id):   # no history: still log the line, unpriced
            rows.append({"date": date, "game": f"{r.away}@{r.home}", "team": r.team, "player": r.player,
                         "player_id": np.nan, "pos": "", "market": "shots", "type": r.type, "side": r.side,
                         "line": float(r.line), "odds": float(r.odds), "proj": np.nan, "gp": 0, "model_p": np.nan})
            continue
        info = eng.player_info[r.player_id]
        is_home = r.team == r.home
        pr = eng.project_skater(r.player_id, info["pos"], r.away if is_home else r.home, is_home)
        p_over = prob_over(r.line, pr["mean"], p.skater_size)
        rows.append({"date": date, "game": f"{r.away}@{r.home}", "team": r.team, "player": r.player,
                     "player_id": int(r.player_id), "pos": info["pos"], "market": "shots", "type": r.type,
                     "side": r.side, "line": float(r.line), "odds": float(r.odds), "proj": round(pr["mean"], 2),
                     "gp": pr["gp"], "model_p": p_over if r.side == "Over" else 1 - p_over})
    return pd.DataFrame(rows)


def price_nba(odds_csv: str) -> pd.DataFrame:
    from .nba_props.data import load_games
    from .nba_props.model import Engine, Params, prob_over, season_of, walk_forward
    from .nba_props.paper import name_key, read_odds
    odds = read_odds(odds_csv)
    date = str(odds["date"].min())
    games, players = load_games()
    games, players = _before(games, date), _before(players, date)
    eng, _ = walk_forward(games, players, Params())
    season = season_of(odds["start_utc"].min().tz_convert("America/New_York"))
    by_key = {(name_key(i["name"]), i["team"]): pid for pid, i in eng.info.items()}
    rows = []
    for r in odds.itertuples():
        pid = team = None
        for t in (r.home, r.away):
            if (name_key(r.player), t) in by_key:
                pid, team = by_key[(name_key(r.player), t)], t
                break
        if pid is None:   # no history: still log the line, unpriced
            for side, o in (("Over", r.over_odds), ("Under", r.under_odds)):
                rows.append({"date": date, "game": f"{r.away}@{r.home}", "team": np.nan, "player": r.player,
                             "player_id": np.nan, "pos": "", "market": r.stat, "type": "two_way", "side": side,
                             "line": float(r.line), "odds": float(o), "proj": np.nan, "gp": 0, "model_p": np.nan})
            continue
        info = eng.info[pid]
        pr = Engine.project(eng, pid, info["pos"], r.away if team == r.home else r.home, season)
        mean = pr[f"mean_{r.stat}"]
        p_over = prob_over(float(r.line), mean, eng.p.size[r.stat])
        for side, o, pp in (("Over", r.over_odds, p_over), ("Under", r.under_odds, 1 - p_over)):
            rows.append({"date": date, "game": f"{r.away}@{r.home}", "team": team, "player": r.player,
                         "player_id": pid, "pos": info["pos"], "market": r.stat, "type": "two_way",
                         "side": side, "line": float(r.line), "odds": float(o), "proj": round(mean, 2),
                         "gp": pr["gp"], "model_p": pp})
    return pd.DataFrame(rows)


def _finish(sport: str, res: pd.DataFrame) -> pd.DataFrame:
    res["book_p"] = 1 / res["odds"]
    tw = res["type"] == "two_way"
    key = [res["player_id"], res["market"], res["line"]]
    res.loc[tw, "fair_book_p"] = res.loc[tw, "book_p"] / res[tw].groupby(key)["book_p"].transform("sum")
    res["edge"] = res["model_p"] * res["odds"] - 1
    paper = pd.read_csv(PAPER[sport])
    mk = "stat" if sport == "nba" else None
    paper["side"], paper["line"] = paper["bet"].str.split().str[0], paper["bet"].str.split().str[1].astype(float)
    paper["market"] = paper[mk] if mk else "shots"
    tag = paper[["date", "player_id", "market", "side", "line"]].assign(picked=True)
    res = res.merge(tag, on=["date", "player_id", "market", "side", "line"], how="left")
    res["picked"] = res["picked"].fillna(False).astype(bool)
    return res.assign(result=None, actual=np.nan, flat_profit=np.nan)


def record(sport: str, odds_csv: str) -> pd.DataFrame:
    res = _finish(sport, price_nhl(odds_csv) if sport == "nhl" else price_nba(odds_csv))
    log_path = LOGS[sport]
    log = pd.read_csv(log_path, dtype={"result": "object"}) if log_path.exists() else pd.DataFrame()
    if len(log) and len(res):
        log = log[log["date"] != res["date"].iloc[0]]   # re-recording a day replaces it
    log = pd.concat([log, res], ignore_index=True)
    log.to_csv(log_path, index=False)
    return res


def backfill() -> None:
    for sport, folder in ODDS.items():
        done = set(pd.read_csv(LOGS[sport])["date"]) if LOGS[sport].exists() else set()
        for f in sorted(folder.glob("*.csv")):
            day = f.stem.split("_")[-1]
            if day in done:
                continue
            n = len(record(sport, str(f)))
            print(f"{sport} {day}: {n} sides")


def grade() -> None:
    from .nba_props.data import load_games as nba_games
    from .nhl_props.data import load_games as nhl_games
    for sport, path in LOGS.items():
        if not path.exists():
            continue
        log = pd.read_csv(path, dtype={"result": "object"})
        todo = log["result"].isna()
        if not todo.any():
            continue
        if sport == "nhl":
            games, box, _ = nhl_games()
            box = box.rename(columns={"toi": "played"})
        else:
            games, box = nba_games()
            box = box.rename(columns={"min": "played"})
        box["d"] = box["date"].dt.strftime("%Y-%m-%d")
        games["d"] = games["date"].dt.strftime("%Y-%m-%d")
        played_teams = set(zip(games["d"], games["home"])) | set(zip(games["d"], games["away"]))
        b = box.set_index(["d", "player_id"]).sort_index()
        for i in log.index[todo]:
            r = log.loc[i]
            teams = [r["team"]] if isinstance(r["team"], str) else r["game"].split("@")
            if not any((r["date"], t) in played_teams for t in teams):
                continue
            pid = r["player_id"]
            if pd.isna(pid):   # unpriced line: find the player by name in that game's box score
                from .nba_props.paper import name_key
                day = box[(box["d"] == r["date"]) & box["team"].isin(r["game"].split("@"))]
                hit = day[day["name"].map(name_key) == name_key(r["player"])]
                if hit.empty:
                    log.loc[i, ["result", "flat_profit"]] = ["void", 0.0]
                    continue
                pid = hit["player_id"].iloc[0]
            key = (r["date"], pid)
            if key not in b.index or b.loc[key, "played"].max() <= 0:
                log.loc[i, ["result", "flat_profit"]] = ["void", 0.0]
                continue
            col = "sog" if sport == "nhl" else r["market"]
            actual = float(b.loc[key, col].max())  # noqa: lexsort warning is harmless
            won = actual > r["line"] if r["side"] == "Over" else actual < r["line"]
            log.loc[i, ["result", "actual", "flat_profit"]] = ["win" if won else "loss", actual,
                                                              10 * (r["odds"] - 1) if won else -10.0]
        log.to_csv(path, index=False)
        print(sport, "graded:", int((log["result"].isin(["win", "loss"])).sum()), "open:", int(log["result"].isna().sum()))


def table(g: pd.DataFrame, by) -> pd.DataFrame:
    out = g.groupby(by, observed=True).agg(sides=("result", "size"), win_rate=("won", "mean"),
                                           model_p=("model_p", "mean"), book_p=("fair_book_p", "mean"),
                                           flat_net=("flat_profit", "sum"))
    out["roi%"] = 100 * out["flat_net"] / (10 * out["sides"])
    return out.round(3)


def report() -> None:
    pd.set_option("display.width", 200)
    for sport, path in LOGS.items():
        if not path.exists():
            continue
        log = pd.read_csv(path, dtype={"result": "object"})
        g = log[log["result"].isin(["win", "loss"])].copy()
        if g.empty:
            continue
        g["won"] = g["result"] == "win"
        g["edge_bucket"] = pd.cut(g["edge"], [-1, -0.05, 0, 0.03, 0.06, 0.10, 0.15, 10],
                                  labels=["<-5%", "-5-0%", "0-3%", "3-6%", "6-10%", "10-15%", ">15%"])
        print(f"\n===== {sport.upper()}: {len(g)} graded sides, {g['date'].nunique()} slates =====")
        print("\nBy side and market\n", table(g, ["market", "side"]).to_string())
        print("\nBy model edge (does a bigger edge win more?)\n", table(g, ["edge_bucket"]).to_string())
        print("\nBy side and edge\n", table(g, ["side", "edge_bucket"]).to_string())
        print("\nPicked by the system vs not (edge > 0 only)\n", table(g[g["edge"] > 0], ["picked"]).to_string())
        print("\nBy line\n", table(g, ["market", "line", "side"]).to_string())


def _graded(sport: str) -> pd.DataFrame:
    log = pd.read_csv(LOGS[sport], dtype={"result": "object"})
    g = log[log["result"].isin(["win", "loss"])].copy()
    g["won"] = g["result"] == "win"
    away, home = g["game"].str.split("@").str[0], g["game"].str.split("@").str[1]
    g["opp"] = home.where(g["team"] == away, away)
    return g


def winners_losers(n: int = 6) -> None:
    """Which kinds of bets won and which lost: every slice with enough sides, ranked by flat $10 return."""
    pd.set_option("display.width", 200)
    for sport in LOGS:
        if not LOGS[sport].exists():
            continue
        g = _graded(sport)
        slices = {"market/side/line": (["market", "side", "line"], 60), "position/side": (["pos", "side"], 60),
                  "player's team/side": (["team", "side"], 40), "opponent/side": (["opp", "side"], 40),
                  "player/side": (["player", "side"], 8)}
        print(f"\n===== {sport.upper()}: what won and what lost ({len(g)} graded sides) =====")
        for name, (by, min_n) in slices.items():
            t = table(g, by)
            t = t[t["sides"] >= min_n].sort_values("roi%", ascending=False)
            if t.empty:
                continue
            print(f"\n-- {name} (at least {min_n} sides) --\nWON MOST\n{t.head(n).to_string()}\nLOST MOST\n{t.tail(n).iloc[::-1].to_string()}")


def day(date: str) -> None:
    """One slate: every system pick with its result, plus the day's biggest surprises among all lines."""
    pd.set_option("display.width", 200)
    for sport in LOGS:
        if not LOGS[sport].exists():
            continue
        g = _graded(sport)
        d = g[g["date"] == date]
        if d.empty:
            continue
        cols = ["game", "player", "market", "side", "line", "odds", "model_p", "actual", "result", "flat_profit"]
        print(f"\n===== {sport.upper()} {date}: {len(d)} graded sides, all lines {d['flat_profit'].sum():+.2f} at $10 each =====")
        p = d[d["picked"]]
        if len(p):
            print(f"System picks: {int(p['won'].sum())}-{int((~p['won']).sum())}, {p['flat_profit'].sum():+.2f}\n",
                  p[cols].round(3).to_string(index=False))
        print("\nBest-paying winners of the day\n", d[d["won"]].nlargest(5, "odds")[cols].round(3).to_string(index=False))
        print("\nModel's worst misses (highest model chance that lost)\n",
              d[~d["won"]].nlargest(5, "model_p")[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "winners":
        winners_losers()
    elif cmd == "day":
        day(sys.argv[2])
    if cmd == "record":
        print(len(record(sys.argv[2], sys.argv[3])), "sides recorded")
    elif cmd == "backfill":
        backfill()
    elif cmd == "grade":
        grade()
    elif cmd == "report":
        report()
