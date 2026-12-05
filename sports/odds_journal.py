"""What-could-have-been journal for markets without a model yet: MLB, soccer, tennis and NFL 1st-drive outcomes.

    python -m sports.odds_journal record <long_odds.csv>   # usually called by sports.split_odds
    python -m sports.odds_journal grade                    # settle finished events
    python -m sports.odds_journal report                   # what won and what lost

Every selection the book offered is logged with its price and the book's no-vig probability, then graded
from free results feeds (MLB Stats API; ESPN for soccer, tennis and NFL drives) and scored at a flat $10.
This shows which kinds of bets beat the book (favourites vs longshots, home vs away, overs vs unders, by
league) before any model exists. Log: sports/odds_journal/lines_log.csv
"""
from __future__ import annotations

import difflib
import json
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent / "odds_journal"
LOG = ROOT / "lines_log.csv"
CACHE = ROOT / "cache"
ESPN = "https://site.api.espn.com/apis/site/v2/sports"
SOCCER_LEAGUES = ["eng.1", "eng.2", "esp.1", "ita.1", "ger.1", "fra.1", "usa.1", "uefa.champions", "uefa.europa",
                  "uefa.europa.conf", "ned.1", "por.1", "sco.1", "mex.1", "bra.1", "arg.1", "eng.fa", "eng.league_cup"]
COLS = ["sport", "league", "date", "game", "start_time_ET", "team", "player", "market", "line", "selection", "odds"]


# ------------------------------------------------------------------ helpers

def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(fc|cf|afc|sc|ac|ssc|club|de|the)\b", " ", s)
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def sim(a, b) -> float:
    if " | " in str(b):   # several names for one team: best match wins
        return max(sim(a, x) for x in str(b).split(" | "))
    ini = lambda x: "".join(w if len(w) <= 2 else w[0] for w in re.sub(r"[^a-z ]", " ", str(x).lower()).split())
    if str(b).replace(" ", "").lower() == ini(a) or str(a).replace(" ", "").lower() == ini(b):
        return 0.95   # LAFC <-> Los Angeles FC
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if a in b or b in a or set(a.split()) == set(b.split()):
        return 0.95
    last_a, last_b = a.split()[-1], b.split()[-1]
    s = difflib.SequenceMatcher(None, a, b).ratio()
    return max(s, 0.85 if last_a == last_b and len(last_a) > 3 else 0)


def get_json(url: str) -> dict:
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return r.json()


def split_game(game: str):
    for sep in (" @ ", " vs ", " v ", " - "):
        if sep in game:
            a, b = game.split(sep, 1)
            return a.strip(), b.strip()
    return game, ""


# ------------------------------------------------------------------ record

def record(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[COLS].copy()
    df["line"] = pd.to_numeric(df["line"], errors="coerce")
    df["odds"] = pd.to_numeric(df["odds"], errors="coerce")
    df = df.dropna(subset=["odds"])
    df = df[df["odds"] > 1]
    key = ["date", "game", "market", "player"]
    # group the selections of one market: totals/props by line, everything else together
    df["_line_key"] = np.where(df["selection"].str.lower().isin(["over", "under"]), df["line"].astype(str), "")
    df["book_p"] = 1 / df["odds"]
    df["_team_key"] = np.where(df["market"].str.contains("drive", case=False), df["team"].fillna(""), "")
    grp = df.fillna({"player": ""}).groupby(key + ["_line_key", "_team_key"])
    df["fair_p"] = df["book_p"] / grp["book_p"].transform("sum")
    df["n_outcomes"] = grp["odds"].transform("size")
    df = df.drop(columns=["_line_key", "_team_key"]).assign(result=None, actual=None, flat_profit=np.nan)
    log = pd.read_csv(LOG, dtype={"result": "object", "actual": "object"}) if LOG.exists() else pd.DataFrame()
    if len(log):
        log = log[~log["date"].isin(df["date"].unique()) | ~log["sport"].isin(df["sport"].unique())]
    ROOT.mkdir(parents=True, exist_ok=True)
    pd.concat([log, df], ignore_index=True).to_csv(LOG, index=False)
    return df


# ------------------------------------------------------------------ results feeds

@lru_cache(None)
def soccer_events(date: str) -> list[dict]:
    out = []
    for lg in SOCCER_LEAGUES:
        for d in {date, (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")}:
            try:
                js = get_json(f"{ESPN}/soccer/{lg}/scoreboard?dates={d.replace('-', '')}")
            except Exception:
                continue
            for e in js.get("events", []):
                c = e["competitions"][0]
                if not c["status"]["type"].get("completed"):
                    continue
                t = {x["homeAway"]: x for x in c["competitors"]}
                names = lambda x: " | ".join(filter(None, {x["team"].get(k) for k in
                                                          ("displayName", "shortDisplayName", "name", "location", "abbreviation")}))
                out.append({"home": names(t["home"]), "away": names(t["away"]),
                            "hs": int(t["home"]["score"]), "as": int(t["away"]["score"]), "league": lg})
    return out


@lru_cache(None)
def tennis_events(date: str) -> list[dict]:
    out = []
    for tour in ("atp", "wta"):
        for d in {date, (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")}:
            try:
                js = get_json(f"{ESPN}/tennis/{tour}/scoreboard?dates={d.replace('-', '')}")
            except Exception:
                continue
            for e in js.get("events", []):
                for g in e.get("groupings", []):
                    for c in g.get("competitions", []):
                        if not c["status"]["type"].get("completed") or len(c.get("competitors", [])) != 2:
                            continue
                        ps = []
                        for x in c["competitors"]:
                            name = x.get("athlete", {}).get("displayName") or x.get("roster", {}).get("displayName", "")
                            games = sum(int(s.get("value", 0)) for s in x.get("linescores", []))
                            ps.append({"name": name, "winner": bool(x.get("winner")), "games": games})
                        retired = "ret" in json.dumps(c.get("notes", "")).lower()
                        out.append({"p": ps, "retired": retired})
    return out


@lru_cache(None)
def mlb_games(date: str) -> list[dict]:
    js = get_json(f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&date={date}&hydrate=linescore")
    out = []
    for d in js.get("dates", []):
        for g in d["games"]:
            if g["status"]["abstractGameState"] != "Final":
                continue
            out.append({"pk": g["gamePk"], "home": g["teams"]["home"]["team"]["name"],
                        "away": g["teams"]["away"]["team"]["name"],
                        "hs": g["teams"]["home"].get("score", 0), "as": g["teams"]["away"].get("score", 0)})
    return out


@lru_cache(None)
def mlb_strikeouts(pk: int) -> dict[str, int]:
    box = get_json(f"https://statsapi.mlb.com/api/v1/game/{pk}/boxscore")
    ks = {}
    for side in ("home", "away"):
        t = box["teams"][side]
        for pid in t.get("pitchers", []):
            p = t["players"][f"ID{pid}"]
            ks[p["person"]["fullName"]] = int(p["stats"]["pitching"].get("strikeOuts", 0))
    return ks


@lru_cache(None)
def nfl_first_drives(date: str) -> list[dict]:
    out = []
    js = get_json(f"{ESPN}/football/nfl/scoreboard?dates={date.replace('-', '')}")
    for e in js.get("events", []):
        if not e["competitions"][0]["status"]["type"].get("completed"):
            continue
        s = get_json(f"{ESPN}/football/nfl/summary?event={e['id']}")
        first = {}
        for d in s.get("drives", {}).get("previous", []):
            first.setdefault(d["team"]["displayName"], d.get("result") or d.get("displayResult") or "")
        out.append(first)
    return out


def drive_cat(text: str) -> str:
    t = str(text).lower()
    if "other" in t:
        return "other"
    if "miss" in t or "blocked fg" in t:
        return "missed fg"
    if "punt" in t:
        return "punt"
    if "touchdown" in t or t in ("td",) or t.endswith(" td"):
        return "touchdown"
    if "field goal" in t or t == "fg":
        return "field goal"
    if "safety" in t:
        return "safety"
    if any(k in t for k in ("int", "fumble", "turnover", "downs")):
        return "turnover"
    if "half" in t or "game" in t:
        return "end of half"
    return t


# ------------------------------------------------------------------ grading

def _match(game: str, events: list[dict], a_key="away", h_key="home"):
    x, y = split_game(game)
    best, score = None, 0.0
    for e in events:
        s1 = min(sim(x, e[a_key]), sim(y, e[h_key]))
        s2 = min(sim(x, e[h_key]), sim(y, e[a_key]))
        s = max(s1, s2)
        if s > score:
            best, score = e, s
    return best if score >= 0.6 else None


def _side(sel: str, e: dict):
    if sel.strip().lower() in ("draw", "tie", "x"):
        return "draw"
    return "home" if sim(sel, e["home"]) >= sim(sel, e["away"]) else "away"


def settle(r) -> tuple[str, str] | None:
    """Returns (result, actual) or None if not settled yet."""
    sport, mkt, sel = r["sport"], str(r["market"]).lower(), str(r["selection"])
    line = r["line"]
    ou = sel.lower() in ("over", "under")

    def ou_result(x):
        if x == line:
            return "push"
        return "win" if (x > line) == (sel.lower() == "over") else "loss"

    if sport == "Soccer":
        e = _match(r["game"], soccer_events(r["date"]))
        if not e:
            return None
        hs, as_ = e["hs"], e["as"]
        actual = f"{hs}-{as_}"
        if "both teams" in mkt:
            yes = hs > 0 and as_ > 0
            return ("win" if (sel.lower().startswith("y") == yes) else "loss"), actual
        if ou:
            return ou_result(hs + as_), actual
        side = _side(sel, e)
        res = "home" if hs > as_ else "away" if as_ > hs else "draw"
        return ("win" if side == res else "loss"), actual
    if sport == "MLB":
        e = _match(r["game"], mlb_games(r["date"]))
        if not e:
            return None
        hs, as_ = e["hs"], e["as"]
        if "strikeout" in mkt:
            ks = mlb_strikeouts(e["pk"])
            name = max(ks, key=lambda n: sim(n, r["player"]), default=None)
            if name is None or sim(name, r["player"]) < 0.8:
                return "void", "did not pitch"
            return ou_result(ks[name]), str(ks[name])
        actual = f"{as_}-{hs}"
        if ou:
            return ou_result(hs + as_), actual
        side = _side(sel, e)
        mine, other = (hs, as_) if side == "home" else (as_, hs)
        if "run line" in mkt or "spread" in mkt or "handicap" in mkt:
            d = mine + line - other
            return ("push" if d == 0 else "win" if d > 0 else "loss"), actual
        return ("win" if mine > other else "loss"), actual
    if sport == "Tennis":
        x, y = split_game(r["game"])
        evs = [{"away": t["p"][0]["name"], "home": t["p"][1]["name"], "t": t} for t in tennis_events(r["date"])]
        e = _match(r["game"], evs)
        if not e:
            return None
        t = e["t"]
        if t["retired"]:
            return "void", "retired"
        total = t["p"][0]["games"] + t["p"][1]["games"]
        if ou:
            return ou_result(total), str(total)
        who = max(t["p"], key=lambda p: sim(sel, p["name"]))
        return ("win" if who["winner"] else "loss"), f"{total} games"
    if sport == "NFL" and "drive" in mkt:
        for first in nfl_first_drives(r["date"]):
            team = max(first, key=lambda n: sim(n, r["team"]), default=None)
            if team and sim(team, r["team"]) >= 0.8:
                got, want = drive_cat(first[team]), drive_cat(sel)
                hit = got not in ("punt", "touchdown", "field goal") if want == "other" else want == got
                return ("win" if hit else "loss"), got
        return None
    return None


def grade() -> None:
    log = pd.read_csv(LOG, dtype={"result": "object", "actual": "object"})
    todo = log["result"].isna() & (pd.to_datetime(log["date"]) < pd.Timestamp.now().normalize())
    for i in log.index[todo]:
        try:
            out = settle(log.loc[i])
        except Exception as ex:      # one bad feed must not stop the rest
            print("could not settle", log.at[i, "game"], log.at[i, "market"], ex)
            continue
        if out is None:
            continue
        res, actual = out
        log.at[i, "result"], log.at[i, "actual"] = res, actual
        log.at[i, "flat_profit"] = 10 * (log.at[i, "odds"] - 1) if res == "win" else -10.0 if res == "loss" else 0.0
    log.to_csv(LOG, index=False)
    g = log["result"]
    print("graded:", int(g.isin(["win", "loss", "push", "void"]).sum()), "open:", int(g.isna().sum()))


# ------------------------------------------------------------------ report

def kind(r) -> str:
    s = str(r["selection"]).lower()
    if s in ("over", "under", "yes", "no", "draw"):
        return s
    if "drive" in str(r["market"]).lower():
        return drive_cat(s)
    x, y = split_game(r["game"])
    if r["sport"] == "Tennis":
        return "player"
    return "away" if sim(s, x) >= sim(s, y) else "home"


def report() -> None:
    pd.set_option("display.width", 200)
    g = pd.read_csv(LOG, dtype={"result": "object", "actual": "object"})
    g = g[g["result"].isin(["win", "loss"])].copy()
    if g.empty:
        print("nothing graded yet")
        return
    g["won"] = g["result"] == "win"
    g["kind"] = g.apply(kind, axis=1)
    g["price"] = pd.cut(g["odds"], [1, 1.4, 1.7, 2.0, 2.5, 3.5, 6, 1000],
                        labels=["<1.40", "1.40-1.70", "1.70-2.00", "2.00-2.50", "2.50-3.50", "3.50-6", "6+"])

    def t(by):
        x = g.groupby(by, observed=True).agg(sides=("won", "size"), win_rate=("won", "mean"),
                                             fair_p=("fair_p", "mean"), flat_net=("flat_profit", "sum"))
        x["roi%"] = 100 * x["flat_net"] / (10 * x["sides"])
        return x.round(3)
    print(f"===== Odds journal: {len(g)} graded selections =====")
    print("\nBy sport, market and selection type\n", t(["sport", "market", "kind"]).to_string())
    print("\nBy price (favourites vs longshots)\n", t(["sport", "price"]).to_string())
    print("\nBy league\n", t(["sport", "league"]).to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "record":
        print(len(record(sys.argv[2])), "selections recorded")
    elif cmd == "grade":
        grade()
    elif cmd == "report":
        report()
