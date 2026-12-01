"""One journal of every pick the systems make, whether or not real money went on it.

    python -m sports.journal            # summary
    python -m sports.journal --csv out  # also write the full journal to out

Each pick gets a `decision`:
  real       - the user placed it (stake and profit from the real-bet logs, summed if placed twice)
  skipped    - Claude advised against it (reason in sports/decisions.csv)
  paper      - paper-only by rule (e.g. all NBA since 2026-11-19, NBA rebounds since 2026-11-12)
  not taken  - recommended for real money but the user didn't place it
Every pick is also scored at a flat $10, so taken and untaken picks can be compared on the same footing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DECISIONS = ROOT / "decisions.csv"   # date,sport,player_id,market,bet,decision,reason
NBA_PAPER_ONLY_FROM = "2026-11-19"
NBA_REB_PAPER_ONLY_FROM = "2026-11-12"


def _real(path: Path, keys: list[str]) -> pd.DataFrame:
    r = pd.read_csv(path, dtype={"result": "object"})
    r["profit"] = pd.to_numeric(r["profit"], errors="coerce")
    return r.groupby(keys, as_index=False).agg(real_stake=("stake", "sum"), real_profit=("profit", "sum"),
                                               real_odds=("odds", "first"))


def nhl() -> pd.DataFrame:
    p = pd.read_csv(ROOT / "nhl_props/paper_bets.csv", dtype={"result": "object"})
    p = p.merge(_real(ROOT / "nhl_props/real_bets.csv", ["date", "player_id", "bet"]),
                on=["date", "player_id", "bet"], how="left")
    p["sport"], p["market"], p["actual"] = "NHL", "shots", p["sog"]
    return p


def nba() -> pd.DataFrame:
    p = pd.read_csv(ROOT / "nba_props/paper_bets.csv", dtype={"result": "object"})
    p = p.merge(_real(ROOT / "nba_props/real_bets.csv", ["date", "player_id", "stat", "bet"]),
                on=["date", "player_id", "stat", "bet"], how="left")
    p["sport"], p["market"] = "NBA", p["stat"]
    paper = (p["date"] >= NBA_PAPER_ONLY_FROM) | ((p["stat"] == "reb") & (p["date"] >= NBA_REB_PAPER_ONLY_FROM))
    p["rule_paper"] = paper & p["real_stake"].isna()
    return p


def journal() -> pd.DataFrame:
    cols = ["date", "sport", "game", "player", "player_id", "market", "bet", "odds", "adj_p", "result", "actual",
            "profit", "real_stake", "real_profit", "rule_paper"]
    j = pd.concat([nhl(), nba()], ignore_index=True)
    j["rule_paper"] = j["rule_paper"].fillna(False).astype(bool)
    j = j[cols].rename(columns={"profit": "flat_profit", "adj_p": "model_p"})
    j["decision"] = "not taken"
    j.loc[j["rule_paper"], "decision"] = "paper"
    j["reason"] = ""
    if DECISIONS.exists():
        d = pd.read_csv(DECISIONS, dtype=str).fillna("")
        d["player_id"] = d["player_id"].astype(int)
        j = j.merge(d.rename(columns={"decision": "d2", "reason": "r2"}),
                    on=["date", "sport", "player_id", "market", "bet"], how="left")
        has = j["d2"].notna() & (j["d2"] != "")
        j.loc[has, "decision"], j.loc[has, "reason"] = j.loc[has, "d2"], j.loc[has, "r2"]
        j = j.drop(columns=["d2", "r2"])
    j.loc[j["real_stake"].notna(), "decision"] = "real"
    return j.drop(columns="rule_paper").sort_values(["date", "sport", "game"]).reset_index(drop=True)


def summary(j: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = j[j["result"].isin(["win", "loss"])]
    out = g.groupby(by).agg(bets=("result", "size"), wins=("result", lambda s: (s == "win").sum()),
                            expected=("model_p", "sum"), flat_net=("flat_profit", "sum"),
                            real_staked=("real_stake", "sum"), real_net=("real_profit", "sum"))
    out["flat_roi%"] = 100 * out["flat_net"] / (10 * out["bets"])
    open_ = j[~j["result"].isin(["win", "loss", "void"])].groupby(by).size().rename("open")
    return out.join(open_, how="outer").fillna(0).round(2)


if __name__ == "__main__":
    j = journal()
    pd.set_option("display.width", 200)
    print("By sport\n", summary(j, ["sport"]).to_string(), "\n")
    print("By decision (did skipping / not taking help?)\n", summary(j, ["sport", "decision"]).to_string(), "\n")
    print("By market\n", summary(j, ["sport", "market"]).to_string())
    if "--csv" in sys.argv:
        out = sys.argv[sys.argv.index("--csv") + 1]
        j.to_csv(out, index=False)
        print("\nwrote", out)
