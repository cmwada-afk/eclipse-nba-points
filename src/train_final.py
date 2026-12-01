"""Train the model the website uses and export everything the app needs.

Trains XGBoost on 2015-16 .. 2022-23, measures error on 2023-24 (honest
prediction ranges), then writes small files into app/data/:

  model.json          the trained model
  meta.json           feature list, test MAE, error ranges by prediction size
  player_state.csv    each active player's form going into his NEXT game
  team_state.csv      each team's recent defense / pace going into its next game

Usage:  python src/train_final.py      (after build_features.py)
"""
import json
import matplotlib
matplotlib.use("Agg")  # lets it save images without opening a window
import matplotlib.pyplot as plt
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

from build_features import GROUPS, add_position_labels

ROOT = Path(__file__).resolve().parents[1]
PROC, APP = ROOT / "data" / "processed", ROOT / "app" / "data"
FIG = ROOT / "reports" / "figures"
TIERS = ["Bench", "Role player", "Starter", "Star"]

TRAIN = ["2015-16", "2016-17", "2017-18", "2018-19", "2019-20", "2020-21", "2021-22"]
VALID, TEST = ["2022-23"], ["2023-24"]
FEATURES = [f for g in GROUPS.values() for f in g]


# settings picked on 2022-23 by tune_models.py; starter settings if it hasn't been run
PARAMS = {"max_depth": 6, "learning_rate": 0.03, "min_child_weight": 20}
if (ROOT / "reports" / "best_params.json").exists():
    PARAMS = json.loads((ROOT / "reports" / "best_params.json").read_text())["xgboost"]


def train(d):
    tr, va, te = (d[d.season.isin(s)] for s in (TRAIN, VALID, TEST))
    m = XGBRegressor(n_estimators=3000, subsample=0.8, colsample_bytree=0.8,
                     objective="reg:absoluteerror", early_stopping_rounds=100,
                     tree_method="hist", n_jobs=-1, random_state=42, **PARAMS)
    m.fit(tr[FEATURES], tr.pts, eval_set=[(va[FEATURES], va.pts)], verbose=False)
    pred = np.clip(m.predict(te[FEATURES]), 0, None)
    mae = mean_absolute_error(te.pts, pred)

    # 80% range: how far off the model was on 2023-24, grouped by prediction size
    res = pd.DataFrame({"pred": pred, "err": te.pts.values - pred})
    edges = [0, 5, 10, 15, 20, 25, 100]
    res["bin"] = pd.cut(res.pred, edges, right=False)
    ranges = [{"lo": float(b.left), "hi": float(b.right),
               "q10": float(g.err.quantile(0.10)), "q90": float(g.err.quantile(0.90))}
              for b, g in res.groupby("bin", observed=True)]
    keep = ["player_id", "player", "team", "opp", "game_date", "season", "pts", "pts_szn", "min_l10"]
    out = te[[c for c in keep if c in te.columns]].copy()
    out["pred"] = pred
    return m, mae, ranges, out


def lastn(s, n):
    return s.tail(n).mean()


def player_state(p):
    """Rolling stats INCLUDING each player's most recent game = his form going into the next one."""
    season = p.season.max()
    g = p[(p.season == season) & (p.played == 1)].sort_values("game_date").copy()
    g.loc[g["min"] < 5, ["usg", "ts"]] = np.nan
    rows = []
    for pid, s in g.groupby("player_id"):
        if len(s) < 5:
            continue
        last = s.iloc[-1]
        rows.append({
            "player_id": pid, "player": last.player, "team": last.team, "team_id": last.team_id,
            "last_game": last.game_date.date().isoformat(),
            "pts_l5": lastn(s.pts, 5), "pts_l10": lastn(s.pts, 10), "pts_szn": s.pts.mean(),
            "min_l5": lastn(s["min"], 5), "min_l10": lastn(s["min"], 10),
            "fga_l10": lastn(s.fga, 10), "fta_l10": lastn(s.fta, 10), "fg3a_l10": lastn(s.fg3a, 10),
            "starter_rate_l10": lastn(s.starter, 10), "games_played_szn": len(s),
            "usg_l5": lastn(s.usg, 5), "usg_l10": lastn(s.usg, 10), "ts_l10": lastn(s.ts, 10),
            "usg_szn": s.usg.mean(),
        })
    out = pd.DataFrame(rows)
    return out.merge(next_position(p), on="player_id", how="left").round(3)


def labeled_games(p):
    """Played games with pos_lbl (position used to bucket points), same rule as build_features."""
    g = p[p.played == 1].sort_values(["player_id", "game_date"]).copy()
    return add_position_labels(g)


def next_position(p):
    """pos_pre going into the NEXT game: most common listed position over the player's starts
    in his last 40 played games (latest game included); no starts -> "F"."""
    g = p[p.played == 1].sort_values(["player_id", "game_date"])
    last40 = g.groupby("player_id").tail(40)
    starts = last40[last40.position.isin(["G", "F", "C"])]
    top = (starts.groupby(["player_id", "position"]).size().unstack(fill_value=0)
           .reindex(columns=["G", "F", "C"], fill_value=0).idxmax(axis=1))
    ids = g.player_id.unique()
    return pd.DataFrame({"player_id": ids, "pos_pre": top.reindex(ids).fillna("F").values})


def pos_allowed_state(p):
    """Points each defense allowed to G / F / C over its last 10 games (latest included), and the
    same minus the league average over the last 60 game days -- mirrors pts_allowed_by_position."""
    g = labeled_games(p)
    a = (g.groupby(["game_id", "opp_team_id", "game_date", "pos_lbl"])["pts"].sum()
          .unstack(fill_value=0).reindex(columns=["G", "F", "C"], fill_value=0).reset_index()
          .rename(columns={"opp_team_id": "team_id"}).sort_values("game_date"))
    out = a.groupby("team_id")[["G", "F", "C"]].apply(lambda x: x.tail(10).mean())
    lg = a.groupby("game_date")[["G", "F", "C"]].mean().tail(60).mean()
    res = pd.DataFrame(index=out.index)
    for k in "GFC":
        res[f"pts_allowed_{k}"] = out[k]
        res[f"pts_allowed_rel_{k}"] = out[k] - lg[k]
    return res.reset_index()


def team_state(t, p):
    season = t.season.max()
    s = t[t.season == season].sort_values("game_date")
    out = s.groupby(["team_id", "team"]).agg(
        drtg_l10=("drtg", lambda x: x.tail(10).mean()),
        pace_l10=("pace", lambda x: x.tail(10).mean())).reset_index()
    return out.merge(pos_allowed_state(p), on="team_id", how="left").round(2)

def recent_games(p, keep_ids, n=10):
    g = p[(p.played == 1) & p.player_id.isin(keep_ids)].sort_values("game_date")
    out = g.groupby("player_id").tail(n)
    out = out.sort_values(["player_id", "game_date"], ascending=[True, False])
    out = out[["player_id", "player", "team", "game_date", "opp", "home", "pts", "min"]].copy()
    out["game_date"] = out.game_date.dt.date.astype(str)
    return out

def save_figures(tp):
    """Saves reports/figures/predicted_vs_actual.png and avg_miss_by_player_type.png"""
    FIG.mkdir(parents=True, exist_ok=True)

    # 1. predicted vs actual
    s = tp.sample(min(len(tp), 4000), random_state=0)
    top = float(max(s.pred.max(), s.pts.max())) + 2
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(s.pred, s.pts, s=8, alpha=0.25)
    ax.plot([0, top], [0, top], "r--", label="perfect prediction")
    ax.set(xlabel="Predicted points", ylabel="Actual points", xlim=(0, top), ylim=(0, top),
           title=f"Predicted vs actual points ({TEST[0]}, sample of {len(s):,} games)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "predicted_vs_actual.png", dpi=150)
    plt.close(fig)

    # 2. average miss by player type (same tiers as the accuracy page)
    d = tp.copy()
    d["miss"] = (d.pts - d.pred).abs()
    d["base_miss"] = (d.pts - d.pts_szn).abs()
    d["type"] = pd.cut(d.pts_szn, [-1, 8, 15, 22, 100], labels=TIERS)
    bt = (d.groupby("type", observed=True)
            .agg(games=("pts", "size"), model=("miss", "mean"), base=("base_miss", "mean"))
            .reindex(TIERS))
    x = np.arange(len(bt))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    b1 = ax.bar(x - 0.2, bt.model, 0.4, label="Our model")
    b2 = ax.bar(x + 0.2, bt.base, 0.4, label="Season average")
    ax.bar_label(b1, fmt="%.2f", fontsize=8)
    ax.bar_label(b2, fmt="%.2f", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}\n({int(n):,} games)" for t, n in zip(bt.index, bt.games)])
    ax.set(ylabel="Average miss (points)", title=f"Average miss by player type ({TEST[0]})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "avg_miss_by_player_type.png", dpi=150)
    plt.close(fig)

def main():
    APP.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "model_table.csv")
    m, mae, ranges, tp = train(d)
    m.save_model(APP / "model.json")
    tp.round(3).to_csv(APP / "test_predictions.csv", index=False)
    save_figures(tp)

    p = pd.read_csv(PROC / "player_game_logs.csv", parse_dates=["game_date"])
    t = pd.read_csv(PROC / "team_game_logs.csv", parse_dates=["game_date"])
    ps, ts = player_state(p), team_state(t, p)
    ps.to_csv(APP / "player_state.csv", index=False)
    ts.to_csv(APP / "team_state.csv", index=False)
    rg = recent_games(p, ps.player_id)
    rg.to_csv(APP / "recent_games.csv", index=False)

    meta = {"features": FEATURES, "test_mae": round(float(mae), 3), "test_season": TEST[0],
            "data_through": str(p.game_date.max().date()), "ranges": ranges, "params": PARAMS}
    (APP / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"test MAE {mae:.3f} | {len(ps)} players, {len(ts)} teams -> {APP}")


if __name__ == "__main__":
    main()
