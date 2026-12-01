"""Main page: pick a player and a game, get a points prediction.

Opened through app/app.py (run `streamlit run app/app.py` from the repo root).
Layout, top to bottom:
    header + "How it works" -> inputs -> prediction card + last 10 games
    -> why + how the opponent compares (incl. his prediction against every team) -> footer
Shared colors and CSS live in app/ui.py so every page looks the same.
Everything here is read from app/data/, which src/train_final.py rewrites, so the page
updates by itself when the model is retrained.
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from ui import (BLUE, BLUE_DARK, BLUE_LIGHT, GRID, INK_2, PAST_GRAY, RED, esc, footer, html, ordinal,
                team_name)

DATA = Path(__file__).resolve().parent / "data"
POS_WORD = {"G": "guards", "F": "forwards", "C": "centers"}

# Model features grouped into plain-English reasons for the "why" section.
# Add new features to a group here; anything not listed shows up as "Other factors".
REASONS = {
    "Recent scoring": ["pts_l5", "pts_l10", "pts_szn", "fga_l10", "fta_l10", "fg3a_l10"],
    "Minutes and role": ["min_l5", "min_l10", "starter_rate_l10", "games_played_szn"],
    "Usage and shooting": ["usg_l5", "usg_l10", "usg_szn", "ts_l10"],
    "Opponent defense": ["opp_drtg_l10"],          # plus every opp_pts_allowed_* feature
    "Game pace": ["opp_pace_l10", "team_pace_l10"],
    "Home or away": ["home"],
    "Rest": ["rest_days", "b2b"],
    "Teammates out": ["tm_out_min", "tm_out_usg", "tm_out_count"],
}


def reason_for(feature):
    if feature.startswith("opp_pts_allowed"):
        return "Opponent defense"
    return next((name for name, feats in REASONS.items() if feature in feats), "Other factors")


# ---------------------------------------------------------------- data + model

@st.cache_resource
def load():
    meta = json.loads((DATA / "meta.json").read_text())
    booster = xgb.Booster()
    booster.load_model(DATA / "model.json")
    players = pd.read_csv(DATA / "player_state.csv")
    players["pos_pre"] = players.pos_pre.where(players.pos_pre.isin(list(POS_WORD)), "F")
    teams = pd.read_csv(DATA / "team_state.csv")
    teams["def_rank"] = teams.drtg_l10.rank(method="min").astype(int)                    # 1 = best defense
    teams["pace_rank"] = teams.pace_l10.rank(ascending=False, method="min").astype(int)  # 1 = fastest
    for k in POS_WORD:                                       # 1 = allows the fewest points to that position
        teams[f"pos_rank_{k}"] = teams[f"pts_allowed_{k}"].rank(method="min").astype(int)
    return meta, booster, players, teams


@st.cache_data
def load_recent():
    """Each player's last 10 games (app/data/recent_games.csv, written by train_final.py)."""
    df = pd.read_csv(DATA / "recent_games.csv").rename(
        columns={"game_date": "date", "opp": "opponent", "pts": "points", "min": "minutes"})
    df["date"] = pd.to_datetime(df["date"])
    return df


def game_row(p, own, o, home, rest, out_df):
    """Model inputs for player p against opponent row o."""
    pos = p.pos_pre
    return {**p.to_dict(), "opp_drtg_l10": o.drtg_l10, "opp_pace_l10": o.pace_l10,
            "team_pace_l10": own.pace_l10, "home": int(home), "rest_days": rest, "b2b": int(rest == 1),
            "tm_out_min": out_df.min_l10.sum(), "tm_out_usg": out_df.usg_l10.sum(),
            "tm_out_count": len(out_df),
            # points the opponent allows to guards / forwards / centers (+ the player's own position)
            **{f"opp_pts_allowed_{k}": o[f"pts_allowed_{k}"] for k in POS_WORD},
            "opp_pts_allowed_pos": o[f"pts_allowed_{pos}"],
            "opp_pts_allowed_pos_rel": o[f"pts_allowed_rel_{pos}"]}


def predict(meta, booster, row):
    X = pd.DataFrame([row]).reindex(columns=meta["features"])   # new features -> NaN, still runs
    dm = xgb.DMatrix(X)
    raw = float(booster.predict(dm)[0])
    contribs = booster.predict(dm, pred_contribs=True)[0]
    drivers = pd.Series(contribs[:-1], index=meta["features"])   # last value is the starting point
    pred = max(raw, 0.0)                                         # can't score negative points
    r = next((r for r in meta["ranges"] if r["lo"] <= pred < r["hi"]), meta["ranges"][-1])
    return pred, max(0, pred + r["q10"]), max(pred + r["q90"], pred), drivers, float(contribs[-1]), raw


def predict_every_opponent(meta, booster, p, own, teams, home, rest, out_df):
    """His prediction against all 29 other teams, same game details. Sorted best matchup first."""
    opps = teams[teams.team != p.team]
    X = pd.DataFrame([game_row(p, own, o, home, rest, out_df) for _, o in opps.iterrows()])
    preds = booster.predict(xgb.DMatrix(X.reindex(columns=meta["features"])))
    return (pd.DataFrame({"team": opps.team.values, "pred": np.clip(preds, 0, None).round(1)})
              .sort_values("pred", ascending=False).reset_index(drop=True))


def num(v, spec=".1f", fallback="–"):
    return fallback if pd.isna(v) else format(v, spec)


# ---------------------------------------------------------------- page pieces

def how_it_works(meta, about):
    trained = (f"about {round(about['facts']['train_player_games'], -4):,.0f} past player-games"
               if about else "seven past seasons of NBA box scores")
    html(f"""
    <div class="howto">
      <div class="kicker">How it works</div>
      We trained a model on {trained}, using only what's known before tipoff: the player's recent
      scoring and minutes, how much of the offense runs through him, the opponent's defense and pace,
      rest, and which teammates are sitting out. Pick a game below and it predicts his points and a
      likely range. On the {esc(meta['test_season'])} season, which it never saw while learning, it
      missed by about {meta['test_mae']:.1f} points a game.
    </div>""")


def prediction_card(p, opp, home, rest, n_out, pred, lo, hi):
    top = max(30, int(np.ceil(hi / 10) * 10))          # right end of the range bar
    pos = lambda v: f"{100 * min(max(v, 0), top) / top:.1f}%"
    where = f"vs {opp} · Home" if home else f"@ {opp} · Away"
    rest_txt = "back-to-back" if rest == 1 else f"{rest} days rest"
    out_txt = f" · {n_out} teammate{'s' if n_out > 1 else ''} out" if n_out else ""
    usg = num(p.usg_l5, ".0f")
    html(f"""
    <div class="kicker">Predicted points</div>
    <div class="pred-who">{esc(p.player)}</div>
    <div class="pred-ctx">{esc(p.team)} {where} · {rest_txt}{out_txt}</div>
    <div class="pred-big">{pred:.1f}<span>pts</span></div>
    <div class="range-track">
      <div class="range-band" style="left:{pos(lo)}; width:calc({pos(hi)} - {pos(lo)});"></div>
      <div class="range-mark" style="left:{pos(pred)};"></div>
    </div>
    <div class="range-ends"><span>0</span><span>{top}</span></div>
    <div class="range-text">Likely range: <b>{lo:.0f}–{hi:.0f} pts</b></div>
    <div class="muted">About 8 in 10 games land in this range.</div>
    <div class="stat-row">
      <div><div class="stat-label">Last 10 avg</div><div class="stat-value">{num(p.pts_l10)}</div></div>
      <div><div class="stat-label">Season avg</div><div class="stat-value">{num(p.pts_szn)}</div></div>
      <div><div class="stat-label">Usage, last 5</div><div class="stat-value">{usg}{'%' if usg != '–' else ''}</div></div>
    </div>""")


def last10_chart(games, opp, home, pred, lo, hi):
    g = games.copy()
    g["opp_label"] = [("" if h else "@") + str(o) for o, h in zip(g.opponent, g.home)]
    # x key keeps every game unique; the label shows "opponent / month/day"
    g["x"] = [f"{o}|{d.month}/{d.day}|{d:%Y%m%d}" for o, d in zip(g.opp_label, g.date)]
    nxt = pd.DataFrame({"x": [f"{'' if home else '@'}{opp}|Next|next"], "points": [round(pred, 1)],
                        "lo": [round(lo, 1)], "hi": [round(hi, 1)]})
    avg = pd.DataFrame({"avg": [g.points.mean()], "label": [f"avg {g.points.mean():.1f}"]})

    x = alt.X("x:N", sort=list(g.x) + list(nxt.x), title=None,
              scale=alt.Scale(paddingInner=0.38, paddingOuter=0.2),
              axis=alt.Axis(labelExpr="slice(split(datum.label, '|'), 0, 2)", labelAngle=0, ticks=False,
                            domainColor=GRID, labelColor=INK_2, labelFontSize=10.5, labelPadding=6))
    y_top = float(max(g.points.max(), hi)) * 1.12
    y = alt.Y("points:Q", title=None, scale=alt.Scale(domain=[0, y_top], nice=True),
              axis=alt.Axis(gridColor=GRID, domain=False, ticks=False, tickCount=5, labelColor=INK_2))

    past = alt.Chart(g).mark_bar(color=PAST_GRAY, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=x, y=y, tooltip=[alt.Tooltip("date:T", title="Date", format="%b %d, %Y"),
                           alt.Tooltip("opp_label:N", title="Opponent"),
                           alt.Tooltip("points:Q", title="Points"),
                           alt.Tooltip("minutes:Q", title="Minutes", format=".1f")])
    tip = [alt.Tooltip("points:Q", title="Predicted", format=".1f"),
           alt.Tooltip("lo:Q", title="Range low", format=".0f"),
           alt.Tooltip("hi:Q", title="Range high", format=".0f")]
    base = alt.Chart(nxt).encode(x=x)
    next_bar = base.mark_bar(color=BLUE_LIGHT, stroke=BLUE, strokeDash=[4, 3], strokeWidth=1.5,
                             cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(y=y, tooltip=tip)
    whisker = base.mark_rule(color=BLUE, strokeWidth=2).encode(y="lo:Q", y2="hi:Q", tooltip=tip)
    caps = (base.mark_tick(color=BLUE, thickness=2, size=12).encode(y="lo:Q")
            + base.mark_tick(color=BLUE, thickness=2, size=12).encode(y="hi:Q"))
    value = base.mark_text(dy=-9, color=BLUE_DARK, fontWeight="bold", fontSize=12).encode(
        y="hi:Q", text=alt.Text("points:Q", format=".1f"))
    avg_line = alt.Chart(avg).mark_rule(color=INK_2, strokeDash=[5, 4], strokeWidth=1.5).encode(y="avg:Q")
    avg_text = alt.Chart(avg).mark_text(align="left", dx=2, dy=-7, color=INK_2, fontSize=11).encode(
        x=alt.value(0), y="avg:Q", text="label:N")

    chart = alt.layer(past, next_bar, whisker, caps, value, avg_line, avg_text).properties(height=270)
    return chart.configure_view(strokeWidth=0)


def why_section(drivers, start, pred, raw, context):
    groups = drivers.groupby(drivers.index.map(reason_for)).sum()
    groups = groups.reindex(groups.abs().sort_values(ascending=False).index)
    scale = max(float(groups.abs().max()), 1e-9)
    rows = []
    for name, v in groups.items():
        width = 50 * abs(v) / scale
        if abs(v) < 0.05:
            icon, bar = '<span style="color:#c3c2b7">●</span>', ""
        elif v > 0:
            icon = f'<span style="color:{BLUE}">▲</span>'
            bar = f'<div class="fill" style="left:50%; width:{width:.1f}%; background:{BLUE}; border-radius:0 3px 3px 0"></div>'
        else:
            icon = f'<span style="color:{RED}">▼</span>'
            bar = f'<div class="fill" style="right:50%; width:{width:.1f}%; background:{RED}; border-radius:3px 0 0 3px"></div>'
        rows.append(f"""<div class="reason"><div class="icon">{icon}</div>
            <div><div class="t">{name}</div><div class="s">{esc(context.get(name, "Other model inputs"))}</div></div>
            <div class="rbar"><div class="zero"></div>{bar}</div><div class="v">{"0.0" if abs(v) < 0.05 else format(v, "+.1f")}</div></div>""")
    floor_note = ("" if raw >= 0 else f" The rows add up to {raw:.1f}; we show 0 because a player "
                  "can't score negative points.")
    html(f"""
    <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:.3rem 1rem">
      <div class="kicker">Why {pred:.1f}? The main reasons</div>
      <div class="legend"><span><span style="color:{BLUE}">▲</span> pushes it up</span>
        <span><span style="color:{RED}">▼</span> pulls it down</span></div>
    </div>
    <div class="band-row band-start"><span>Starting point: a typical player's game</span><b>{start:.1f}</b></div>
    {''.join(rows)}
    <div class="band-row band-total"><span>Predicted points</span><b>{pred:.1f}</b></div>
    <div class="small" style="margin-top:.7rem">Each row is how much that part of the model moved the
      prediction. The starting point plus every row adds up to the prediction.{floor_note}</div>""")


def track(rank, left, right):
    dots = "".join(f'<i class="{"on" if i == rank else ""}"></i>' for i in range(1, 31))
    return f'<div class="track30">{dots}</div><div class="track-ends"><span>{left}</span><span>{right}</span></div>'


def opponent_card(teams, opp, pos):
    o = teams[teams.team == opp].iloc[0]
    d, pc, pr = int(o.def_rank), int(o.pace_rank), int(o[f"pos_rank_{pos}"])
    d_word = ("one of the toughest defenses right now" if d <= 5 else "a good defense" if d <= 10
              else "about average" if d <= 20 else "a below-average defense" if d <= 25
              else "one of the easiest defenses to score on")
    p_word = ("plays fast, so more shots to go around" if pc <= 10 else "average pace" if pc <= 20
              else "plays slow, so fewer shots to go around")
    who = POS_WORD[pos]
    pos_avg = teams[f"pts_allowed_{pos}"].mean()

    html(f"""
    <div class="kicker">How the {esc(team_name(opp))} compare</div>
    <div class="muted">Last 10 games, ranked against all 30 teams.</div>
    <div class="rank-head"><span class="t">Defense</span><span class="r">{ordinal(d)} <span>of 30</span></span></div>
    {track(d, "Best", "Worst")}
    <div class="muted" style="margin-top:.35rem">Allows {o.drtg_l10:.1f} points per 100 possessions
      (league avg {teams.drtg_l10.mean():.1f}): {d_word}.</div>
    <div class="rank-head"><span class="t">Against {who}</span><span class="r">{ordinal(pr)} <span>of 30</span></span></div>
    {track(pr, "Fewest allowed", "Most")}
    <div class="muted" style="margin-top:.35rem">Gives up {o[f'pts_allowed_{pos}']:.1f} points a game to
      {who}, his position (league avg {pos_avg:.1f}).</div>
    <div class="rank-head"><span class="t">Pace</span><span class="r">{ordinal(pc)} <span>of 30</span></span></div>
    {track(pc, "Fastest", "Slowest")}
    <div class="muted" style="margin-top:.35rem">{o.pace_l10:.1f} possessions per game
      (league avg {teams.pace_l10.mean():.1f}): {p_word}.</div>""")


def every_opponent(all_opp, opp):
    """One-line summary plus a dot chart of his prediction against all 29 teams."""
    best, worst = all_opp.iloc[0], all_opp.iloc[-1]
    rank, n = int(all_opp.index[all_opp.team == opp][0]) + 1, len(all_opp)
    spread = best.pred - worst.pred
    where = ("his best matchup" if rank == 1 else "his toughest matchup" if rank == n
             else f"his {ordinal(rank)} best matchup" if rank <= n / 2
             else f"his {ordinal(n - rank + 1)} toughest matchup")
    html(f"""
    <div class="kicker" style="margin-top:1.3rem">Against every team</div>
    <div class="muted">Same game details, all {len(all_opp)} opponents: <b>{best.pred:.1f}</b> at best
      ({esc(best.team)}), <b>{worst.pred:.1f}</b> at worst ({esc(worst.team)}). {esc(opp)} is
      {where}. {"The opponent only moves this by about " + format(spread, ".1f") +
      " points; his own form matters far more." if spread < 3 else ""}</div>""")
    with st.expander(f"See his prediction against all {len(all_opp)} teams"):
        d = all_opp.assign(sel=all_opp.team == opp, label=all_opp.team.map(team_name))
        lo, hi = float(d.pred.min()), float(d.pred.max())
        pad = max(0.5, (hi - lo) * 0.15)
        y = alt.Y("team:N", sort=list(d.team), title=None,
                  axis=alt.Axis(ticks=False, domain=False, labelColor=INK_2, labelFontSize=11,
                                labelOverlap=False))
        x = alt.X("pred:Q", title="Predicted points", scale=alt.Scale(domain=[lo - pad, hi + pad], zero=False),
                  axis=alt.Axis(gridColor=GRID, domain=False, ticks=False, tickCount=5, labelColor=INK_2,
                                titleColor=INK_2, titleFontWeight="normal"))
        tip = [alt.Tooltip("label:N", title="Opponent"), alt.Tooltip("pred:Q", title="Predicted", format=".1f")]
        base = alt.Chart(d).encode(x=x, y=y, tooltip=tip)
        dots = base.mark_circle(opacity=1).encode(
            color=alt.condition("datum.sel", alt.value(BLUE), alt.value(PAST_GRAY)),
            size=alt.condition("datum.sel", alt.value(150), alt.value(60)))
        label = base.transform_filter("datum.sel").mark_text(align="left", dx=10, color=BLUE_DARK,
                                                             fontWeight="bold", fontSize=12).encode(
            text=alt.Text("pred:Q", format=".1f"))
        st.altair_chart(alt.layer(dots, label).properties(height=19 * len(d) + 30)
                        .configure_view(strokeWidth=0))
        st.caption("Blue = the opponent you picked. Sorted from easiest to toughest matchup.")


# ---------------------------------------------------------------- page

meta, booster, players, teams = load()
about_path = DATA / "about.json"
about = json.loads(about_path.read_text()) if about_path.exists() else None

html('<div class="eyebrow">NBA Points Predictor · Eclipse Analytics, Group E</div>')
st.title("How many points will he score?", anchor=False)
how_it_works(meta, about)

# Inputs
by_scoring = players.sort_values("pts_szn", ascending=False)
team_of = dict(zip(by_scoring.player, by_scoring.team))
names = by_scoring.player.tolist()
c1, c2 = st.columns(2)
player = c1.selectbox("Player", names, index=names.index("LeBron James") if "LeBron James" in names else 0,
                      format_func=lambda n: f"{n} · {team_of[n]}",
                      help="Sorted by scoring average. Start typing to search.")
p = players[players.player == player].iloc[0]
opps = sorted(teams.team[teams.team != p.team], key=team_name)
default_opp = "BOS" if "BOS" in opps else opps[0]
opp = c2.selectbox("Opponent", opps, index=opps.index(default_opp),
                   format_func=lambda t: f"{team_name(t)} ({t})")

c3, c4, c5 = st.columns([1, 1, 2])
home = c3.segmented_control("Where", ["Home", "Away"], default="Home") != "Away"
rest = c4.slider("Days of rest", 1, 5, 2, help="1 = second game of a back-to-back")
mates = players[(players.team == p.team) & (players.player != player) & (players.min_l10 >= 20)]
out = c5.multiselect("Teammates sitting out", sorted(mates.player),
                     placeholder="Nobody, full rotation" if len(mates) else "No regular teammates listed",
                     help="Regular teammates (20+ minutes a game lately) who won't play.",
                     key=f"out_{player}")          # clears when you switch players
out_df = mates[mates.player.isin(out)]

# Prediction
own, o = teams[teams.team == p.team].iloc[0], teams[teams.team == opp].iloc[0]
row = game_row(p, own, o, home, rest, out_df)
pred, lo, hi, drivers, start, raw = predict(meta, booster, row)
recent = load_recent()
games = recent[recent.player_id == p.player_id].sort_values("date").tail(10)

st.write("")
left, right = st.columns([1, 1.7], gap="medium")
with left.container(border=True):
    prediction_card(p, opp, home, rest, len(out_df), pred, lo, hi)
with right.container(border=True):
    html(f"""<div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:.3rem 1rem">
      <div class="kicker">Last {len(games) if 0 < len(games) < 10 else 10} games</div>
      <div class="legend"><span><span class="sw" style="background:{PAST_GRAY}"></span>Points</span>
        <span><span class="sw-line"></span>Average</span>
        <span><span class="sw" style="background:{BLUE_LIGHT}; outline:1.5px dashed {BLUE}"></span>Next game (predicted)</span>
      </div></div>""")
    if len(games):
        st.altair_chart(last10_chart(games, opp, home, pred, lo, hi))
        st.caption("Hover over a bar for minutes and the date." if len(games) >= 5 else
                   f"Only {len(games)} game{'s' if len(games) > 1 else ''} on record, so treat this "
                   "prediction with extra caution.")
    else:
        st.info("No recent games on record for this player.")

pos = p.pos_pre
context = {
    "Recent scoring": f"{num(p.pts_l10)} pts a game over his last 10, {num(p.pts_szn)} on the season",
    "Minutes and role": f"{num(p.min_l10)} minutes a game lately; started "
                        f"{round(p.starter_rate_l10 * min(10, p.games_played_szn))} of his last "
                        f"{int(min(10, p.games_played_szn))}",
    "Usage and shooting": (f"Uses {num(p.usg_l10, '.0f')}% of his team's plays when he's on the floor "
                           f"(season: {num(p.usg_szn, '.0f')}%)") if pd.notna(p.usg_l10)
                          else "Not enough games yet to measure his share of plays",
    "Opponent defense": f"{team_name(opp)} allow {o.drtg_l10:.1f} points per 100 possessions lately "
                        f"({ordinal(o.def_rank)} best of 30) and {o[f'pts_allowed_{pos}']:.1f} a game "
                        f"to {POS_WORD[pos]}",
    "Game pace": f"{team_name(opp)}: {o.pace_l10:.1f} possessions a game ({ordinal(o.pace_rank)} fastest); "
                 f"{p.team}: {own.pace_l10:.1f}",
    "Home or away": "Playing at home" if home else "Playing on the road",
    "Rest": "Second night of a back-to-back" if rest == 1 else f"{rest} days of rest",
    "Teammates out": f"{', '.join(out)} out, so more shots to go around" if out
                     else "Full rotation available, no extra shots to pick up",
}

st.write("")
left2, right2 = st.columns([1.7, 1], gap="medium")
with left2.container(border=True):
    why_section(drivers, start, pred, raw, context)
with right2.container(border=True):
    opponent_card(teams, opp, pos)
    every_opponent(predict_every_opponent(meta, booster, p, own, teams, home, rest, out_df), opp)

footer(meta)
