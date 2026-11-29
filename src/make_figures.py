"""Two charts for the report, drawn from saved results (nothing is retrained or re-scored).

Writes reports/figures/feature_groups.png and reports/figures/top_features.png
Usage:  python src/make_figures.py      (after train_final.py)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from xgboost import Booster

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# 1. feature groups: points better than the season average
base = pd.read_csv(ROOT / "reports/model_comparison.csv").set_index("model").test_MAE["Season average so far"]
ab = pd.read_csv(ROOT / "reports/ablation_final.csv")
names = ["Season average", "Form only", "+ Matchup", "+ Usage", "+ Teammates out", "+ Position matchup"]
miss = [base] + list(ab.test_MAE)
gain = [base - m for m in miss]
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.barh(names, gain, color=["gray"] + ["#2a6fbb"] * len(ab))
ax.bar_label(bars, [f"misses by {m:.3f}" for m in miss], padding=4)
ax.invert_yaxis()
ax.set_xlim(0, max(gain) * 1.35)
ax.set(xlabel="Points per game better than the season average", title="What each group of inputs adds (2023-24)")
fig.tight_layout()
fig.savefig(FIG / "feature_groups.png", dpi=150)

# 2. top 10 features, from the saved final model
b = Booster()
b.load_model(ROOT / "app/data/model.json")
imp = pd.Series(b.get_score(importance_type="gain"))
top = (imp / imp.sum()).nlargest(10)
LABELS = {"pts_l10": "Points, last 10", "pts_szn": "Points, season avg", "pts_l5": "Points, last 5",
          "fga_l10": "Shots taken, last 10", "min_l5": "Minutes, last 5",
          "tm_out_usg": "Teammates out: usage", "usg_szn": "Usage, season",
          "tm_out_min": "Teammates out: minutes", "starter_rate_l10": "How often starting, last 10",
          "tm_out_count": "Teammates out: count"}
top.index = [LABELS.get(f, f) for f in top.index]
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.barh(top.index, top.values, color="#2a6fbb")
ax.bar_label(bars, [f"{v:.1%}" for v in top.values], padding=4)
ax.invert_yaxis()
ax.set_xlim(0, top.max() * 1.15)
ax.set(xlabel="Share of importance (gain)", title="Top 10 most important features")
fig.tight_layout()
fig.savefig(FIG / "top_features.png", dpi=150)
print(top.round(3).to_string())
