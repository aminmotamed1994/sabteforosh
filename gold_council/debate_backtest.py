"""Does the debate add accuracy? Replays past days with that day's headlines.

Use days after the models' training cut-off, otherwise they may remember the answer.
Run: python -m gold_council.debate_backtest [days] [model,model,model]
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

from . import backtest, data, debate, features


def main(days: int = 48, models: str = "qwen3:4b,gemma3:4b,llama3.2:3b", since="2025-10-01"):
    table = features.domestic(data.load())
    paths, y = backtest.expert_paths(table, "gold18", 1)
    center, _ = backtest.council(paths, y, 1)
    chance = backtest.chance_up(center, y, table.gold18_vol.reindex(paths.index), 1)
    sample = y[since:].dropna().index
    sample = sample[::max(1, len(sample) // days)][:days]
    previous = dict(zip(table.index[1:], table.index[:-1]))
    seats, rows = dict(zip(debate.ROLES, (models.split(",") * 3)[:3])), []
    for day in sample:
        news = debate.headlines(previous[day], day - pd.Timedelta(days=1))
        talk = debate.debate(debate.fact_sheet(table.loc[day], chance[day], news), seats)
        rows.append({"up": float(y[day] > 0), "statistics": chance[day],
                     "models_before_debate": talk["blind"], "models_after_debate": talk["final"]})
        print(day.date(), {k: v if v is None else round(v, 2) for k, v in rows[-1].items()}, flush=True)
    results = pd.DataFrame(rows).astype(float).dropna()
    errors = results.drop(columns="up").sub(results.up, axis=0) ** 2
    picks = np.random.default_rng(0).integers(0, len(errors), (5000, len(errors)))
    for name in errors:
        gap = (errors[name] - errors.statistics).to_numpy()[picks].mean(axis=1)
        low, high = np.quantile(gap, [0.025, 0.975])
        print(f"{name:22} Brier {errors[name].mean():.3f}  vs statistics 95% CI [{low:+.3f}, {high:+.3f}]")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main(*(kind(arg) for kind, arg in zip((int, str), sys.argv[1:])))
