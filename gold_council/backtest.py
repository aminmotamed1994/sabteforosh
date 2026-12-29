"""Walk-forward evaluation: train on the past only, forecast, then move on."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .experts import roster

TRAIN_ROWS = 500
MIN_ROWS = 200
REFIT_EVERY = 10


def outcome(table: pd.DataFrame, target: str, horizon: int) -> pd.Series:
    return table[f"close_{target}"].shift(-(horizon - 1)) - table[f"last_{target}"]


def expert_paths(table: pd.DataFrame, target: str, horizon: int) -> tuple[pd.DataFrame, pd.Series]:
    """Out-of-sample forecast of every expert for every row after the first MIN_ROWS."""
    y = outcome(table, target, horizon)
    experts, blocks = roster(table), []
    for start in range(MIN_ROWS + horizon, len(table), REFIT_EVERY):
        # Row j's outcome is known only at the close of row j + horizon - 1.
        known = slice(max(0, start - horizon + 1 - TRAIN_ROWS), start - horizon + 1)
        x_train, y_train = table.iloc[known], y.iloc[known]
        ok = y_train.notna()
        x_test = table.iloc[start:start + REFIT_EVERY]
        blocks.append(pd.DataFrame(
            {n: make().fit(x_train[ok], y_train[ok]).predict(x_test) for n, make in experts.items()},
            index=x_test.index,
        ))
    paths = pd.concat(blocks)
    return paths, y.reindex(paths.index)


def council(paths: pd.DataFrame, y: pd.Series, horizon: int, eta: float = 4.0,
            halflife: float = 120.0) -> tuple[pd.Series, pd.DataFrame]:
    """Track-record voting: an expert's vote shrinks as its recent error grows."""
    loss = paths.sub(y, axis=0).abs()
    settled = loss.shift(horizon)
    score = settled.ewm(halflife=halflife, min_periods=20).mean()
    relative = score.div(score["no_change"], axis=0) - 1
    weights = np.exp(-eta * 25 * relative).fillna(1.0)
    weights = weights.div(weights.sum(axis=1), axis=0)
    return (paths * weights).sum(axis=1), weights


def interval(center: pd.Series, y: pd.Series, vol: pd.Series, horizon: int, level: float = 0.8,
             window: int = 250, gamma: float = 0.02) -> pd.DataFrame:
    """Adaptive conformal band: widens after misses and tightens after a quiet run."""
    scale = (vol * np.sqrt(horizon)).clip(lower=1e-4)
    score = ((y - center).abs() / scale).to_numpy()
    alpha, half = 1 - level, np.full(len(y), np.nan)
    for i in range(len(y)):
        past = score[max(0, i - horizon + 1 - window):max(0, i - horizon + 1)]
        past = past[~np.isnan(past)]
        if len(past) < 40:
            continue
        settled = i - horizon
        if settled >= 0 and not np.isnan(half[settled]) and not np.isnan(score[settled]):
            miss = score[settled] * scale.iloc[settled] > half[settled]
            alpha = float(np.clip(alpha + gamma * ((1 - level) - miss), 0.02, 0.5))
        half[i] = np.quantile(past, 1 - alpha) * scale.iloc[i]
    return pd.DataFrame({"low": center - half, "high": center + half})


def chance_up(center: pd.Series, y: pd.Series, vol: pd.Series, horizon: int,
              window: int = 250) -> pd.Series:
    """P(price rises), read from the model's own recent scaled errors rather than a bell curve."""
    scale = (vol * np.sqrt(horizon)).clip(lower=1e-4)
    error = ((y - center) / scale).to_numpy()
    need = (-center / scale).to_numpy()
    out = np.full(len(y), np.nan)
    for i in range(len(y)):
        past = error[max(0, i - horizon + 1 - window):max(0, i - horizon + 1)]
        past = past[~np.isnan(past)]
        if len(past) >= 40:
            out[i] = ((past > need[i]).sum() + 1) / (len(past) + 2)
    return pd.Series(out, center.index)


def diebold_mariano(loss_a, loss_b, horizon: int) -> float:
    """Two-sided p-value for equal accuracy, with a HAC variance for overlapping horizons."""
    d = np.asarray(loss_a - loss_b, float)
    n, d0 = len(d), d - d.mean()
    lags = max(horizon - 1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    variance = d0 @ d0 / n
    for k in range(1, lags + 1):
        variance += 2 * (1 - k / (lags + 1)) * (d0[k:] @ d0[:-k]) / n
    if variance <= 0:
        return 1.0
    return float(2 * stats.t.sf(abs(d.mean()) / np.sqrt(variance / n), n - 1))


def summary(paths: pd.DataFrame, y: pd.Series, horizon: int) -> pd.DataFrame:
    ok = y.notna()
    paths, y = paths[ok], y[ok]
    loss = paths.sub(y, axis=0).abs()
    rows = {}
    for name in paths:
        moved = (y.abs() > 1e-6) & (paths[name].abs() > 1e-9)
        rows[name] = {
            "days": len(y),
            "mae_pct": 100 * loss[name].mean(),
            "gain_vs_no_change_pct": 100 * (1 - loss[name].mean() / loss["no_change"].mean()),
            "p_value": np.nan if name == "no_change"
            else diebold_mariano(loss["no_change"], loss[name], horizon),
            "direction_pct": 100 * (np.sign(paths[name]) == np.sign(y))[moved].mean(),
        }
    return pd.DataFrame(rows).T
