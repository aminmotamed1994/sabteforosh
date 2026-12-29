"""Point-in-time feature tables. Every column is known when the forecast is issued."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Market, epoch, frozen

GRAM18_FROM_OUNCE = np.log(0.750 / 31.1034768)
CLOSE_HOUR = 20.0
LIGHTHOUSE = ["gold_gap", "usd_gap", "paxg_move", "tether_move"]


def _trailing_median(series: pd.Series, days: int = 20) -> pd.Series:
    return series.rolling(days, min_periods=10).median()


def next_trading_day(day: pd.Timestamp) -> pd.Timestamp:
    day = day + pd.Timedelta(days=1)
    return day + pd.Timedelta(days=1) if day.day_name() == "Friday" else day


def domestic(market: Market, issue_hour: float = 10.0, live_day=None) -> pd.DataFrame:
    """One row per target trading day, using what is known at `issue_hour` Tehran time.

    `issue_hour` is relative to midnight of the target day, so -3 means 21:00 the
    evening before. `last_*` are the previous closes and `close_*` the outcomes.
    `live_day` appends a row for a day that has no close yet.
    """
    gold, usd = market.daily["gold18"], market.daily["usd"]
    dead = frozen(gold) | frozen(usd).reindex(gold.index, fill_value=False)
    close = pd.DataFrame({"gold18": np.log(gold.close), "usd": np.log(usd.close)}).dropna()
    close = close[~dead.reindex(close.index, fill_value=False)]
    if live_day is not None:
        close = close[close.index < live_day]
        close.loc[pd.Timestamp(live_day)] = np.nan

    at_close = epoch(close.index, CLOSE_HOUR)
    at_issue = epoch(close.index, issue_hour)
    tether_close = pd.Series(market.tether.asof(at_close), close.index)
    paxg_close = pd.Series(market.paxg.asof(at_close), close.index)
    tether_now = pd.Series(market.tether.asof(at_issue), close.index)
    paxg_now = pd.Series(market.paxg.asof(at_issue), close.index)

    # How far each closed market normally sits from its 24/7 shadow.
    normal_gold = _trailing_median(tether_close + paxg_close - close.gold18).shift(1)
    normal_usd = _trailing_median(tether_close - close.usd).shift(1)

    last = close.shift(1)
    table = pd.DataFrame(index=close.index)
    table["gold_gap"] = tether_now + paxg_now - last.gold18 - normal_gold
    table["usd_gap"] = tether_now - last.usd - normal_usd
    table["tether_move"] = tether_now - tether_close.shift(1)
    table["paxg_move"] = paxg_now - paxg_close.shift(1)
    for name in ("gold18", "usd"):
        step = close[name].diff().shift(1)
        table[f"{name}_r1"] = step
        table[f"{name}_r5"] = step.rolling(5).sum()
        table[f"{name}_r20"] = step.rolling(20).sum()
        table[f"{name}_vol"] = step.rolling(20).std()
    ounce = np.log(market.daily["ounce"].close)
    ounce_last = ounce.reindex(close.index, method="ffill").shift(1)
    premium = last.gold18 - last.usd - ounce_last - GRAM18_FROM_OUNCE
    table["premium"] = premium - _trailing_median(premium, 60)
    table["days_closed"] = close.index.to_series().diff().dt.days
    for name in ("gold18", "usd"):
        table[f"last_{name}"], table[f"close_{name}"] = last[name], close[name]
    return table.iloc[21:]


def ounce(market: Market, live: bool = False) -> pd.DataFrame:
    """One row per weekday close; the forecast is issued after the previous close."""
    close = np.log(market.daily["ounce"].close)["2012":]
    close = close[close.index.day_of_week < 5]
    if live:
        close.loc[close.index[-1] + pd.offsets.BDay(1)] = np.nan
    table = pd.DataFrame(index=close.index)
    step = close.diff().shift(1)
    table["ounce_r1"], table["ounce_r5"] = step, step.rolling(5).sum()
    table["ounce_r20"], table["ounce_vol"] = step.rolling(20).sum(), step.rolling(20).std()
    macro = market.macro.reindex(close.index, method="ffill").shift(1)
    for name in macro:
        change = macro[name].diff() / 100 if name == "us10y" else np.log(macro[name]).diff()
        table[f"{name}_r1"], table[f"{name}_r5"] = change, change.rolling(5).sum()
    table["last_ounce"], table["close_ounce"] = close.shift(1), close
    return table.iloc[21:]


def inputs(table: pd.DataFrame) -> list[str]:
    return [c for c in table if not c.startswith(("last_", "close_"))]
