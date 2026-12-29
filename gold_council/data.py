"""Download, cache and clean market data.

Units inside the package are natural logs of the source quotes: rial for the
Iranian series, toman for tether, US dollars for the ounce.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CACHE = Path(__file__).resolve().parent / "cache"
TGJU = {"gold18": "geram18", "mesghal": "mesghal", "usd": "price_dollar_rl", "ounce": "ons"}
YAHOO = {"dxy": "DX-Y.NYB", "us10y": "^TNX", "silver": "SI=F", "vix": "^VIX", "spx": "^GSPC"}
HOURLY_START = 1_668_900_000  # 2022-11-20, when hourly tether/toman history begins
TEHRAN_OFFSET = 3.5  # Iran stopped using daylight saving time in 2022

# Between these labels TGJU stamps each domestic daily bar one calendar day early:
# bars exist for Fridays and never for Thursdays, and returns match 24/7 tether only
# after a +1 day shift. Older labels are ambiguous, so domestic history starts here.
MISLABELLED = (pd.Timestamp("2023-10-13"), pd.Timestamp("2025-08-06"))
DOMESTIC = ("gold18", "mesghal", "usd")

# One mesghal is 4.608 g; market "17 karat" is 705 fineness and 18 karat is 750.
MESGHAL_PER_GRAM18 = 4.608 * 0.705 / 0.750

_session = requests.Session()
_session.headers["User-Agent"] = "Mozilla/5.0"


def _get(url: str, tries: int = 3, **params):
    for attempt in range(tries):
        try:
            response = _session.get(url, params=params, timeout=60)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError):
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def _number(text: str) -> float:
    return float(re.sub(r"<[^>]+>|,", "", text))


def fetch_tgju(slug: str) -> pd.DataFrame:
    rows = _get(f"https://api.tgju.org/v1/market/indicator/summary-table-data/{slug}")["data"]
    frame = pd.DataFrame(
        [[pd.Timestamp(r[6]), *map(_number, r[:4])] for r in rows],
        columns=["date", "open", "low", "high", "close"],
    )
    return frame.drop_duplicates("date").set_index("date").sort_index()


def fetch_yahoo(symbol: str) -> pd.DataFrame:
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + requests.utils.quote(symbol)
    result = _get(url, period1=1_262_304_000, period2=int(time.time()), interval="1d")
    result = result["chart"]["result"][0]
    dates = pd.to_datetime(result["timestamp"], unit="s").normalize()
    frame = pd.DataFrame({"date": dates, "close": result["indicators"]["quote"][0]["close"]})
    return frame.dropna().drop_duplicates("date", keep="last").set_index("date")


def _hourly_wallex(symbol: str, start: int, end: int) -> list[tuple[int, float]]:
    rows, step = [], 20 * 86400
    while start < end:
        stop = min(start + step, end)
        bars = _get("https://api.wallex.ir/v1/udf/history", symbol=symbol, resolution=60,
                    **{"from": start, "to": stop})
        rows += zip(bars.get("t", []), map(float, bars.get("c", [])))
        start = stop
    return rows


def _hourly_binance(symbol: str, start: int, end: int) -> list[tuple[int, float]]:
    rows = []
    while start < end:
        bars = _get("https://data-api.binance.vision/api/v3/klines", symbol=symbol, interval="1h",
                    limit=1000, startTime=start * 1000)
        if not bars:
            break
        rows += [(b[0] // 1000, float(b[4])) for b in bars]
        start = bars[-1][0] // 1000 + 3600
    return rows


def _update_hourly(name: str, fetchers) -> None:
    path = CACHE / f"{name}.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["ts", "close"])
    now = int(time.time())
    # Re-read the last two hours: the newest cached bar may have been incomplete.
    start = int(old.ts.max()) - 7200 if len(old) else HOURLY_START
    error = None
    for fetch, symbol in fetchers:
        try:
            new = pd.DataFrame(fetch(symbol, start, now), columns=["ts", "close"])
        except requests.RequestException as exc:
            error = exc
            continue
        merged = pd.concat([old, new]) if len(old) else new
        merged.drop_duplicates("ts", keep="last").sort_values("ts").to_csv(path, index=False)
        return
    raise RuntimeError(f"no source answered for {name}: {error}")


def update() -> list[str]:
    """Refresh the cache. Returns the names that failed; their old copy stays in use."""
    CACHE.mkdir(exist_ok=True)
    jobs = {name: (lambda s=slug: fetch_tgju(s)) for name, slug in TGJU.items()}
    jobs |= {name: (lambda s=symbol: fetch_yahoo(s)) for name, symbol in YAHOO.items()}
    failed = []
    for name, job in jobs.items():
        try:
            job().to_csv(CACHE / f"{name}.csv")
        except Exception as exc:
            failed.append(f"{name}: {exc}")
    hourly = {
        "tether": [(_hourly_wallex, "USDTTMN")],
        # Wallex is the fallback because Binance is often unreachable from Iran.
        "paxg": [(_hourly_binance, "PAXGUSDT"), (_hourly_wallex, "PAXGUSDT")],
    }
    for name, fetchers in hourly.items():
        try:
            _update_hourly(name, fetchers)
        except Exception as exc:
            failed.append(f"{name}: {exc}")
    return failed


@dataclass
class Hourly:
    """Log closes of hourly bars, readable only as of a moment in time."""

    ends: np.ndarray
    values: np.ndarray

    def asof(self, epochs) -> np.ndarray:
        """Last value whose bar had already finished at each epoch."""
        i = np.searchsorted(self.ends, np.atleast_1d(epochs), side="right") - 1
        return np.where(i >= 0, self.values[np.maximum(i, 0)], np.nan)


@dataclass
class Market:
    daily: dict[str, pd.DataFrame]
    macro: pd.DataFrame
    tether: Hourly
    paxg: Hourly


def epoch(dates: pd.DatetimeIndex, tehran_hour: float) -> np.ndarray:
    seconds = (pd.DatetimeIndex(dates) - pd.Timestamp("1970-01-01")).total_seconds().to_numpy()
    return (seconds + (tehran_hour - TEHRAN_OFFSET) * 3600).astype("int64")


def frozen(frame: pd.DataFrame, tolerance: float = 3e-4) -> pd.Series:
    """Days when the quote did not really trade (war closures, long holidays)."""
    flat_range = (frame.high / frame.low - 1) < tolerance
    flat_close = frame.close.pct_change().abs() < tolerance
    return flat_range & flat_close


def repair_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Undo TGJU's early date labels, unless the source has since fixed them itself."""
    first, last = MISLABELLED
    frame = frame[frame.index >= first]
    bad = frame.index <= last
    names = frame.index[bad].day_name()
    if (names == "Friday").sum() <= (names == "Thursday").sum():
        return frame
    return frame.set_axis(frame.index.where(~bad, frame.index + pd.Timedelta(days=1)))


def load() -> Market:
    def read(name):
        frame = pd.read_csv(CACHE / f"{name}.csv", index_col=0, parse_dates=True)
        return repair_labels(frame) if name in DOMESTIC else frame

    def hourly(name):
        frame = pd.read_csv(CACHE / f"{name}.csv")
        return Hourly(frame.ts.to_numpy("int64") + 3600, np.log(frame.close.to_numpy(float)))

    macro = pd.concat({n: read(n).close for n in YAHOO}, axis=1, sort=True)
    return Market({n: read(n) for n in TGJU}, macro, hourly("tether"), hourly("paxg"))
