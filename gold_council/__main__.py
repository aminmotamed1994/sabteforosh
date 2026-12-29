"""python -m gold_council {update,forecast,backtest,score}"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from . import backtest as bt
from . import data, debate, features

JOURNAL = data.CACHE / "journal.jsonl"
TEHRAN = timezone(timedelta(hours=data.TEHRAN_OFFSET))
HORIZONS = {1: "next trading day", 5: "5 trading days", 20: "20 trading days"}
GRADED_NEEDED = 60
# Only day-ahead gold and dollar forecasts beat "no change" on the untouched test period.
PROVEN = {("gold18", 1), ("mesghal", 1), ("usd", 1)}


def _fill_today(market: data.Market) -> None:
    """TGJU posts the mesghal close hours before the 18k and dollar ones; bridge the gap."""
    mesghal, gold, usd = (market.daily[n] for n in ("mesghal", "gold18", "usd"))
    day = mesghal.index[-1]
    if gold.index[-1] < day:
        gold.loc[day] = mesghal.loc[day] / data.MESGHAL_PER_GRAM18
    if usd.index[-1] < day:
        try:
            url = "https://api.tgju.org/v1/market/indicator/today-table-data/price_dollar_rl"
            ticks = [data._number(r[0]) for r in data._get(url)["data"]]
            usd.loc[day] = [ticks[-1], min(ticks), max(ticks), ticks[0]]
        except (requests.RequestException, ValueError, KeyError, IndexError):
            gold.drop(index=day, inplace=True, errors="ignore")


def _target_day(now: datetime) -> tuple[pd.Timestamp, float]:
    """Next close to forecast, and the current time in hours relative to its midnight."""
    today = pd.Timestamp(now.date())
    trading = today.day_name() != "Friday" and now.hour < features.CLOSE_HOUR
    target = today if trading else features.next_trading_day(today)
    hour = (now.replace(tzinfo=None) - target.to_pydatetime()).total_seconds() / 3600
    return target, math.floor(hour)


def _forecast(table: pd.DataFrame, target: str, horizon: int) -> dict:
    paths, y = bt.expert_paths(table, target, horizon)
    center, weights = bt.council(paths, y, horizon)
    vol = table[f"{target}_vol"].reindex(paths.index)
    band = bt.interval(center, y, vol, horizon)
    chance = bt.chance_up(center, y, vol, horizon)
    last = table[f"last_{target}"].iloc[-1]
    price = lambda change: float(np.exp(last + change))
    return {"last": price(0), "mid": price(center.iloc[-1]), "low": price(band.low.iloc[-1]),
            "high": price(band.high.iloc[-1]), "p_up": float(chance.iloc[-1]),
            "votes": weights.iloc[-1].round(2).to_dict()}


def _journal() -> pd.DataFrame:
    if not JOURNAL.exists():
        return pd.DataFrame()
    return pd.DataFrame(json.loads(line) for line in JOURNAL.read_text().splitlines())


def _graded(market: data.Market) -> pd.DataFrame:
    """Day-ahead gold forecasts whose day has closed, one per day (the latest issued)."""
    log = _journal()
    if log.empty:
        return log
    log["day"] = pd.to_datetime(log.day)
    log = log.drop_duplicates("day", keep="last").set_index("day")
    log["close"] = market.daily["gold18"].close.reindex(log.index)
    log = log.dropna(subset=["close"])
    return log.assign(up=(log.close > log["last"]).astype(float))


def agent_weight(graded: pd.DataFrame) -> float:
    """Share of the debate in P(up). It stays zero until the agents have earned it."""
    if "p_agents" not in graded:
        return 0.0
    seen = graded.dropna(subset=["p_agents", "p_up"])
    if len(seen) < GRADED_NEEDED:
        return 0.0
    options = np.linspace(0, 0.5, 11)
    brier = [((w * seen.p_agents + (1 - w) * seen.p_up - seen.up) ** 2).mean() for w in options]
    return float(options[int(np.argmin(brier))])


def cmd_forecast(args) -> None:
    if not args.offline:
        for problem in data.update():
            print("warning: could not refresh", problem)
    market = data.load()
    _fill_today(market)
    now = datetime.now(TEHRAN)
    day, hour = _target_day(now)
    table = features.domestic(market, hour, live_day=day)
    ounce = features.ounce(market, live=True)["2020":]
    print(f"Issued {now:%Y-%m-%d %H:%M} Tehran, target close {day:%a %Y-%m-%d}\n")
    result = {}
    rows = [("gold18", "18k gold, gram (toman)", table, 0.1),
            ("mesghal", "17k gold, mesghal (toman)", None, 0.1),
            ("usd", "US dollar (toman)", table, 0.1),
            ("ounce", "World gold, ounce (USD)", ounce, 1.0)]
    for horizon, label in HORIZONS.items():
        print(f"{label}\n{'':28}{'last':>14}{'middle':>14}{'80% low':>14}{'80% high':>14}{'P(up)':>8}")
        for name, title, source, unit in rows:
            if name == "mesghal":
                gold = result["gold18", horizon]
                f = {k: gold[k] * (1 if k == "p_up" else data.MESGHAL_PER_GRAM18)
                     for k in ("last", "mid", "low", "high", "p_up")}
            else:
                f = result[name, horizon] = _forecast(source, name, horizon)
            digits = 2 if name == "ounce" else 0
            cells = "".join(f"{f[k] * unit:>14,.{digits}f}" for k in ("last", "mid", "low", "high"))
            chance = f"{f['p_up']:.0%}" if (name, horizon) in PROVEN else "-"
            print(f"{title:28}{cells}{chance:>8}")
        print()
    print("P(up) is '-' where no method has beaten 'no change'; use only the range there.\n")
    entry = {"issued": now.isoformat(timespec="minutes"), "day": str(day.date()), "hour": hour,
             **{k: result["gold18", 1][k] for k in ("last", "mid", "low", "high", "p_up")}}
    if args.debate:
        entry |= _run_debate(args, market, table, now, entry["p_up"])
    with JOURNAL.open("a") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _run_debate(args, market, table, now, p_up: float) -> dict:
    models = (args.models.split(",") * 3)[:3]
    seats = dict(zip(debate.ROLES, models))
    news = debate.headlines(table.index[-2], now.date(), now)
    if args.news:
        news = [line.strip() for line in open(args.news, encoding="utf-8") if line.strip()] + news
    talk = debate.debate(debate.fact_sheet(table.iloc[-1], p_up, news[:12]), seats)
    if talk["final"] is None:
        print("The agents gave no usable answer. Is Ollama running, and are the models pulled?")
        return {}
    for role, answer in talk["second"].items():
        if answer:
            print(f"[{role} / {seats[role]}] P(up)={answer['p_up']:.0%}  {answer['evidence']}")
    weight = agent_weight(_graded(market))
    blended = weight * talk["final"] + (1 - weight) * p_up
    print(f"Agents: {talk['final']:.0%} | statistics: {p_up:.0%} | agents' vote: {weight:.0%} "
          f"| final P(18k up) = {blended:.0%}")
    return {"p_agents": talk["final"], "p_agents_blind": talk["blind"]}


def cmd_score(args) -> None:
    graded = _graded(data.load())
    if graded.empty:
        print("No forecast has reached its closing day yet.")
        return
    inside = ((graded.close >= graded.low) & (graded.close <= graded.high)).mean()
    error = lambda column: 100 * (np.log(graded[column]) - np.log(graded.close)).abs().mean()
    print(f"{len(graded)} days | error {error('mid'):.2f}% vs no-change {error('last'):.2f}% "
          f"| inside the 80% band {inside:.0%} | Brier {((graded.p_up - graded.up) ** 2).mean():.3f}")
    print(f"Agents' vote: {agent_weight(graded):.0%} (needs {GRADED_NEEDED} graded debates to exceed 0%)")


def cmd_backtest(args) -> None:
    market = data.load()
    tables = {"gold18": features.domestic(market, args.hour), "usd": None,
              "ounce": features.ounce(market)["2020":]}
    tables["usd"] = tables["gold18"]
    for name, table in tables.items():
        for horizon in HORIZONS:
            paths, y = bt.expert_paths(table, name, horizon)
            paths["council"], _ = bt.council(paths, y, horizon)
            print(f"\n{name}, {HORIZONS[horizon]}, from {args.since}")
            print(bt.summary(paths[args.since:], y[args.since:], horizon).round(3).to_string())


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(prog="gold_council")
    commands = parser.add_subparsers(required=True)
    commands.add_parser("update", help="refresh cached data").set_defaults(
        run=lambda args: print("\n".join(data.update()) or "all sources refreshed"))
    forecast = commands.add_parser("forecast", help="forecast and record it in the journal")
    forecast.add_argument("--offline", action="store_true", help="use cached data only")
    forecast.add_argument("--debate", action="store_true", help="let local models argue via Ollama")
    forecast.add_argument("--models", default="qwen3:4b,gemma3:4b,llama3.2:3b",
                          help="one to three Ollama models, comma separated")
    forecast.add_argument("--news", help="text file with one extra headline per line")
    forecast.set_defaults(run=cmd_forecast)
    commands.add_parser("score", help="grade past forecasts").set_defaults(run=cmd_score)
    test = commands.add_parser("backtest", help="walk-forward test against rivals")
    test.add_argument("--since", default="2025-10-01")
    test.add_argument("--hour", type=float, default=10.0, help="issue hour, Tehran time")
    test.set_defaults(run=cmd_backtest)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
