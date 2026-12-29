import json

import numpy as np
import pandas as pd
import pytest

from gold_council import __main__ as cli
from gold_council import backtest, data, debate, features


def bars(index, close, wiggle=0.004):
    close = pd.Series(close, index, dtype=float)
    return pd.DataFrame({"open": close, "low": close * (1 - wiggle),
                         "high": close * (1 + wiggle), "close": close})


@pytest.fixture
def market():
    """Tehran prices follow the 24/7 shadow at 20:00, so the shadow should predict them."""
    rng = np.random.default_rng(0)
    days = pd.date_range("2024-01-01", periods=420)
    ends = np.arange(data.epoch(days[[0]], 0)[0], data.epoch(days[[-1]], 24)[0], 3600)
    tether = data.Hourly(ends, np.log(60_000) + np.cumsum(rng.normal(0, 0.002, len(ends))))
    paxg = data.Hourly(ends, np.log(2_000) + np.cumsum(rng.normal(0, 0.002, len(ends))))
    open_days = days[days.day_name() != "Friday"]
    at_close = data.epoch(open_days, features.CLOSE_HOUR)
    usd = np.exp(tether.asof(at_close)) * 10
    gold = usd * np.exp(paxg.asof(at_close)) * 0.75 / 31.1034768
    weekdays = days[days.day_of_week < 5]
    ounce = np.exp(paxg.asof(data.epoch(weekdays, 25)))
    macro = pd.DataFrame({n: 100.0 for n in data.YAHOO}, weekdays)
    daily = {"gold18": bars(open_days, gold), "usd": bars(open_days, usd),
             "mesghal": bars(open_days, gold * data.MESGHAL_PER_GRAM18),
             "ounce": bars(weekdays, ounce)}
    return data.Market(daily, macro, tether, paxg)


def test_labels_are_shifted_only_while_the_source_is_wrong():
    true_days = pd.date_range("2024-01-01", "2025-09-30")
    true_days = true_days[true_days.day_name() != "Friday"]
    early = true_days - pd.Timedelta(days=1)
    published = early.where(early <= data.MISLABELLED[1], true_days)
    broken = bars(published, np.arange(len(published)) + 1.0)
    fixed = data.repair_labels(broken)
    assert (fixed.index == true_days).all()
    healthy = bars(true_days, np.arange(len(true_days)) + 1.0)
    assert (data.repair_labels(healthy).index == true_days).all()


def test_hourly_never_reads_an_unfinished_bar():
    series = data.Hourly(np.array([3600, 7200]), np.array([1.0, 2.0]))
    assert series.asof([7199])[0] == 1.0
    assert series.asof([7200])[0] == 2.0
    assert np.isnan(series.asof([10])[0])


def test_features_do_not_change_when_the_future_does(market):
    before = features.domestic(market)
    day = before.index[200]
    issue = data.epoch(pd.DatetimeIndex([day]), 10)[0]
    for name in ("gold18", "usd", "mesghal", "ounce"):
        market.daily[name].loc[market.daily[name].index >= day] *= 1.5
    for series in (market.tether, market.paxg):
        series.values[series.ends > issue] += 1.0
    after = features.domestic(market)
    columns = features.inputs(before)
    pd.testing.assert_series_equal(before.loc[day, columns], after.loc[day, columns])


def test_experts_never_train_on_unsettled_outcomes(market):
    table = features.domestic(market)
    paths, _ = backtest.expert_paths(table, "gold18", 5)
    poisoned = table.copy()
    cut = paths.index[backtest.REFIT_EVERY]
    poisoned.loc[poisoned.index >= cut, "close_gold18"] += 5
    again, _ = backtest.expert_paths(poisoned, "gold18", 5)
    first = slice(None, paths.index[backtest.REFIT_EVERY - 1])
    pd.testing.assert_frame_equal(paths[first], again[first])


def test_lighthouse_wins_when_the_shadow_leads(market):
    paths, y = backtest.expert_paths(features.domestic(market), "gold18", 1)
    table = backtest.summary(paths, y, 1)
    assert table.loc["lighthouse", "gain_vs_no_change_pct"] > 10
    assert table.loc["lighthouse", "p_value"] < 0.01


def test_band_covers_about_eighty_percent():
    rng = np.random.default_rng(1)
    index = pd.date_range("2020-01-01", periods=1500)
    y = pd.Series(rng.standard_t(4, 1500) * 0.01, index)
    band = backtest.interval(y * 0, y, y * 0 + 0.01, 1).dropna()
    actual = y.reindex(band.index)
    assert 0.76 < ((actual >= band.low) & (actual <= band.high)).mean() < 0.84


@pytest.mark.parametrize("now, day, hour", [
    ("2026-12-30 09:30", "2026-12-30", 9),
    ("2026-12-30 21:00", "2026-12-31", -3),
    ("2026-12-31 21:00", "2027-01-02", -27),
    ("2027-01-01 12:00", "2027-01-02", -12),
])
def test_target_day_skips_friday(now, day, hour):
    moment = pd.Timestamp(now, tz=cli.TEHRAN).to_pydatetime()
    assert cli._target_day(moment) == (pd.Timestamp(day), hour)


def test_agents_get_no_vote_until_they_earn_one():
    up = np.tile([1.0, 0.0], 50)
    good = pd.DataFrame({"up": up, "p_up": 0.5, "p_agents": np.where(up == 1, 0.9, 0.1)})
    bad = good.assign(p_agents=1 - good.p_agents)
    assert cli.agent_weight(good.head(cli.GRADED_NEEDED - 1)) == 0
    assert cli.agent_weight(good) == 0.5
    assert cli.agent_weight(bad) == 0


def test_debate_hides_numbers_and_survives_a_broken_model(monkeypatch):
    prompts = []

    class Reply:
        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": self.content}}

    def post(url, json, timeout):
        prompts.append(json["messages"][1]["content"])
        if json["model"] == "broken":
            return Reply("not json")
        return Reply('{"evidence": "tether jumped", "p_up": 73}')

    monkeypatch.setattr(debate.requests, "post", post)
    talk = debate.debate("FACTS", {"currency": "a", "bullion": "b", "skeptic": "broken"})
    assert talk["blind"] == talk["final"] == 0.73
    assert talk["second"]["skeptic"] is None
    assert "tether jumped" in prompts[-1] and "p_up=0.73" not in prompts[-1]


def test_journal_is_graded_against_real_closes(tmp_path, monkeypatch, market):
    gold = market.daily["gold18"].close
    row = {"day": str(gold.index[-1].date()), "last": gold.iloc[-1] * 0.99, "mid": gold.iloc[-1],
           "low": 1, "high": 1e12, "p_up": 0.7}
    future = {**row, "day": "2030-01-01"}
    journal = tmp_path / "journal.jsonl"
    journal.write_text("\n".join(map(json.dumps, [row, future])))
    monkeypatch.setattr(cli, "JOURNAL", journal)
    graded = cli._graded(market)
    assert len(graded) == 1 and graded.up.iloc[0] == 1
