"""Popular rivals on the same days as the council: LSTMs and the Chronos-2 foundation model.

Needs `torch` and `chronos-forecasting`; the rest of the package does not.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from .backtest import MIN_ROWS, TRAIN_ROWS, outcome


class _Net(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.lstm = nn.LSTM(width, 32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1])[:, 0]


def _train(x, y, epochs=60):
    torch.manual_seed(0)
    net = _Net(x.shape[-1])
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            nn.functional.l1_loss(net(x[batch]), y[batch]).backward()
            optimizer.step()
    return net.eval()


def lstm(table: pd.DataFrame, target: str, horizon: int, on_prices: bool,
         lookback: int = 30, refit: int = 60) -> pd.Series:
    """LSTM on min-max scaled prices (the usual tutorial recipe) or on returns."""
    last = table[f"last_{target}"]
    y = outcome(table, target, horizon)
    base = np.exp(last) if on_prices else last.diff().fillna(0) * 50
    windows = np.stack([base.shift(k) for k in range(lookback - 1, -1, -1)], axis=1)[..., None]
    out = pd.Series(np.nan, table.index)
    for start in range(MIN_ROWS + horizon, len(table), refit):
        train = np.arange(max(lookback, start - horizon + 1 - TRAIN_ROWS), start - horizon + 1)
        test = np.arange(start, min(start + refit, len(table)))
        if on_prices:
            low, high = base.iloc[train].min(), base.iloc[train].max()
            x = (windows - low) / (high - low)
            goal = (np.exp(last + y).to_numpy() - low) / (high - low)
        else:
            x, goal = windows, y.to_numpy() * 50
        tensor = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        net = _train(tensor(x[train]), tensor(goal[train]))
        with torch.no_grad():
            raw = net(tensor(x[test])).numpy()
        if on_prices:
            raw = np.log(np.maximum(raw * (high - low) + low, 1.0)) - last.iloc[test].to_numpy()
        else:
            raw = raw / 50
        out.iloc[test] = raw
    return out


def chronos(table: pd.DataFrame, target: str, horizons=(1, 5, 20), context: int = 512) -> pd.DataFrame:
    from chronos import Chronos2Pipeline

    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    last = table[f"last_{target}"]
    rows = np.arange(MIN_ROWS, len(table))
    series = [torch.tensor(np.exp(last.iloc[max(0, i + 1 - context):i + 1].to_numpy())) for i in rows]
    _, middle = pipeline.predict_quantiles(series, prediction_length=max(horizons),
                                           quantile_levels=[0.5])
    middle = np.stack([np.asarray(m).reshape(-1) for m in middle])
    columns = {h: np.log(middle[:, h - 1]) - last.iloc[rows].to_numpy() for h in horizons}
    return pd.DataFrame(columns, index=table.index[rows])


def main(since: str = "2025-10-01") -> None:
    from . import backtest, data, features

    market = data.load()
    domestic, ounce = features.domestic(market), features.ounce(market)["2023-10":]
    for table, target in ((domestic, "gold18"), (domestic, "usd"), (ounce, "ounce")):
        zero_shot = chronos(table, target)
        for horizon in (1, 5, 20):
            paths, y = backtest.expert_paths(table, target, horizon)
            paths["council"], _ = backtest.council(paths, y, horizon)
            paths["chronos2"] = zero_shot[horizon]
            paths["lstm_prices"] = lstm(table, target, horizon, on_prices=True)
            paths["lstm_returns"] = lstm(table, target, horizon, on_prices=False)
            print(f"\n{target}, {horizon} trading days ahead")
            print(backtest.summary(paths[since:], y[since:], horizon).round(3).to_string())


if __name__ == "__main__":
    main()
