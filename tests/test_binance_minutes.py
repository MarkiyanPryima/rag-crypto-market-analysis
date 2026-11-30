import numpy as np
import pandas as pd

from crypto_rag.ingestion.binance_minutes import hourly_stats


def test_hourly_stats_describe_the_hour_that_closes_at_the_index():
    idx = pd.date_range("2025-01-01 00:00", periods=180, freq="1min", tz="UTC")
    close = 100 + np.arange(180) * 0.1
    m = pd.DataFrame(
        {"close": close, "volume": 1.0, "trades": 10.0, "taker_buy_volume": 0.5}, index=idx
    )
    m.loc[idx.minute >= 45, "volume"] = 3.0
    s = hourly_stats(m)
    t = pd.Timestamp("2025-01-01 02:00", tz="UTC")  # minutes 01:00..01:59
    assert s.n_minutes[t] == 60
    assert np.isclose(s.ret_last_5m[t], np.log(close[119] / close[114]))
    assert np.isclose(s.volume_share_last_15m[t], 45 / (45 + 45))
    assert np.isclose(s.taker_share_last_15m[t], 0.5 / 3.0)
    lr = np.diff(np.log(close[59:120]))
    assert np.isclose(s.rv_1m_1h[t], np.sqrt((lr**2).sum()))


def test_hour_with_too_few_minutes_has_no_volatility():
    idx = pd.date_range("2025-01-01 00:00", periods=60, freq="1min", tz="UTC").delete(range(10, 30))
    m = pd.DataFrame(
        {"close": 100.0, "volume": 1.0, "trades": 1.0, "taker_buy_volume": 0.5}, index=idx
    )
    s = hourly_stats(m)
    assert s.n_minutes.iloc[0] == 40 and np.isnan(s.rv_1m_1h.iloc[0])
