import numpy as np
import pandas as pd

from crypto_rag.forecasting.features import compute_features, compute_targets, covered

START = pd.Timestamp("2025-01-01", tz="UTC")


def _frames(n_hours: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(START, periods=n_hours, freq="1h")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n_hours)))
    candles = pd.DataFrame({"close": close, "volume": rng.uniform(5, 15, n_hours)}, index=idx)
    candles["high"] = candles.close * (1 + rng.uniform(0, 0.01, n_hours))
    candles["low"] = candles.close * (1 - rng.uniform(0, 0.01, n_hours))
    candles["trades"] = rng.integers(100, 1000, n_hours).astype(float)
    candles["taker_buy_volume"] = candles.volume * 0.5
    funding = pd.Series(rng.normal(0.0001, 0.00005, n_hours // 8), index=idx[::8][: n_hours // 8])
    published = idx[::3] + pd.to_timedelta(rng.integers(0, 3600, len(idx[::3])), unit="s")
    news = pd.DataFrame({"published_at": published, "assets": [["BTC"]] * len(published)})
    return candles, funding, news


def test_data_after_moment_does_not_change_features():
    candles, funding, news = _frames(24 * 60)
    moment = pd.DatetimeIndex([START + pd.Timedelta(days=40, hours=13)])
    full = compute_features(candles, funding, news, "BTC", moment)
    cut = moment[0]
    truncated = compute_features(
        candles[candles.index < cut],  # candles opened before t closed by t
        funding[funding.index <= cut],
        news[news.published_at < cut],
        "BTC",
        moment,
    )
    # Scramble everything after t: features of t must not move.
    noisy = candles.copy()
    noisy.loc[noisy.index >= cut, ["close", "high", "low", "volume", "trades"]] *= 7.0
    burst = pd.concat([news, pd.DataFrame({"published_at": [cut] * 50, "assets": [["BTC"]] * 50})])
    scrambled = compute_features(noisy, funding, burst, "BTC", moment)
    pd.testing.assert_frame_equal(full, truncated)
    pd.testing.assert_frame_equal(full, scrambled)
    assert full.news_burst_1h.notna().all()
    assert full[["hl_1h", "close_pos_1h", "hour_vol_30d", "trades_ratio_1h"]].notna().all().all()


def test_minute_stats_join_at_the_moment_their_hour_closes():
    candles, funding, news = _frames(24 * 40)
    t = START + pd.Timedelta(days=35)
    minutes = pd.DataFrame({"rv_1m_1h": [0.01, 0.02], "ret_last_5m": [0.001, -0.002]},
                           index=[t, t + pd.Timedelta(hours=1)])  # fmt: skip
    f = compute_features(candles, funding, news, "BTC", pd.DatetimeIndex([t]), minutes=minutes)
    assert f.rv_1m_1h.iloc[0] == 0.01 and f.ret_last_5m.iloc[0] == 0.001
    tg = compute_targets(candles, pd.DatetimeIndex([t - pd.Timedelta(hours=1)]), 2, minutes)
    assert np.isclose(tg.minute_vol.iloc[0], np.sqrt(0.01**2 + 0.02**2))


def test_news_burst_counts_the_last_hour_against_the_previous_week():
    candles, funding, _ = _frames(24 * 40)
    t = START + pd.Timedelta(days=35)
    quiet = pd.date_range(
        t - pd.Timedelta(days=8), t - pd.Timedelta(hours=1), freq="1h"
    ) + pd.Timedelta(minutes=30)
    spike = pd.DatetimeIndex([t - pd.Timedelta(minutes=m) for m in (5, 10, 20, 40)])
    news = pd.DataFrame({"published_at": quiet.append(spike)})
    news["assets"] = [["BTC"]] * len(news)
    f = compute_features(candles, funding, news, "BTC", pd.DatetimeIndex([t]))
    # Last hour: 1 regular + 4 extra articles; the week before had exactly 1 an hour.
    assert f.news_burst_1h.iloc[0] == 5.0


def test_targets_look_forward_exactly_h_hours():
    candles, _, _ = _frames(24 * 60)
    moment = pd.DatetimeIndex([START + pd.Timedelta(days=40, hours=5)])
    lr = np.log(candles.close / candles.close.shift(1))
    for h in (1, 4, 24):
        t = compute_targets(candles, moment, h)
        c0 = candles.close[moment[0] - pd.Timedelta(hours=1)]  # closed at t
        ch = candles.close[moment[0] + pd.Timedelta(hours=h - 1)]  # closed at t + H
        assert np.isclose(t.return_pct.iloc[0], (ch / c0 - 1) * 100)
        window = lr[(lr.index >= moment[0]) & (lr.index < moment[0] + pd.Timedelta(hours=h))]
        assert len(window) == h
        assert np.isclose(t.realized_vol.iloc[0], np.sqrt((window**2).sum()))


def test_coverage_starts_a_week_after_each_dense_period():
    moments = pd.DatetimeIndex(["2020-01-05", "2020-01-09", "2025-01-31 23:00", "2025-03-01",
                                "2026-02-10", "2026-06-01", "2026-11-01"], tz="UTC")  # fmt: skip
    assert covered(moments).tolist() == [False, True, True, False, True, False, True]
