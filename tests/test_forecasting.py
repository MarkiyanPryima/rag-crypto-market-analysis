import numpy as np
import pandas as pd
import pytest

from crypto_rag.forecasting import train
from crypto_rag.forecasting.features import (
    BTC_FEATURES,
    MINUTE_FEATURES,
    NEWS_FEATURES,
    PRICE_FEATURES,
)
from crypto_rag.forecasting.garch import garch_vol


def test_qlike_is_zero_for_a_perfect_forecast():
    v = pd.Series([0.01, 0.02, 0.03])
    assert train.qlike(v, v) == pytest.approx(0)
    assert train.qlike(v, v * 2) > 0


def test_target_columns_never_shadow_a_feature():
    every = set(PRICE_FEATURES + MINUTE_FEATURES + BTC_FEATURES + NEWS_FEATURES)
    for h in (1, 4, 24, 168):
        assert not every & {train.ret_col(h), train.vol_col(h), train.minute_col(h)}


def _dataset(n_hours: int, h: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-10-01", periods=n_hours, freq="1h", tz="UTC")
    cols = train.columns("ETHUSDT", "price+news")
    df = pd.DataFrame(rng.normal(size=(n_hours, len(cols))), columns=cols, index=idx)
    df[train.ret_col(h)] = rng.normal(0, 1.5, n_hours)
    df[train.vol_col(h)] = rng.uniform(0.005, 0.03, n_hours)
    df[train.minute_col(h)] = rng.uniform(0.005, 0.03, n_hours)
    df["covered"] = True
    return df


def test_move_labels_use_the_levels_of_the_horizon():
    df = _dataset(24 * 60, 4)
    df[train.ret_col(4)] = [0.5, -1.5, 2.5, -0.1] * (len(df) // 4)
    lab = train.add_labels(df, 4)  # moderate 1 %, large 2 %
    assert lab.y_move_moderate.iloc[:4].tolist() == [0, 1, 1, 0]
    assert lab.y_move_large.iloc[:4].tolist() == [0, 0, 1, 0]


def test_active_threshold_uses_only_windows_that_ended_before_t():
    h = 4
    df = _dataset(24 * 60, h)
    lab = train.add_labels(df, h)
    t = df.index[24 * 50]
    later = df.copy()
    later.loc[later.index > t - pd.Timedelta(hours=h), train.minute_col(h)] *= 100
    assert train.add_labels(later, h).active_threshold[t] == lab.active_threshold[t]
    assert lab.y_active.dropna().isin([0, 1]).all()


def test_walk_forward_trains_only_on_known_targets(monkeypatch):
    h = 24
    df = train.add_labels(_dataset(24 * 160, h), h)  # 2023-10-01 .. 2024-03-09
    df.loc[(df.index >= "2023-12-10") & (df.index < "2023-12-12"), "covered"] = False
    seen = []
    real_fit = train.fit
    monkeypatch.setattr(train, "fit", lambda t, cols, hh: seen.append(t) or real_fit(t, cols, hh))
    start, end = pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-03-01", tz="UTC")
    preds = train.walk_forward(df, train.columns("ETHUSDT", "price"), h, start, end)
    assert [t.index.max() for t in seen] == [
        pd.Timestamp("2023-12-31", tz="UTC"),
        pd.Timestamp("2024-01-31", tz="UTC"),
    ]  # month start minus H hours
    assert all(t.covered.all() for t in seen)  # hours without the news stream are never used
    assert preds.index.min() == start and preds.index.max() == end - pd.Timedelta(hours=1)
    for c in train.CLASSES:
        assert preds[c].between(0, 1).all()
    assert (preds.volatility > 0).all()


def test_range_multiplier_is_taken_from_earlier_outcomes_only():
    idx = pd.date_range("2024-01-01", "2024-06-30 23:00", freq="1h", tz="UTC")
    vol = pd.Series(0.01, index=idx)
    move = pd.Series(np.where(idx < pd.Timestamp("2024-04-01", tz="UTC"), 0.01, 0.05), index=idx)
    k = train.range_multipliers(vol, move, 4)
    assert k[idx < pd.Timestamp("2024-04-01", tz="UTC")].isna().all()  # under 90 days of history
    april = k[
        (idx >= pd.Timestamp("2024-04-01", tz="UTC")) & (idx < pd.Timestamp("2024-05-01", tz="UTC"))
    ]
    assert np.allclose(april, 1.0)  # the larger April moves are not seen yet
    assert k[idx >= pd.Timestamp("2024-06-01", tz="UTC")].iloc[0] > 1.0


def test_garch_forecast_uses_only_past_returns():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-01-01", periods=24 * 150, freq="1h", tz="UTC")
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.005, len(idx)))), index=idx)
    moments = pd.date_range("2024-05-01", "2024-05-03", freq="1h", tz="UTC")
    base = garch_vol(close, moments, [1, 4, 24])
    assert base.notna().all().all() and (base[24] > base[4]).all() and (base[4] > base[1]).all()
    assert base[24].between(0.005, 0.1).all()
    later = close.copy()
    cut = moments[20]
    later[later.index >= cut] *= np.exp(np.cumsum(rng.normal(0, 0.05, (later.index >= cut).sum())))
    changed = garch_vol(later, moments, [1, 4, 24])
    # The candle opening at `cut` closes at cut + 1h: forecasts up to that moment are unchanged.
    pd.testing.assert_frame_equal(base[base.index <= cut], changed[changed.index <= cut])
