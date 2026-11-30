"""GARCH(1,1) baseline for realised volatility over the next H hours (13.4).

The model is fitted on hourly log returns (in percent) once a month, on the last
FIT_DAYS days of data available at the month's first hour (a rolling window: fitted
on the whole history since 2020, the unconditional variance stays at the level of
2020–2022 and biases later forecasts upwards). Within the month the parameters stay
fixed and the conditional variance is filtered forward hour by hour, so the forecast
made at moment t uses returns up to the candle that closed at t only.
Volatility over H hours = sqrt(sum of the H one-hour-ahead variance forecasts).
"""

import logging
import warnings

import numpy as np
import pandas as pd
from arch import arch_model

logger = logging.getLogger(__name__)

FIT_DAYS = 365


def hourly_returns_pct(close: pd.Series) -> pd.Series:
    """Hourly log returns x100, indexed by the candle's open time; gaps dropped."""
    lr = np.log(close / close.shift(1)) * 100
    return lr.dropna()


def _model(returns: pd.Series):
    return arch_model(returns, mean="Zero", vol="GARCH", p=1, q=1, dist="normal", rescale=False)


def garch_vol(close: pd.Series, moments: pd.DatetimeIndex, horizons: list[int]) -> pd.DataFrame:
    """Forecast of realised volatility (fraction, not %) over the next H hours, per moment t."""
    r = hourly_returns_pct(close.asfreq("1h"))
    out = pd.DataFrame(np.nan, index=moments, columns=horizons, dtype=float)
    for month in pd.DatetimeIndex(sorted({t.floor("D").replace(day=1) for t in moments})):
        in_month = moments[(moments >= month) & (moments < month + pd.offsets.MonthBegin(1))]
        # The candle opening at t - 1h is the last one closed at t.
        last_known = month - pd.Timedelta(hours=1)
        fit_data = r[(r.index <= last_known) & (r.index > last_known - pd.Timedelta(days=FIT_DAYS))]
        if len(fit_data) < 24 * 90:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            params = _model(fit_data).fit(disp="off").params
            series = r[r.index <= in_month[-1] - pd.Timedelta(hours=1)]
            first = series.index.searchsorted(in_month[0] - pd.Timedelta(hours=2))
            fc = (
                _model(series)
                .fix(params)
                .forecast(horizon=max(horizons), start=series.index[first], reindex=False)
            )
        cum = fc.variance.cumsum(axis=1)
        origins = cum.index.get_indexer(in_month - pd.Timedelta(hours=1), method="pad")
        ok = origins >= 0
        for h in horizons:
            out.loc[in_month[ok], h] = np.sqrt(cum.iloc[origins[ok], h - 1].to_numpy()) / 100
        logger.debug("GARCH %s: %s", month.date(), dict(params.round(4)))
    return out
