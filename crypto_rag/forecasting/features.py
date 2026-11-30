"""Hourly features (13.1) and targets (13.2) for the forecasts of price movement.

Features for moment t (a whole hour, UTC) use only information available at t:
  * candles that CLOSED by t (open time <= t - 1h),
  * funding prints with ts <= t,
  * articles published before t.
News features are article counts about the asset from every source, as bursts: the
count over the last 1, 4 and 24 hours relative to the hourly average of the previous
7 days. The density of the stream changes a lot between datasets (about 1–2 articles an
hour in 2020–2022, 10–17 in 2024), so relative counts are comparable across periods
while raw counts are not. Hours outside settings.news_coverage (only The Guardian is
available there) are marked `covered = False` and left out of training and evaluation.
Targets look forward H hours (settings.forecast_horizons_h) and are stored separately.

Usage:
    python -m crypto_rag.forecasting.features build [--since 2026-11-20]
"""

import argparse
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text
from sqlalchemy.dialects.postgresql import insert

from crypto_rag.config import get_settings, setup_logging
from crypto_rag.db.models import Feature, Target
from crypto_rag.db.session import get_engine
from crypto_rag.processing.assets import SYMBOL_ASSET, detect_assets

logger = logging.getLogger(__name__)

PRICE_FEATURES = [
    "ret_1h", "ret_2h", "ret_4h", "ret_24h", "ret_7d", "rv_4h", "rv_24h", "rv_7d",
    "hl_1h", "close_pos_1h", "parkinson_24h", "hour_vol_30d",
    "volume_ratio_1h", "volume_ratio_30d", "trades_ratio_1h", "taker_buy_share_1h",
    "taker_buy_share_24h", "funding_last", "funding_change_24h", "funding_mean_7d", "hour", "dow",
]  # fmt: skip
# What happened inside the last hour, from 1-minute klines (ingestion/binance_minutes.py).
MINUTE_FEATURES = [
    "ret_last_5m", "ret_last_15m", "ret_last_30m", "rv_1m_1h",
    "volume_share_last_15m", "taker_share_last_15m", "trades_share_last_15m",
]  # fmt: skip
BTC_FEATURES = ["btc_ret_1h", "btc_ret_24h", "btc_hl_1h", "btc_volume_ratio_1h"]
NEWS_FEATURES = ["news_burst_1h", "news_burst_4h", "news_burst_24h"]
TARGETS = ("return_pct", "realized_vol", "minute_vol")
MIN_HISTORY = timedelta(days=30)
BATCH = 5000


def load_candles_df(engine: Engine, symbol: str) -> pd.DataFrame:
    with engine.connect() as conn:
        df = pd.read_sql(
            text(
                "SELECT ts, high::float8, low::float8, close::float8, volume::float8, "
                "trades::float8, taker_buy_volume::float8 FROM candles WHERE symbol = :s ORDER BY ts"
            ),
            conn,
            params={"s": symbol},
        )
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df.set_index("ts")


def load_funding_df(engine: Engine, symbol: str) -> pd.Series:
    with engine.connect() as conn:
        df = pd.read_sql(
            text("SELECT ts, rate::float8 FROM funding_rates WHERE symbol = :s ORDER BY ts"),
            conn,
            params={"s": symbol},
        )
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df.set_index("ts").rate


def load_minute_stats(engine: Engine, symbol: str) -> pd.DataFrame:
    """Hourly aggregates of 1-minute klines, indexed by the moment the hour closes."""
    with engine.connect() as conn:
        df = pd.read_sql(
            text("SELECT * FROM minute_stats WHERE symbol = :s ORDER BY ts"),
            conn,
            params={"s": symbol},
        )
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df.set_index("ts").drop(columns=["symbol"])


def load_news_df(engine: Engine, since: datetime | None = None) -> pd.DataFrame:
    """Publication times and assets of all articles (assets from text, plus dataset coin tags)."""
    with engine.connect() as conn:
        df = pd.read_sql(
            text(
                "SELECT published_at, title, coalesce(standfirst, '') AS standfirst, "
                "left(coalesce(body_text, ''), 2000) AS body, raw->'coins' AS coins "
                "FROM articles WHERE NOT is_liveblog AND published_at >= :since"
            ),
            conn,
            params={"since": since or get_settings().start_date},
        )
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    text_assets = (df.title + " " + df.standfirst + " " + df.body).map(detect_assets)
    tagged = df.coins.map(lambda c: {str(x).upper() for x in c} if isinstance(c, list) else set())
    df["assets"] = [
        sorted(set(a) | (t & set(SYMBOL_ASSET.values())))
        for a, t in zip(text_assets, tagged, strict=True)
    ]
    return df[["published_at", "assets"]]


def _known_at(series: pd.Series) -> pd.Series:
    """Hourly candle series indexed by open time -> indexed by the moment it is known (close)."""
    s = series.asfreq("1h")
    s.index = s.index + pd.Timedelta(hours=1)
    return s


def _price_features(
    candles: pd.DataFrame, funding: pd.Series, moments: pd.DatetimeIndex
) -> pd.DataFrame:
    close, high, low = (_known_at(candles[c]) for c in ("close", "high", "low"))
    volume, taker = _known_at(candles.volume), _known_at(candles.taker_buy_volume)
    trades = _known_at(candles.trades)
    lr = np.log(close / close.shift(1))
    sq = lr.pow(2)
    hl = np.log(high / low)
    at = lambda s: s.reindex(moments).to_numpy()  # noqa: E731
    out = pd.DataFrame(index=moments)
    for name, hours in (("1h", 1), ("2h", 2), ("4h", 4), ("24h", 24), ("7d", 168)):
        out[f"ret_{name}"] = at(close / close.shift(hours) - 1)
    out["rv_4h"] = at(np.sqrt(sq.rolling(4, min_periods=4).sum()))
    # Range of the last hour and where it closed in it; Parkinson volatility from the ranges.
    out["hl_1h"] = at(hl)
    out["close_pos_1h"] = at((close - low) / (high - low))
    out["parkinson_24h"] = at(
        np.sqrt(hl.pow(2).rolling(24, min_periods=24).sum() / (4 * np.log(2)))
    )
    # Typical |hourly return| at this hour of the day over the previous 30 days.
    a = lr.abs()
    by_hour = a.groupby(a.index.hour).transform(
        lambda s: s.rolling(30, min_periods=10).mean().shift(1)
    )
    out["hour_vol_30d"] = at(by_hour)
    out["volume_ratio_1h"] = at(volume / volume.rolling(168, min_periods=168).mean().shift(1))
    out["trades_ratio_1h"] = at(trades / trades.rolling(168, min_periods=168).mean().shift(1))
    out["taker_buy_share_1h"] = at(taker / volume)
    out["rv_24h"] = np.sqrt(sq.rolling(24, min_periods=24).sum()).reindex(moments).to_numpy()
    # Per-day scale, so rv_7d and rv_24h are directly comparable.
    out["rv_7d"] = np.sqrt(sq.rolling(168, min_periods=168).sum() / 7).reindex(moments).to_numpy()
    vol_24 = volume.rolling(24, min_periods=24).sum()
    vol_30d = volume.rolling(24 * 30, min_periods=24 * 30).sum() / 30
    out["volume_ratio_30d"] = (vol_24 / vol_30d).reindex(moments).to_numpy()
    out["taker_buy_share_24h"] = (
        (taker.rolling(24, min_periods=24).sum() / vol_24).reindex(moments).to_numpy()
    )
    # Funding: last print with ts <= t (asof join).
    if funding.empty:
        for c in ("funding_last", "funding_change_24h", "funding_mean_7d"):
            out[c] = np.nan
    else:
        f = funding.sort_index()
        last = f.reindex(moments, method="ffill").to_numpy()
        out["funding_last"] = last
        out["funding_change_24h"] = (
            last - f.reindex(moments - pd.Timedelta(hours=24), method="ffill").to_numpy()
        )
        out["funding_mean_7d"] = f.rolling("7D").mean().reindex(moments, method="ffill").to_numpy()
    out["hour"] = moments.hour
    out["dow"] = moments.dayofweek
    return out


def _news_features(news: pd.DataFrame, asset: str, moments: pd.DatetimeIndex) -> pd.DataFrame:
    """Bursts: article count over the last 1/4/24 h vs the hourly mean of the previous 7 days."""
    mine = news.published_at[news.assets.map(lambda a: asset in a)]
    # An article published within [b, b + 1h) is counted at moment b + 1h.
    counts = mine.dt.floor("1h").value_counts()
    counts.index = counts.index + pd.Timedelta(hours=1)
    grid = pd.date_range(moments.min() - pd.Timedelta(days=8), moments.max(), freq="1h")
    counts = counts.reindex(grid, fill_value=0).astype(float)
    week = counts.rolling(168, min_periods=168).mean()
    out = pd.DataFrame(index=moments)
    for hours in (1, 4, 24):
        recent = counts.rolling(hours, min_periods=hours).sum()
        base = week.shift(hours)  # hourly mean of the 7 days before the window
        burst = (recent / (base * hours)).where(base > 0)
        out[f"news_burst_{hours}h"] = burst.reindex(moments).to_numpy()
    return out


def covered(moments: pd.DatetimeIndex) -> np.ndarray:
    """True for hours inside a dense-news period, after its first 7 days (the burst baseline)."""
    mask = np.zeros(len(moments), dtype=bool)
    for start, end in get_settings().news_coverage:
        lo = pd.Timestamp(start) + pd.Timedelta(days=7)
        mask |= (moments >= lo) & ((moments < pd.Timestamp(end)) if end else True)
    return mask


def compute_features(
    candles: pd.DataFrame,
    funding: pd.Series,
    news: pd.DataFrame,
    asset: str,
    moments: pd.DatetimeIndex,
    btc_candles: pd.DataFrame | None = None,
    minutes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    feats = _price_features(candles, funding, moments)
    if btc_candles is not None:
        btc = _price_features(btc_candles, pd.Series(dtype=float), moments)
        for c in ("ret_1h", "ret_24h", "hl_1h", "volume_ratio_1h"):
            feats[f"btc_{c}"] = btc[c]
    # minute_stats rows are indexed by the moment their hour closes: known at that moment.
    m = minutes if minutes is not None else pd.DataFrame(columns=MINUTE_FEATURES)
    for c in MINUTE_FEATURES:
        feats[c] = m[c].reindex(moments).to_numpy() if c in m else np.nan
    return feats.join(_news_features(news, asset, moments))


def compute_targets(
    candles: pd.DataFrame,
    moments: pd.DatetimeIndex,
    hours: int,
    minutes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Over (t, t + H]: return, realised volatility from the H hourly log returns and from the
    1-minute log returns (the hours closing at t+1h .. t+Hh in minute_stats)."""
    close = _known_at(candles.close)
    lr = np.log(close / close.shift(1))
    future = close.shift(-hours)
    rv = np.sqrt(lr.pow(2).rolling(hours, min_periods=hours).sum().shift(-hours))
    out = pd.DataFrame(
        {
            "return_pct": ((future / close - 1) * 100).reindex(moments).to_numpy(),
            "realized_vol": rv.reindex(moments).to_numpy(),
            "minute_vol": np.nan,
        },
        index=moments,
    )
    if minutes is not None and not minutes.empty:
        lo, hi = min(moments.min(), minutes.index.min()), max(moments.max(), minutes.index.max())
        mv = minutes.rv_1m_1h.reindex(pd.date_range(lo, hi, freq="1h")).pow(2)
        future = np.sqrt(mv.rolling(hours, min_periods=hours).sum().shift(-hours))
        out["minute_vol"] = future.reindex(moments).to_numpy()
    return out


def feature_moments(candles: pd.DataFrame, start: datetime, end: datetime) -> pd.DatetimeIndex:
    first = max(pd.Timestamp(start) + MIN_HISTORY, candles.index.min().ceil("D") + MIN_HISTORY)
    last_closed = candles.index.max() + pd.Timedelta(hours=1)
    return pd.date_range(
        first.ceil("1h"), min(pd.Timestamp(end), last_closed).floor("1h"), freq="1h", tz="UTC"
    )


def _clean(v: float) -> float | None:
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else float(v)


def _upsert(engine: Engine, table, rows: list[dict], keys: list[str], cols: list[str]) -> None:
    for i in range(0, len(rows), BATCH):
        st = insert(table).values(rows[i : i + BATCH])
        st = st.on_conflict_do_update(index_elements=keys, set_={c: st.excluded[c] for c in cols})
        with engine.begin() as conn:
            conn.execute(st)


def build(
    engine: Engine,
    symbols: list[str] | None = None,
    end: datetime | None = None,
    since: datetime | None = None,
) -> int:
    """Features and targets for every hour (or only hours >= since, for the hourly job)."""
    s = get_settings()
    symbols = symbols or s.symbols
    news = load_news_df(engine, since - timedelta(days=9) if since else None)
    btc = load_candles_df(engine, "BTCUSDT")
    total = 0
    for symbol in symbols:
        candles = load_candles_df(engine, symbol) if symbol != "BTCUSDT" else btc
        moments = feature_moments(candles, s.start_date, end or pd.Timestamp.now(tz="UTC"))
        if since:
            moments = moments[moments >= pd.Timestamp(since)]
        if moments.empty:
            continue
        minutes = load_minute_stats(engine, symbol)
        feats = compute_features(
            candles, load_funding_df(engine, symbol), news, SYMBOL_ASSET[symbol], moments,
            btc_candles=btc if symbol != "BTCUSDT" else None, minutes=minutes,
        )  # fmt: skip
        feats["covered"] = covered(moments)
        f_rows = [
            {"symbol": symbol, "ts": t.to_pydatetime(),
             "features": {k: (bool(v) if k == "covered" else _clean(v)) for k, v in row.items()}}
            for t, row in feats.iterrows()
        ]  # fmt: skip
        _upsert(engine, Feature, f_rows, ["symbol", "ts"], ["features"])
        t_rows = []
        for h in s.forecast_horizons_h:
            for t, r in compute_targets(candles, moments, h, minutes).iterrows():
                t_rows.append({"symbol": symbol, "ts": t.to_pydatetime(), "horizon_h": h,
                               **{c: _clean(r[c]) for c in TARGETS}})  # fmt: skip
        _upsert(engine, Target, t_rows, ["symbol", "ts", "horizon_h"], list(TARGETS))
        logger.info("%s: %d feature hours (%s .. %s)", symbol, len(f_rows), moments[0], moments[-1])
        total += len(f_rows)
    return total


def target_cols(h: int) -> tuple[str, str, str]:
    """Names of the H-hour targets in load_dataset(); prefixed so they never shadow a feature."""
    return f"target_return_{h}h_pct", f"target_rv_{h}h", f"target_minute_vol_{h}h"


def load_dataset(engine: Engine, symbol: str) -> pd.DataFrame:
    """Features joined with targets (columns from target_cols), indexed by moment."""
    with engine.connect() as conn:
        feats = conn.execute(
            text("SELECT ts, features FROM features WHERE symbol = :s ORDER BY ts"), {"s": symbol}
        ).all()
        targets = pd.read_sql(
            text(
                "SELECT ts, horizon_h, return_pct, realized_vol, minute_vol "
                "FROM targets WHERE symbol = :s"
            ),
            conn,
            params={"s": symbol},
        )
    if not feats:
        return pd.DataFrame()
    df = pd.DataFrame(
        [r.features for r in feats], index=pd.DatetimeIndex([r.ts for r in feats]).tz_convert("UTC")
    )
    df["covered"] = df["covered"].fillna(False).astype(bool)
    targets["ts"] = pd.to_datetime(targets["ts"], utc=True)
    wide = targets.pivot(index="ts", columns="horizon_h", values=list(TARGETS))
    for h in get_settings().forecast_horizons_h:
        for col, src in zip(target_cols(h), TARGETS, strict=True):
            if col in df.columns:
                raise ValueError(f"target column {col} would overwrite a feature")
            df[col] = wide[(src, h)].reindex(df.index) if (src, h) in wide else np.nan
    return df


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Feature table")
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--end", type=datetime.fromisoformat)
    parser.add_argument("--since", type=datetime.fromisoformat)
    args = parser.parse_args()
    tz = lambda d: pd.Timestamp(d, tz="UTC") if d else None  # noqa: E731
    build(get_engine(), end=tz(args.end), since=tz(args.since))


if __name__ == "__main__":
    main()
