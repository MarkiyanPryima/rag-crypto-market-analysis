"""Binance 1-minute spot klines, stored as hourly aggregates (features and targets, 13.1–13.2).

The forecasts need what happened inside an hour (the last minutes before the forecast,
volatility measured on 1-minute returns), but not 3.5 million raw minute rows per asset.
Each closed hour is reduced to one row of `minute_stats`, keyed by the moment the hour
closes. History comes from the monthly archives on data.binance.vision (SHA-256 verified,
the zip files are kept in data/binance_1m/ as the raw source); new hours come from the
public market data API.

Usage:
    python -m crypto_rag.ingestion.binance_minutes backfill
    python -m crypto_rag.ingestion.binance_minutes update
"""

import argparse
import io
import logging
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text
from sqlalchemy.dialects.postgresql import insert

from crypto_rag.config import get_settings, setup_logging
from crypto_rag.db.models import MinuteStat
from crypto_rag.db.session import get_engine
from crypto_rag.ingestion.binance import ARCHIVE_BASE, KLINES_API, _months, verify_checksum
from crypto_rag.ingestion.http import PoliteClient

logger = logging.getLogger(__name__)

CACHE = Path("data/binance_1m")
API_LIMIT = 1000
MIN_MINUTES = 50  # an hour with fewer minutes (exchange outage) gets no volatility
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
        "trades", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]  # fmt: skip
STATS = [
    "ret_last_5m", "ret_last_15m", "ret_last_30m", "rv_1m_1h",
    "volume_share_last_15m", "taker_share_last_15m", "trades_share_last_15m",
]  # fmt: skip


def _frame(rows: list[list]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLS)
    t = df.open_time.astype("int64")
    # Archives switched from milliseconds to microseconds in 2025; the API uses milliseconds.
    df.index = pd.to_datetime(np.where(t > 10**14, t // 1000, t), unit="ms", utc=True)
    return df[["close", "volume", "trades", "taker_buy_volume"]].astype(float)


def hourly_stats(minutes: pd.DataFrame) -> pd.DataFrame:
    """One row per hour that closes at moment t (= open of its first minute + 1h)."""
    m = minutes[~minutes.index.duplicated()].sort_index().asfreq("1min")
    present = m.close.notna()
    close = m.close.ffill()
    # Only minutes that exist count (a filled gap is not a zero return).
    lr = np.log(close / close.shift(1)).where(present)
    hour_end = m.index.floor("1h") + pd.Timedelta(hours=1)
    minute = m.index.minute
    g = lambda s: s.groupby(hour_end)  # noqa: E731
    last = g(close).last()
    out = pd.DataFrame(index=last.index)
    for k in (5, 15, 30):
        before = g(close.where(minute == 59 - k)).last()  # close of the minute before the window
        out[f"ret_last_{k}m"] = np.log(last / before)
    out["rv_1m_1h"] = np.sqrt(g(lr.pow(2)).sum(min_count=MIN_MINUTES))
    late = minute >= 45
    vol, trades = m.volume.fillna(0), m.trades.fillna(0)
    out["volume_share_last_15m"] = g(vol.where(late, 0)).sum() / g(vol).sum()
    out["taker_share_last_15m"] = (
        g(m.taker_buy_volume.fillna(0).where(late, 0)).sum() / g(vol.where(late, 0)).sum()
    )
    out["trades_share_last_15m"] = g(trades.where(late, 0)).sum() / g(trades).sum()
    out["n_minutes"] = g(present).sum().astype(int)
    return out.replace([np.inf, -np.inf], np.nan)


def upsert(engine: Engine, symbol: str, stats: pd.DataFrame) -> int:
    rows = [
        {"symbol": symbol, "ts": t.to_pydatetime(), "n_minutes": int(r.n_minutes),
         **{c: (None if pd.isna(r[c]) else float(r[c])) for c in STATS}}
        for t, r in stats.iterrows()
    ]  # fmt: skip
    for i in range(0, len(rows), 5000):
        st = insert(MinuteStat).values(rows[i : i + 5000])
        st = st.on_conflict_do_update(
            index_elements=["symbol", "ts"], set_={c: st.excluded[c] for c in [*STATS, "n_minutes"]}
        )
        with engine.begin() as conn:
            conn.execute(st)
    return len(rows)


def month_archive(client: PoliteClient, symbol: str, month: date) -> pd.DataFrame:
    name = f"{symbol}-1m-{month:%Y-%m}.zip"
    path = CACHE / name
    if not path.exists():
        url = f"{ARCHIVE_BASE}/{symbol}/1m/{name}"
        payload = client.get(url).content
        verify_checksum(payload, client.get(url + ".CHECKSUM").text)
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    with zipfile.ZipFile(path) as zf:
        raw = zf.read(zf.namelist()[0]).decode()
    lines = [line for line in raw.splitlines() if line and line[0].isdigit()]
    return _frame(pd.read_csv(io.StringIO("\n".join(lines)), header=None).values.tolist())


def backfill(engine: Engine, client: PoliteClient, now: datetime | None = None) -> None:
    """Every full month from settings.start_date (archives appear a few days after month end)."""
    now = now or datetime.now(UTC)
    last_full = (now.replace(day=1) - timedelta(days=1)).date().replace(day=1)
    for symbol in get_settings().symbols:
        prev = None
        for month in _months(get_settings().start_date.date(), last_full + timedelta(days=32)):
            try:
                cur = month_archive(client, symbol, month)
            except Exception as exc:
                logger.warning("%s %s: no archive (%s)", symbol, f"{month:%Y-%m}", exc)
                continue
            # The first hour of a month needs the minute before it, from the previous month.
            frame = pd.concat([prev.tail(1), cur]) if prev is not None else cur
            n = upsert(engine, symbol, hourly_stats(frame).iloc[1 if prev is not None else 0 :])
            logger.info("%s %s: %d hours", symbol, f"{month:%Y-%m}", n)
            prev = cur


def last_ts(engine: Engine, symbol: str) -> datetime | None:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT max(ts) FROM minute_stats WHERE symbol = :s"), {"s": symbol}
        ).scalar()


def update(engine: Engine, client: PoliteClient, now: datetime | None = None) -> None:
    """Closed hours since the last stored one, from the API (1000 minutes per request)."""
    now = now or datetime.now(UTC)
    end = pd.Timestamp(now).floor("1h")
    for symbol in get_settings().symbols:
        last = last_ts(engine, symbol)
        start = pd.Timestamp(last) - pd.Timedelta(hours=1) if last else end - pd.Timedelta(days=2)
        rows, cursor = [], int((start - pd.Timedelta(minutes=1)).timestamp() * 1000)
        while cursor < int(end.timestamp() * 1000):
            params = {"symbol": symbol, "interval": "1m", "startTime": cursor, "limit": API_LIMIT}
            batch = client.get(KLINES_API, params=params).json()
            rows += [r for r in batch if int(r[6]) < int(end.timestamp() * 1000)]  # closed only
            if len(batch) < API_LIMIT:
                break
            cursor = int(batch[-1][0]) + 60_000
        if not rows:
            continue
        stats = hourly_stats(_frame(rows))
        stats = stats[(stats.index > start) & (stats.index <= end) & (stats.n_minutes >= 1)]
        logger.info("%s: +%d minute-stat hours", symbol, upsert(engine, symbol, stats))


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["backfill", "update"])
    args = parser.parse_args()
    with PoliteClient(min_interval=0.25) as client:
        (backfill if args.command == "backfill" else update)(get_engine(), client)


if __name__ == "__main__":
    main()
