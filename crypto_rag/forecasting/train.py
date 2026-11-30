"""Forecasts of price movement, walk-forward evaluation and the hourly forecast (13.3–13.5).

For each horizon H in settings.forecast_horizons_h (1, 4, 24 hours), made every hour t:
  * active        — volatility over (t, t+H] on 1-minute returns exceeds its median of the
                    previous 30 days (a threshold known at t);
  * move_moderate — |price change over H| exceeds the moderate level of MOVE_LEVELS;
  * move_large    — |price change over H| exceeds the large level;
  * volatility    — realised volatility over H from hourly returns (regression on its log);
  * range_80      — half-width of the range that should hold the price change in 80 % of
                    cases: volatility x a multiplier taken from earlier out-of-sample errors.
The direction of the move is not forecast: on these data it was hardly better than chance.

Each target has one LightGBM model on price, minute and news features; parameters are fixed
in advance. Only hours inside settings.news_coverage are used. Periods (by moment):
training up to 2022, tuning 2023, test 2024-01-01 → 2025-01-31
and 2026-02 → 2026-04. Walk-forward: at the first hour of every month the models are refitted
on all rows whose target was already known (moment + H <= month start). Out-of-sample forecasts
from 2021 on are stored: they calibrate the range and serve the "similar cases" of the tool.

Usage:
    python -m crypto_rag.forecasting.train evaluate   # results into evaluation/results
    python -m crypto_rag.forecasting.train forecast   # this hour's forecast into `forecasts`
"""

import argparse
import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import brier_score_loss, roc_auc_score
from sqlalchemy import Engine, text
from sqlalchemy.dialects.postgresql import insert

from crypto_rag.config import get_settings, setup_logging
from crypto_rag.db.models import Forecast
from crypto_rag.db.session import get_engine
from crypto_rag.forecasting.features import (
    BTC_FEATURES,
    MINUTE_FEATURES,
    NEWS_FEATURES,
    PRICE_FEATURES,
    load_candles_df,
    load_dataset,
    target_cols,
)
from crypto_rag.forecasting.garch import garch_vol

logger = logging.getLogger(__name__)


def _ts(day: str) -> pd.Timestamp:
    return pd.Timestamp(day, tz=UTC)


HISTORY_START = _ts("2021-01-01")
TUNE_START, TUNE_END = _ts("2023-01-01"), _ts("2024-01-01")
# name -> [start, end): the first window ends with the 2020–2025 dataset, the second is
# the only other dense period with a full history of minute-precise publication times.
TEST_WINDOWS = {
    "2024": (_ts("2024-01-01"), _ts("2025-02-01")),
    "2026": (_ts("2026-02-01"), _ts("2026-05-01")),
}
# Moderate and large |price change| in percent, chosen so that each is about as frequent at
# every horizon (large: roughly 5–13 % of cases).
MOVE_LEVELS = {1: (0.5, 1.0), 4: (1.0, 2.0), 24: (2.0, 5.0)}
CLASSES = ("active", "move_moderate", "move_large")
# One model: price, minute and news features. columns() still builds a price-only variant
# for experiments; add "price" here to compare the two again.
VARIANTS = ("price+news",)
RANGE_Q = 0.8
ACTIVE_WINDOW_H = 24 * 30
MIN_CALIBRATION = 24 * 90
RESULTS = Path("evaluation/results")
BATCH = 5000

PARAMS = {
    "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 30,
    "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "verbose": -1,
}  # fmt: skip


def columns(symbol: str, variant: str) -> list[str]:
    cols = PRICE_FEATURES + MINUTE_FEATURES + (BTC_FEATURES if symbol != "BTCUSDT" else [])
    return cols + (NEWS_FEATURES if variant == "price+news" else [])


def ret_col(h: int) -> str:
    return target_cols(h)[0]


def vol_col(h: int) -> str:
    return target_cols(h)[1]


def minute_col(h: int) -> str:
    return target_cols(h)[2]


def add_labels(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """Binary targets for horizon h as columns y_<class>; NaN while the outcome is unknown."""
    out = df.copy()
    move = out[ret_col(h)].abs()
    moderate, large = MOVE_LEVELS[h]
    out["y_move_moderate"] = (move > moderate).astype(float).where(move.notna())
    out["y_move_large"] = (move > large).astype(float).where(move.notna())
    mv = out[minute_col(h)]
    # Median over the previous 30 days of the windows that had ended by t (hence the shift).
    thr = mv.shift(h).rolling(ACTIVE_WINDOW_H, min_periods=ACTIVE_WINDOW_H // 2).median()
    out["active_threshold"] = thr
    out["y_active"] = (mv > thr).astype(float).where(mv.notna() & thr.notna())
    return out


def known_by(df: pd.DataFrame, moment: pd.Timestamp, h: int) -> pd.DataFrame:
    """Covered rows whose H-hour outcome is known at `moment`."""
    return df[(df.index <= moment - pd.Timedelta(hours=h)) & df[ret_col(h)].notna() & df.covered]


def _clf() -> LGBMClassifier:
    return LGBMClassifier(**PARAMS, random_state=get_settings().random_seed)


def _reg() -> LGBMRegressor:
    return LGBMRegressor(**PARAMS, random_state=get_settings().random_seed)


@dataclass
class Fitted:
    cols: list[str]
    clf: dict[str, LGBMClassifier] = field(default_factory=dict)
    reg: LGBMRegressor | None = None


def fit(train: pd.DataFrame, cols: list[str], h: int) -> Fitted:
    x = train[cols].astype(float)
    m = Fitted(cols)
    for c in CLASSES:
        y = train[f"y_{c}"]
        m.clf[c] = _clf().fit(x[y.notna()], y[y.notna()])
    vol = train[vol_col(h)]
    ok = vol.notna() & (vol > 0)
    m.reg = _reg().fit(x[ok], np.log(vol[ok]))
    return m


def _contrib(model, x: pd.DataFrame) -> list[dict[str, float]]:
    values = model.predict(x, pred_contrib=True)[:, :-1]
    return [
        {c: round(float(v), 4) for c, v in zip(x.columns, row, strict=True) if v} for row in values
    ]


def predict(m: Fitted, rows: pd.DataFrame, contributions: bool = False) -> pd.DataFrame:
    x = rows[m.cols].astype(float)
    out = pd.DataFrame(index=rows.index)
    for c, clf in m.clf.items():
        out[c] = clf.predict_proba(x)[:, 1]
        if contributions:
            out[f"{c}_contrib"] = _contrib(clf, x)
    out["volatility"] = np.exp(m.reg.predict(x))
    if contributions:
        out["volatility_contrib"] = _contrib(m.reg, x)
    return out


def walk_forward(
    df: pd.DataFrame,
    cols: list[str],
    h: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    contributions: bool = False,
) -> pd.DataFrame:
    """Out-of-sample predictions for covered hours in [start, end), refitting every month."""
    out = []
    for month in pd.date_range(start, end, freq="MS", inclusive="left"):
        nxt = min(month + pd.offsets.MonthBegin(1), end)
        rows = df[(df.index >= month) & (df.index < nxt) & df.covered]
        if rows.empty:
            continue
        out.append(predict(fit(known_by(df, month, h), cols, h), rows, contributions))
    return pd.concat(out) if out else pd.DataFrame()


def qlike(true_vol: pd.Series, pred_vol: pd.Series) -> float:
    ratio = true_vol.pow(2) / pred_vol.pow(2)
    return float((ratio - np.log(ratio) - 1).mean())


def classification_metrics(
    y: pd.Series, prob: pd.Series, train_rate: float | None = None
) -> dict[str, float]:
    ok = y.notna() & prob.notna()
    y, prob = y[ok], prob[ok]
    out = {
        "auc": float(roc_auc_score(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
        "base_rate": float(y.mean()),
    }
    if train_rate is not None:  # a constant forecast at the training frequency
        out["brier_constant"] = float(brier_score_loss(y, np.full(len(y), train_rate)))
    return out


def volatility_metrics(true_vol: pd.Series, pred_vol: pd.Series) -> dict[str, float]:
    ok = true_vol.notna() & pred_vol.notna() & (true_vol > 0)
    return {
        "mae_pct": float((true_vol[ok] - pred_vol[ok]).abs().mean() * 100),
        "qlike": qlike(true_vol[ok], pred_vol[ok]),
    }


def range_multipliers(vol: pd.Series, move: pd.Series, h: int) -> pd.Series:
    """For each month: the RANGE_Q quantile of |move| / forecast over forecasts made earlier
    whose outcome was known at the month start (at least MIN_CALIBRATION hours of them)."""
    ratio = (move.abs() / vol).dropna()
    out = pd.Series(np.nan, index=vol.index)
    first = vol.index.min().floor("D").replace(day=1)
    for month in pd.date_range(first, vol.index.max(), freq="MS"):
        past = ratio[ratio.index <= month - pd.Timedelta(hours=h)]
        cur = (vol.index >= month) & (vol.index < month + pd.offsets.MonthBegin(1))
        if len(past) >= MIN_CALIBRATION:
            out[cur] = past.quantile(RANGE_Q)
    return out


@dataclass
class Selection:
    variants: dict[str, str]  # kind -> variant chosen on the tuning period
    tune: dict


def select(
    df: pd.DataFrame, symbol: str, h: int, preds: dict[str, pd.DataFrame] | None = None
) -> Selection:
    """Variant per target from the tuning period only (AUC; QLIKE for the volatility)."""
    preds = preds or {
        v: walk_forward(df, columns(symbol, v), h, TUNE_START, TUNE_END) for v in VARIANTS
    }
    tune = df.loc[preds[VARIANTS[0]].index]
    stats = {}
    for v, p in preds.items():
        p = p.loc[tune.index]
        stats[v] = {c: classification_metrics(tune[f"y_{c}"], p[c])["auc"] for c in CLASSES}
        stats[v]["volatility_qlike"] = volatility_metrics(tune[vol_col(h)], p.volatility)["qlike"]
    variants = {c: max(VARIANTS, key=lambda v, c=c: stats[v][c]) for c in CLASSES}
    variants["volatility"] = min(VARIANTS, key=lambda v: stats[v]["volatility_qlike"])
    return Selection(variants, stats)


@lru_cache
def _selection(symbol: str, h: int) -> Selection:
    return select(add_labels(load_dataset(get_engine(), symbol), h), symbol, h)


def forecast_rows(
    symbol: str,
    h: int,
    sel: Selection,
    preds: dict[str, pd.DataFrame],
    multiplier: pd.Series,
    prefix: str,
) -> list[dict]:
    """Rows for `forecasts`: each kind from its selected variant; range_80 from the volatility."""
    out = []
    vol_p = preds[sel.variants["volatility"]]
    vol_version = f"{prefix}:{sel.variants['volatility']}"
    for t in vol_p.index:
        base = {"symbol": symbol, "ts": t.to_pydatetime(), "horizon_h": h}
        for c in CLASSES:
            p = preds[sel.variants[c]]
            out.append(base | {"kind": c, "value": float(p.at[t, c]),
                               "contributions": p.at[t, f"{c}_contrib"],
                               "model_version": f"{prefix}:{sel.variants[c]}"})  # fmt: skip
        vol = float(vol_p.at[t, "volatility"])
        out.append(base | {"kind": "volatility", "value": vol,
                           "contributions": vol_p.at[t, "volatility_contrib"],
                           "model_version": vol_version})  # fmt: skip
        k = multiplier.get(t, np.nan)
        if pd.notna(k):
            out.append(base | {"kind": "range_80", "value": vol * float(k),
                               "contributions": {"multiplier": round(float(k), 4)},
                               "model_version": vol_version})  # fmt: skip
    return out


def store(engine: Engine, rows: list[dict]) -> int:
    for i in range(0, len(rows), BATCH):
        stmt = insert(Forecast).values(rows[i : i + BATCH])
        stmt = stmt.on_conflict_do_update(
            constraint="forecasts_unique_key",
            set_={"value": stmt.excluded.value, "contributions": stmt.excluded.contributions},
        )
        with engine.begin() as conn:
            conn.execute(stmt)
    return len(rows)


def stored_multiplier(engine: Engine, symbol: str, h: int, moment: pd.Timestamp) -> float | None:
    """RANGE_Q quantile of |move| / stored volatility forecast over outcomes known at `moment`."""
    with engine.connect() as conn:
        ratios = (
            conn.execute(
                text(
                    "SELECT abs(t.return_pct) / 100 / f.value FROM forecasts f JOIN targets t "
                    "ON t.symbol = f.symbol AND t.ts = f.ts AND t.horizon_h = f.horizon_h "
                    "WHERE f.symbol = :s AND f.horizon_h = :h AND f.kind = 'volatility' "
                    "AND f.value > 0 AND t.return_pct IS NOT NULL AND f.ts <= :known"
                ),
                {"s": symbol, "h": h, "known": moment - pd.Timedelta(hours=h)},
            )
            .scalars()
            .all()
        )
    return float(np.quantile(ratios, RANGE_Q)) if len(ratios) >= MIN_CALIBRATION else None


# (symbol, horizon) -> (day the models were fitted, {variant: Fitted}); refitted once a day.
_MODELS: dict[tuple[str, int], tuple[object, dict[str, Fitted]]] = {}


def hourly_forecast(engine: Engine, moment: datetime | None = None) -> int:
    """13.5: forecasts for `moment` (default this hour) from data known at that moment."""
    moment = pd.Timestamp(moment or datetime.now(UTC)).floor("1h")
    n = 0
    for symbol in get_settings().symbols:
        raw = load_dataset(engine, symbol)
        if moment not in raw.index:
            logger.warning("%s: no feature row for %s", symbol, moment)
            continue
        for h in get_settings().forecast_horizons_h:
            df = add_labels(raw, h)
            sel = _selection(symbol, h)
            day, models = _MODELS.get((symbol, h), (None, {}))
            if day != moment.date():
                train = known_by(df, moment, h)
                models = {v: fit(train, columns(symbol, v), h) for v in set(sel.variants.values())}
                _MODELS[(symbol, h)] = (moment.date(), models)
            preds = {v: predict(m, df.loc[[moment]], contributions=True) for v, m in models.items()}
            k = stored_multiplier(engine, symbol, h, moment)
            mult = pd.Series([np.nan if k is None else k], index=[moment])
            n += store(engine, forecast_rows(symbol, h, sel, preds, mult, "lgbm-hourly"))
        logger.info("%s %s: forecasts stored", symbol, moment)
    return n


def retrain(engine: Engine) -> None:
    """Weekly: recompute the tuning-period selection (models themselves refit daily)."""
    _selection.cache_clear()
    _MODELS.clear()
    for symbol in get_settings().symbols:
        for h in get_settings().forecast_horizons_h:
            logger.info("%s %dh selection: %s", symbol, h, _selection(symbol, h).variants)


def _history_spans(now: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Months outside the tuning period and the test windows, from HISTORY_START to now."""
    (a1, b1), (a2, b2) = TEST_WINDOWS.values()
    return [(HISTORY_START, TUNE_START), (TUNE_END, a1), (b1, a2), (b2, now)]


def _in_windows(index: pd.Index) -> np.ndarray:
    return np.any([(index >= a) & (index < b) for a, b in TEST_WINDOWS.values()], axis=0)


def evaluate(engine: Engine, store_forecasts: bool = True) -> pd.DataFrame:
    """Test-window table for all targets, models and baselines; out-of-sample history stored."""
    s = get_settings()
    RESULTS.mkdir(parents=True, exist_ok=True)
    table, summary = [], {}
    now = pd.Timestamp.now(tz="UTC").floor("1h")
    for symbol in s.symbols:
        raw = load_dataset(engine, symbol)
        hourly = load_candles_df(engine, symbol).close
        summary[symbol] = {}
        for h in s.forecast_horizons_h:
            df = add_labels(raw, h)
            cols = {v: columns(symbol, v) for v in VARIANTS}

            def wf(v, a, b, df=df, cols=cols, h=h):
                return walk_forward(df, cols[v], h, a, b, contributions=True)

            tune = {v: wf(v, TUNE_START, TUNE_END) for v in VARIANTS}
            sel = select(df, symbol, h, tune)
            used = set(sel.variants.values())
            # Both variants on the test windows (for the comparison); the selected ones also on
            # the rest of the history (calibration of the range, similar cases of the tool).
            preds = {}
            for v in VARIANTS:
                spans = list(TEST_WINDOWS.values()) + (_history_spans(now) if v in used else [])
                parts = [tune[v], *(wf(v, a, b) for a, b in spans)]
                preds[v] = pd.concat([p for p in parts if not p.empty]).sort_index()
            vol_p = preds[sel.variants["volatility"]]
            move = df[ret_col(h)].reindex(vol_p.index) / 100
            mult = range_multipliers(vol_p.volatility, move, h)
            test_moments = df.index[df.covered & _in_windows(df.index)]
            garch = garch_vol(hourly, test_moments, [h])[h]
            summary[symbol][f"{h}h"] = {
                "selection": sel.__dict__, "move_levels_pct": MOVE_LEVELS[h], "windows": {},
            }  # fmt: skip
            for name, (a, b) in TEST_WINDOWS.items():
                test = df[(df.index >= a) & (df.index < b) & df.covered & df[ret_col(h)].notna()]
                rates = known_by(df, a, h)
                base = {"symbol": symbol, "horizon_h": h, "window": name}
                for c in CLASSES:
                    y = test[f"y_{c}"]
                    for v in VARIANTS:
                        m = classification_metrics(y, preds[v][c].reindex(test.index),
                                                   float(rates[f"y_{c}"].mean()))  # fmt: skip
                        table.append(base | {"target": c, "model": f"LightGBM {v}", **m})
                    # Baselines rank hours by a volatility estimate known at t.
                    for model, score in (("recent volatility 24h", test.rv_24h),
                                         ("GARCH(1,1)", garch.reindex(test.index))):  # fmt: skip
                        auc = classification_metrics(y, score)["auc"]
                        table.append(base | {"target": c, "model": model, "auc": auc})
                true_vol = test[vol_col(h)]
                for v in VARIANTS:
                    pv = preds[v].volatility.reindex(test.index)
                    row = base | {"target": "volatility", "model": f"LightGBM {v}",
                                  **volatility_metrics(true_vol, pv)}  # fmt: skip
                    if v == sel.variants["volatility"]:
                        half = pv * mult.reindex(test.index)
                        ok = half.notna()
                        moved = test[ret_col(h)].abs() / 100
                        row["range80_coverage"] = float((moved[ok] <= half[ok]).mean())
                        row["range80_halfwidth_pct"] = float(half[ok].median() * 100)
                    table.append(row)
                table.append(base | {"target": "volatility", "model": "GARCH(1,1)",
                                     **volatility_metrics(true_vol, garch.reindex(test.index))})  # fmt: skip
                week = np.sqrt(test.rv_7d.pow(2) * h / 24)  # rv_7d is per day
                table.append(base | {"target": "volatility", "model": "mean of week",
                                     **volatility_metrics(true_vol, week)})  # fmt: skip
                summary[symbol][f"{h}h"]["windows"][name] = [
                    str(test.index.min()),
                    str(test.index.max()),
                ]
            if store_forecasts:
                store(engine, forecast_rows(symbol, h, sel, preds, mult, "lgbm-walkforward"))
            logger.info("%s %dh done: %s", symbol, h, sel.variants)
    result = pd.DataFrame(table)
    result.to_csv(RESULTS / "forecast_test_metrics.csv", index=False, float_format="%.4f")
    (RESULTS / "forecast_summary.json").write_text(
        json.dumps(summary, indent=2, default=str, ensure_ascii=False) + "\n"
    )
    return result


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["evaluate", "forecast"])
    parser.add_argument("--moment", type=datetime.fromisoformat)
    args = parser.parse_args()
    engine = get_engine()
    if args.command == "evaluate":
        table = evaluate(engine).to_string(float_format=lambda v: f"{v:.4f}")
        logger.info("test windows:\n%s", table)
    else:
        hourly_forecast(engine, args.moment.replace(tzinfo=UTC) if args.moment else None)


if __name__ == "__main__":
    main()
