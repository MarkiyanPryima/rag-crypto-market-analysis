"""get_forecast: the latest stored forecasts with ts <= as_of, plus similar past cases.

A forecast for moment t (a whole hour) is produced at t from data up to that moment, so it is
visible to any as_of >= t. For every horizon (settings.forecast_horizons_h) the tool returns
the chances of an active period and of moderate / large moves, the volatility and the range
that should hold the price in 80 % of cases (in % and in price), as [f…] metrics.

Similar past cases: out-of-sample forecasts whose outcome was known at as_of, close to the
current one by the chances of an active period, of a moderate and of a large move (as percentile
ranks): every day whose closest hour lies within MAX_DISTANCE, so their number depends on the
situation.
What happened after them — how often the price rose or fell and how far — and examples for
the requested horizon: the closest cases that ended with a rise and with a fall (one per week),
each with its prices, change, the forecast made then and its headlines. Every
number is a metric, so the verifier checks the examples like any other number.
"""

from datetime import datetime

import pandas as pd
from scipy.stats import binomtest
from sqlalchemy import Engine, text

from crypto_rag.processing.assets import SYMBOL_ASSET
from crypto_rag.tools.base import IdAllocator, Metric, metric, price_at

SIMILAR_KINDS = ("active", "move_moderate", "move_large")
MAX_DISTANCE = 0.1  # sum of the three percentile-rank gaps, e.g. 3 + 3 + 4 percentile points
MIN_SIMILAR = 30  # days (one case per day, since neighbouring hours are one situation)
P_MAJORITY = 0.05
N_EXAMPLES_EACH = 3  # rises and falls
# Headlines about the asset (PostgreSQL word boundaries).
ASSET_PATTERN = {"BTC": r"\m(bitcoin|btc)\M", "ETH": r"\m(ethereum|ether|eth)\M"}

DESCRIPTIONS = {
    "active": "Model probability that the next {h} h of {s} after {t} UTC are an active period "
              "(1-minute volatility above its median of the previous 30 days)",
    "move_moderate": "Model probability that {s} moves more than {lvl}% in either direction "
                     "over the {h} h after {t} UTC",
    "move_large": "Model probability that {s} moves more than {lvl}% in either direction "
                  "over the {h} h after {t} UTC",
    "volatility": "Forecast realised volatility of {s} over the {h} h after {t} UTC "
                  "(from hourly log returns)",
    "range_80": "Half-width of the range expected to hold the {h}-hour price change of {s} "
                "in 80% of cases, from {t} UTC",
}  # fmt: skip


def _latest(conn, symbol: str, h: int, as_of: datetime) -> dict[str, object]:
    ts = conn.execute(
        text(
            "SELECT max(ts) FROM forecasts WHERE symbol = :s AND horizon_h = :h "
            "AND kind = 'volatility' AND ts <= :as_of"
        ),
        {"s": symbol, "h": h, "as_of": as_of},
    ).scalar()
    if ts is None:
        return {}
    rows = conn.execute(
        text(
            "SELECT DISTINCT ON (kind) kind, value, contributions, model_version FROM forecasts "
            "WHERE symbol = :s AND horizon_h = :h AND ts = :ts ORDER BY kind, created_at DESC"
        ),
        {"s": symbol, "h": h, "ts": ts},
    ).all()
    return {"ts": ts, **{r.kind: r for r in rows}}


def _case(t: pd.Timestamp, near: pd.DataFrame, dist: pd.Series) -> dict[str, object]:
    return {
        "ts": t,
        "return_pct": float(near.return_pct[t]),
        **{k: float(near[k][t]) for k in SIMILAR_KINDS},
        "distance": float(dist[t]),
    }


def similar_cases(
    engine: Engine, symbol: str, h: int, at: datetime, as_of: datetime, now: dict[str, float]
) -> dict[str, object] | None:
    """What followed past forecasts like the one made at `at` (`now`: its chances by kind):
    cases that ended by `at`."""
    with engine.connect() as conn:
        long = pd.read_sql(
            text(
                "SELECT DISTINCT ON (f.ts, f.kind) f.ts, f.kind, f.value, t.return_pct "
                "FROM forecasts f JOIN targets t "
                "ON t.symbol = f.symbol AND t.ts = f.ts AND t.horizon_h = f.horizon_h "
                "WHERE f.symbol = :s AND f.horizon_h = :h AND f.kind = ANY(:kinds) "
                "AND t.return_pct IS NOT NULL AND f.ts <= :known "
                # walk-forward and live forecasts of the same hour: the latest one
                "ORDER BY f.ts, f.kind, f.created_at DESC"
            ),
            conn,
            params={"s": symbol, "h": h, "kinds": list(SIMILAR_KINDS),
                    # ended before the current forecast was made (never the forecast itself)
                    "known": min(pd.Timestamp(as_of), pd.Timestamp(at)) - pd.Timedelta(hours=h)},
        )  # fmt: skip
    if long.empty or any(k not in now for k in SIMILAR_KINDS):
        return None
    past = long.pivot(index="ts", columns="kind", values="value")
    past["return_pct"] = long.groupby("ts").return_pct.first()
    past = past.dropna()
    past.index = pd.to_datetime(past.index, utc=True)
    # Percentile rank of v within s; ties count half, as in rank(pct=True).
    rank = lambda s, v: float(((s < v).mean() + (s <= v).mean()) / 2)  # noqa: E731
    dist = sum((past[k].rank(pct=True) - rank(past[k], now[k])).abs() for k in SIMILAR_KINDS)
    # The most similar hour of each day; the days whose hour is close enough.
    best = dist.loc[dist.groupby(dist.index.floor("D")).idxmin().to_numpy()]
    near = past.loc[best[best <= MAX_DISTANCE].sort_values().index]
    if len(near) < MIN_SIMILAR:
        return None
    ret = near.return_pct
    ups, n = int((ret > 0).sum()), int((ret != 0).sum())
    overall = float((past.return_pct > 0).sum() / max((past.return_pct != 0).sum(), 1))
    # Does the share of rises differ from the share among all past cases more than chance allows?
    p_value = float(binomtest(ups, n, overall).pvalue) if n else 1.0
    examples = []
    pattern = ASSET_PATTERN[SYMBOL_ASSET[symbol]]
    order = dist.loc[near.index].sort_values().index
    with engine.connect() as conn:
        for rising in (True, False):
            picked: list[pd.Timestamp] = []
            for t in order:
                if (ret[t] > 0) != rising:
                    continue
                if any(abs((t - u).total_seconds()) < 7 * 86400 for u in picked):
                    continue  # one example per week, so the examples are different situations
                picked.append(t)
                titles = conn.execute(
                    text(
                        "SELECT title FROM articles WHERE published_at >= :a AND published_at < :b "
                        "AND NOT is_liveblog AND (title ~* :pat) ORDER BY published_at DESC LIMIT 2"
                    ),
                    {"a": t - pd.Timedelta(hours=h), "b": t, "pat": pattern},
                ).scalars().all()  # fmt: skip
                start = price_at(engine, symbol, t.to_pydatetime(), as_of)
                end = price_at(engine, symbol, (t + pd.Timedelta(hours=h)).to_pydatetime(), as_of)
                examples.append({"ts": t, "return_pct": float(ret[t]), "p_large": float(near.move_large[t]),
                                 "start": start, "end": end, "headlines": list(titles)})  # fmt: skip
                if len(picked) == N_EXAMPLES_EACH:
                    break
    return {
        "n": len(near),
        "overall_up_share": overall * 100,
        "p_value": p_value,
        "majority": ("rise" if ups / n > overall else "fall")
        if n and p_value < P_MAJORITY
        else None,
        "up_share": float((ret > 0).mean() * 100),
        "down_share": float((ret < 0).mean() * 100),
        "median_abs_move": float(ret.abs().median()),
        "examples": examples,
        "cases": [_case(t, near, dist) for t in order],
    }


def get_forecast(
    engine: Engine,
    symbol: str,
    as_of: datetime,
    ids: IdAllocator | None = None,
    similar_horizon_h: int = 4,
) -> list[Metric]:
    from crypto_rag.config import get_settings
    from crypto_rag.forecasting.train import MOVE_LEVELS

    ids = ids or IdAllocator()
    out: list[Metric] = []
    for h in get_settings().forecast_horizons_h:
        with engine.connect() as conn:
            latest = _latest(conn, symbol, h, as_of)
        if not latest:
            continue
        ts = latest["ts"]
        t = ts.strftime("%Y-%m-%d %H:%M")
        age_h = (pd.Timestamp(as_of) - pd.Timestamp(ts)).total_seconds() / 3600
        if age_h >= 2:  # the forecaster was not running (e.g. the host slept): say so
            t += f" — made {age_h:.0f} hours before the query, the latest available"
        moderate, large = MOVE_LEVELS[h]
        common = {"prefix": "f", "ts": ts.isoformat(), "horizon_h": h}
        # Thresholds are numbers in the answer too, so they are metrics the answer can cite.
        for name, lvl in (("move_moderate_level", moderate), ("move_large_level", large)):
            kind = "moderate" if "moderate" in name else "large"
            out.append(metric(ids, name, lvl, "%", 1 if lvl % 1 else 0,
                              f"Threshold of a {kind} {h}-hour move of {symbol} (either direction)", **common))  # fmt: skip
        for kind, lvl in (("active", None), ("move_moderate", moderate), ("move_large", large)):
            r = latest.get(kind)
            if r is None:
                continue
            top = sorted(r.contributions.items(), key=lambda kv: -abs(kv[1]))[:5]
            desc = DESCRIPTIONS[kind].format(s=symbol, h=h, t=t, lvl=lvl)
            out.append(metric(ids, kind, r.value * 100, "%", 1, desc, **common,
                              model_version=r.model_version, top_contributions=dict(top)))  # fmt: skip
            if kind == "move_large":
                # The usual level, so the answer can say whether this chance is high or low.
                with engine.connect() as conn:
                    usual = conn.execute(
                        text(
                            "SELECT avg(value) FROM forecasts WHERE symbol = :s AND horizon_h = :h "
                            "AND kind = 'move_large' AND ts < :ts AND ts >= :ts - interval '30 days'"
                        ),
                        {"s": symbol, "h": h, "ts": ts},
                    ).scalar()
                if usual is not None:
                    out.append(metric(ids, "move_large_usual", usual * 100, "%", 0,
                                      f"Usual level of that chance: its average over the 30 days before {t} UTC",
                                      **common))  # fmt: skip
        vol = latest.get("volatility")
        if vol is not None:
            desc = DESCRIPTIONS["volatility"].format(s=symbol, h=h, t=t)
            out.append(metric(ids, "volatility", vol.value * 100, "%", 2, desc, **common,
                              model_version=vol.model_version))  # fmt: skip
        rng = latest.get("range_80")
        price = price_at(engine, symbol, ts, as_of)
        if rng is not None and price:
            desc = DESCRIPTIONS["range_80"].format(s=symbol, h=h, t=t)
            out.append(metric(ids, "range_80_level", 80, "%", 0,
                              f"Share of cases the {h}-hour range of {symbol} is meant to hold", **common))  # fmt: skip
            out.append(metric(ids, "range_80", rng.value * 100, "%", 2, desc, **common))
            for name, sign in (("range_80_low", -1), ("range_80_high", 1)):
                out.append(metric(
                    ids, name, price * (1 + sign * rng.value), "USD", 0,
                    f"{'Lower' if sign < 0 else 'Upper'} bound of that 80% range for {symbol} "
                    f"(price {price:,.0f} USD at {t} UTC)", **common,
                ))  # fmt: skip
        if h != similar_horizon_h:
            continue
        now = {k: latest[k].value for k in SIMILAR_KINDS if k in latest}
        sim = similar_cases(engine, symbol, h, ts, as_of, now)
        if sim:
            what = f"{sim['n']} past cases (one per day) similar to this {h}-hour forecast of {symbol} " \
                   "(chances of an active period, a moderate and a large move), outcome known before the query"  # fmt: skip
            verdict = (
                f"MORE OFTEN {'ROSE' if sim['majority'] == 'rise' else 'FELL'} than in all past cases "
                f"(binomial test p = {sim['p_value']:.3f}): the majority may be stated"
                if sim["majority"] else
                f"no majority: rises and falls differ from all past cases ({sim['overall_up_share']:.0f}% rises) "
                f"no more than chance allows (binomial test p = {sim['p_value']:.2f}); say they were about even"
            )  # fmt: skip
            out.append(metric(ids, "similar_n", sim["n"], "", 0,
                              f"Number of the {what}", **common))  # fmt: skip
            out.append(metric(ids, "similar_up_share", sim["up_share"], "%", 0,
                              f"Share of the {what} in which the price rose. Verdict: {verdict}",
                              **common, majority=sim["majority"], p_value=round(sim["p_value"], 4)))  # fmt: skip
            out.append(metric(ids, "similar_down_share", sim["down_share"], "%", 0,
                              f"Share of the {what} in which the price fell", **common))  # fmt: skip
            out.append(metric(ids, "similar_median_move", sim["median_abs_move"], "%", 2,
                              f"Median |price change| over {h} h in the {what}", **common))  # fmt: skip
            for e in sim["examples"]:
                when = e["ts"].strftime("%Y-%m-%d %H:%M")
                head = "; ".join(e["headlines"]) or "no headlines about the asset"
                ex = {
                    "prefix": "f",
                    "ts": e["ts"].isoformat(),
                    "horizon_h": h,
                    "headlines": e["headlines"],
                }
                label = f"similar case {when} UTC (headlines before it: {head})"
                out.append(metric(ids, "example_change", e["return_pct"], "%", 1,
                                  f"Price change of {symbol} over the {h} h after the {label}", **ex))  # fmt: skip
                for name, val, what_ in (("example_start_price", e["start"], "at the start"),
                                         ("example_end_price", e["end"], f"{h} h later")):  # fmt: skip
                    if val:
                        out.append(metric(ids, name, val, "USD", 0,
                                          f"Price of {symbol} {what_} of the {label}", **ex))  # fmt: skip
                out.append(metric(ids, "example_p_large", e["p_large"] * 100, "%", 1,
                                  f"Chance of a move over {large}% the model gave then, in the {label}", **ex))  # fmt: skip
    return out
