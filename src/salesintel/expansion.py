"""Expansion prioritisation: rank states and Tier-II cities by opportunity, and test how stable the ranking is.

Score = w_gap * percentile(share_gap) + w_growth * percentile(yoy_growth) + w_aov * percentile(aov)

* share_gap    : potential share minus revenue share (positive = under-penetrated)
* yoy_growth   : momentum, so we expand where the brand is already gaining
* aov          : average order value, a proxy for the profitability of a market

The weights are **assumptions**. ``rank_stability`` perturbs them to show which picks are robust.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_WEIGHTS = {"share_gap": 0.45, "yoy_growth": 0.35, "aov": 0.20}


def score(table: pd.DataFrame, weights: dict | None = None, min_revenue_pct: float = 0.02) -> pd.DataFrame:
    w = weights or DEFAULT_WEIGHTS
    t = table.dropna(subset=["yoy_growth"]).copy()
    # Ignore tiny markets whose growth rates are noise.
    t = t[t["revenue"] >= t["revenue"].quantile(min_revenue_pct)]
    for col in w:
        t[f"{col}_pct"] = t[col].rank(pct=True)
    t["opportunity_score"] = sum(w[c] * t[f"{c}_pct"] for c in w)
    return t.sort_values("opportunity_score", ascending=False).reset_index(drop=True)


def top_picks(city_tbl: pd.DataFrame, state_tbl: pd.DataFrame, n_states: int = 5, n_cities: int = 10,
              weights: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    states = score(state_tbl, weights).head(n_states)
    tier2 = score(city_tbl[city_tbl["tier"] == 2], weights).head(n_cities)
    return states, tier2


def rank_stability(table: pd.DataFrame, top_n: int, key: str, n_sims: int = 500, seed: int = 0) -> pd.DataFrame:
    """Share of random weight vectors (Dirichlet around the defaults) in which each region stays in the top N."""
    rng = np.random.default_rng(seed)
    base = np.array(list(DEFAULT_WEIGHTS.values()))
    counts: dict[str, int] = {}
    for _ in range(n_sims):
        w = rng.dirichlet(base * 20)
        picks = score(table, dict(zip(DEFAULT_WEIGHTS, w))).head(top_n)[key]
        for p in picks:
            counts[p] = counts.get(p, 0) + 1
    out = pd.Series(counts, name="share_of_scenarios_in_top_n").div(n_sims).sort_values(ascending=False)
    return out.rename_axis(key).reset_index()
