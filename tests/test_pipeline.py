import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from salesintel import expansion, forecast, kpis, segmentation
from salesintel.cleaning import clean_orders, parse_dates, standardise
from salesintel.data import CITY_REF, generate_orders


@pytest.fixture(scope="module")
def cleaned():
    raw = generate_orders(n_orders=15000, seed=3)
    return raw, *clean_orders(raw)


def test_mixed_date_formats_parse():
    s = pd.Series(["2023-03-05", "05/03/2023", "garbage"])
    out = parse_dates(s)
    assert out.iloc[0] == out.iloc[1] == pd.Timestamp("2023-03-05") and pd.isna(out.iloc[2])


def test_standardise_aliases_and_typos():
    canon = ["Rajasthan", "Gujarat"]
    out, _, _ = standardise(pd.Series(["rajasthan ", "RJ", "Gujrat", "Atlantis"]), canon, {}, {"RJ": "Rajasthan"})
    assert out.tolist()[:3] == ["Rajasthan", "Rajasthan", "Gujarat"] and pd.isna(out.iloc[3])


def test_clean_output_is_consistent(cleaned):
    raw, df, rep = cleaned
    assert df["order_id"].is_unique
    assert (df["quantity"] > 0).all() and df["unit_price"].notna().all()
    assert set(df["state"]) <= set(CITY_REF["state"]) and set(df["city"]) <= set(CITY_REF["city"])
    assert df["city"].map(CITY_REF.set_index("city")["state"]).eq(df["state"]).all()
    assert rep.rows_in == len(raw) and rep.rows_out == len(df) < len(raw)
    assert rep.steps["duplicates_removed"] > 0


def test_revenue_formula(cleaned):
    _, df, _ = cleaned
    row = df.iloc[0]
    assert row["revenue"] == pytest.approx(row["quantity"] * row["unit_price"] * (1 - row["discount_pct"] / 100), abs=0.01)


def test_regional_shares_sum_to_one(cleaned):
    _, df, _ = cleaned
    for level in ("city", "state"):
        t = kpis.regional_table(df, level)
        assert t["revenue_share"].sum() == pytest.approx(1) and t["potential_share"].sum() == pytest.approx(1)


def test_forecast_shapes_and_backtest(cleaned):
    _, df, _ = cleaned
    m = kpis.monthly_revenue(df)
    fc = forecast.forecast(m, 6)
    assert len(fc) == 6 and (fc["lower_80"] <= fc["forecast"]).all() and (fc["forecast"] <= fc["upper_80"]).all()
    bt = forecast.backtest(m)
    assert bt["holt_winters_mape"] >= 0 and bt["seasonal_naive_mape"] >= 0


def test_expansion_ranking_and_stability(cleaned):
    _, df, _ = cleaned
    city, state = kpis.regional_table(df, "city"), kpis.regional_table(df, "state")
    states, cities = expansion.top_picks(city, state)
    assert len(states) == 5 and len(cities) == 10 and (cities["tier"] == 2).all()
    assert states["opportunity_score"].is_monotonic_decreasing
    stab = expansion.rank_stability(city[city["tier"] == 2], 10, "city", n_sims=50)
    assert stab["share_of_scenarios_in_top_n"].between(0, 1).all()


def test_segments_cover_all_customers(cleaned):
    _, df, _ = cleaned
    seg, info = segmentation.segment(df)
    assert len(seg) == df["customer_id"].nunique() and info["chosen_k"] in range(2, 7)
