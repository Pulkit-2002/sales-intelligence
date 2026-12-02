"""Headline KPIs and regional performance tables."""
from __future__ import annotations

import pandas as pd


def headline(df: pd.DataFrame) -> dict:
    last12 = df[df["order_date"] > df["order_date"].max() - pd.DateOffset(years=1)]
    prev12 = df[(df["order_date"] <= df["order_date"].max() - pd.DateOffset(years=1))
                & (df["order_date"] > df["order_date"].max() - pd.DateOffset(years=2))]
    rev_l, rev_p = last12["revenue"].sum(), prev12["revenue"].sum()
    return {"revenue_last_12m": round(float(rev_l), 2), "revenue_prev_12m": round(float(rev_p), 2),
            "yoy_growth_pct": round(100 * (rev_l / rev_p - 1), 2) if rev_p else None,
            "orders_last_12m": int(last12["order_id"].nunique()),
            "customers_last_12m": int(last12["customer_id"].nunique()),
            "avg_order_value": round(float(last12["revenue"].mean()), 2)}


def regional_table(df: pd.DataFrame, level: str = "city") -> pd.DataFrame:
    """Per-region KPIs for the last 12 months with YoY growth versus the 12 months before."""
    end = df["order_date"].max()
    cur = df[df["order_date"] > end - pd.DateOffset(years=1)]
    prev = df[(df["order_date"] <= end - pd.DateOffset(years=1)) & (df["order_date"] > end - pd.DateOffset(years=2))]
    keys = ["state"] if level == "state" else ["city", "state", "tier"]
    g = cur.groupby(keys).agg(revenue=("revenue", "sum"), orders=("order_id", "nunique"),
                              customers=("customer_id", "nunique"), aov=("revenue", "mean"))
    g["revenue_prev"] = prev.groupby(keys)["revenue"].sum()
    g = g.reset_index()
    ref = df.drop_duplicates("city")
    if level == "state":
        pot = ref.groupby("state")["potential_index"].sum()
        g["potential_index"] = g["state"].map(pot)
    else:
        g["potential_index"] = g["city"].map(ref.set_index("city")["potential_index"])
    g["yoy_growth"] = (g["revenue"] / g["revenue_prev"] - 1).where(g["revenue_prev"] > 0)
    g["revenue_share"] = g["revenue"] / g["revenue"].sum()
    g["potential_share"] = g["potential_index"] / g["potential_index"].sum()
    g["share_gap"] = g["potential_share"] - g["revenue_share"]  # positive = under-penetrated
    return g.sort_values("revenue", ascending=False).reset_index(drop=True)


def monthly_revenue(df: pd.DataFrame) -> pd.Series:
    s = df.groupby("month")["revenue"].sum().sort_index()
    # Drop a partial last month so it does not look like a collapse.
    last = df["order_date"].max()
    if last.day < last.days_in_month - 3:
        s = s.iloc[:-1]
    return s
