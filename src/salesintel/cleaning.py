"""Cleaning: parse mixed dates, standardise state/city names, drop duplicates, handle bad values.

Every step records what it changed in a ``CleaningReport`` so data-quality claims are auditable.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import CITY_ALIASES, CITY_REF, STATE_ALIASES

STATE_ABBR = {"RJ": "Rajasthan", "MH": "Maharashtra", "UP": "Uttar Pradesh", "U.P.": "Uttar Pradesh",
              "TN": "Tamil Nadu", "KA": "Karnataka", "GJ": "Gujarat"}


@dataclass
class CleaningReport:
    rows_in: int = 0
    rows_out: int = 0
    steps: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"rows_in": self.rows_in, "rows_out": self.rows_out, **self.steps}


def _canonical_lookup(canon: list[str], extra: dict[str, list[str]], abbr: dict | None = None) -> dict:
    lookup = {c.lower(): c for c in canon}
    for k, alts in extra.items():
        for a in alts:
            lookup[a.strip().lower()] = k
    for a, k in (abbr or {}).items():
        lookup[a.lower()] = k
    return lookup


def standardise(series: pd.Series, canon: list[str], extra: dict, abbr: dict | None = None,
                cutoff: float = 0.82) -> tuple[pd.Series, int, int]:
    """Map values to canonical names: exact/alias lookup first, then fuzzy match, else NaN."""
    lookup = _canonical_lookup(canon, extra, abbr)
    keys = list(lookup)
    cache: dict[str, str | None] = {}
    n_fuzzy = 0

    def f(v):
        nonlocal n_fuzzy
        if pd.isna(v):
            return None
        k = str(v).strip().lower()
        if k in lookup:
            return lookup[k]
        if k not in cache:
            m = difflib.get_close_matches(k, keys, n=1, cutoff=cutoff)
            cache[k] = lookup[m[0]] if m else None
            n_fuzzy += 1 if m else 0
        return cache[k]

    out = series.map(f)
    changed = int((out.fillna("") != series.fillna("")).sum())
    return out, changed, int(out.isna().sum() - series.isna().sum())


def parse_dates(s: pd.Series) -> pd.Series:
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    return iso.fillna(dmy)


def clean_orders(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    rep = CleaningReport(rows_in=len(raw))
    df = raw.copy()

    df["order_date"] = parse_dates(df["order_date"])
    rep.steps["unparseable_dates_dropped"] = int(df["order_date"].isna().sum())
    df = df.dropna(subset=["order_date"])

    before = len(df)
    df = df.drop_duplicates(subset=["order_id"])
    rep.steps["duplicates_removed"] = before - len(df)

    df["state"], ch, unmapped = standardise(df["state"], sorted(CITY_REF["state"].unique()), STATE_ALIASES, STATE_ABBR)
    rep.steps["state_values_standardised"], rep.steps["state_unmapped"] = ch, max(unmapped, 0)
    df["city"], ch, unmapped = standardise(df["city"], sorted(CITY_REF["city"].unique()), CITY_ALIASES)
    rep.steps["city_values_standardised"] = ch

    # Missing city: infer from customer_id prefix would be fragile, so recover it from the customer's other orders.
    cust_city = df.dropna(subset=["city"]).groupby("customer_id")["city"].agg(lambda s: s.mode().iat[0])
    missing = df["city"].isna()
    df.loc[missing, "city"] = df.loc[missing, "customer_id"].map(cust_city)
    rep.steps["city_recovered_from_customer"] = int(missing.sum() - df["city"].isna().sum())
    df = df.dropna(subset=["city"])
    # Make state consistent with the reference table once city is known.
    df["state"] = df["city"].map(CITY_REF.set_index("city")["state"])

    neg = df["quantity"] <= 0
    rep.steps["non_positive_quantity_removed"] = int(neg.sum())
    df = df[~neg]

    # Missing prices are imputed with the category median (flagged so analysts can exclude them).
    df["price_imputed"] = df["unit_price"].isna()
    med = df.groupby("category")["unit_price"].transform("median")
    df["unit_price"] = df["unit_price"].fillna(med)
    rep.steps["unit_price_imputed"] = int(df["price_imputed"].sum())

    df["revenue"] = (df["quantity"] * df["unit_price"] * (1 - df["discount_pct"] / 100)).round(2)
    df = df.merge(CITY_REF[["city", "tier", "potential_index"]], on="city", how="left")
    df["month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()
    rep.rows_out = len(df)
    return df.reset_index(drop=True), rep
