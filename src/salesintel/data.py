"""Synthetic regional sales data with realistic mess, plus a city reference table.

Everything here is **synthetic**. City tiers and the market-potential index are illustrative assumptions,
not official statistics. Swap in your own orders file and reference table (see README) for real analysis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# (city, state, tier, market_potential_index 1-100 -- illustrative)
CITIES = [
    ("Mumbai", "Maharashtra", 1, 95), ("Pune", "Maharashtra", 1, 72), ("Nagpur", "Maharashtra", 2, 38),
    ("Nashik", "Maharashtra", 2, 30), ("Delhi", "Delhi", 1, 98), ("Bengaluru", "Karnataka", 1, 90),
    ("Mysuru", "Karnataka", 2, 28), ("Hubballi", "Karnataka", 2, 24), ("Chennai", "Tamil Nadu", 1, 85),
    ("Coimbatore", "Tamil Nadu", 2, 42), ("Madurai", "Tamil Nadu", 2, 31), ("Hyderabad", "Telangana", 1, 88),
    ("Warangal", "Telangana", 2, 22), ("Kolkata", "West Bengal", 1, 80), ("Siliguri", "West Bengal", 2, 26),
    ("Ahmedabad", "Gujarat", 1, 78), ("Surat", "Gujarat", 2, 55), ("Vadodara", "Gujarat", 2, 40),
    ("Rajkot", "Gujarat", 2, 34), ("Jaipur", "Rajasthan", 2, 58), ("Jodhpur", "Rajasthan", 2, 30),
    ("Udaipur", "Rajasthan", 2, 25), ("Kota", "Rajasthan", 2, 27), ("Lucknow", "Uttar Pradesh", 2, 52),
    ("Kanpur", "Uttar Pradesh", 2, 44), ("Varanasi", "Uttar Pradesh", 2, 33), ("Agra", "Uttar Pradesh", 2, 35),
    ("Indore", "Madhya Pradesh", 2, 50), ("Bhopal", "Madhya Pradesh", 2, 41), ("Chandigarh", "Chandigarh", 2, 36),
    ("Ludhiana", "Punjab", 2, 37), ("Amritsar", "Punjab", 2, 29), ("Kochi", "Kerala", 2, 46),
    ("Thiruvananthapuram", "Kerala", 2, 32), ("Patna", "Bihar", 2, 39), ("Bhubaneswar", "Odisha", 2, 34),
]
CITY_REF = pd.DataFrame(CITIES, columns=["city", "state", "tier", "potential_index"])
CATEGORIES = {"Beverages": 60, "Snacks": 35, "Personal Care": 120, "Home Care": 90, "Staples": 150}

STATE_ALIASES = {"Rajasthan": ["rajasthan", "RAJASTHAN", "Rajastan", "RJ", "Rajasthan "],
                 "Maharashtra": ["maharashtra", "Maharastra", "MH", "MAHARASHTRA "],
                 "Uttar Pradesh": ["UP", "uttar pradesh", "Uttar Pradesh ", "U.P."],
                 "Tamil Nadu": ["tamil nadu", "TN", "Tamilnadu"],
                 "Karnataka": ["karnataka", "KA", "Karnatka"], "Gujarat": ["gujarat", "GJ", "Gujrat"]}
CITY_ALIASES = {"Bengaluru": ["Bangalore", "bengaluru", "Bengalore"], "Mumbai": ["Bombay", "mumbai"],
                "Kolkata": ["Calcutta", "kolkata"], "Jaipur": ["jaipur", "Jaipur "], "Pune": ["pune", "Poona"],
                "Delhi": ["New Delhi", "delhi"], "Chennai": ["Madras", "chennai"]}


def generate_orders(n_orders: int = 60000, seed: int = 11, months: int = 36) -> pd.DataFrame:
    """Orders with seasonality, city-specific growth, and deliberate data-quality problems."""
    rng = np.random.default_rng(seed)
    n_c = len(CITY_REF)
    pot = CITY_REF["potential_index"].values.astype(float)
    # Company coverage is uneven: some high-potential cities are under-served (that is the opportunity).
    coverage = np.clip(rng.beta(2, 2, n_c) + 0.15 * (CITY_REF["tier"].values == 1), 0.08, 1.0)
    base_w = pot * coverage
    growth = rng.normal(0.12, 0.10, n_c)  # annual growth per city

    start = pd.Timestamp("2022-01-01")
    month_idx = rng.integers(0, months, n_orders)
    seasonal = 1 + 0.35 * np.isin((start.month - 1 + month_idx) % 12, [9, 10]) + 0.12 * np.isin(
        (start.month - 1 + month_idx) % 12, [2, 3])
    city_idx = np.empty(n_orders, dtype=int)
    for m in range(months):
        sel = np.where(month_idx == m)[0]
        w = base_w * (1 + growth) ** (m / 12)
        city_idx[sel] = rng.choice(n_c, size=len(sel), p=w / w.sum())
    # Thin out orders in off-season months to create the seasonal pattern
    keep = rng.random(n_orders) < seasonal / seasonal.max()
    month_idx, city_idx = month_idx[keep], city_idx[keep]
    n = len(month_idx)

    cats = rng.choice(list(CATEGORIES), size=n, p=[0.25, 0.2, 0.2, 0.15, 0.2])
    unit = np.array([CATEGORIES[c] for c in cats]) * rng.normal(1, 0.08, n)
    customers_per_city = (pot * 6).astype(int) + 20
    cust_local = (rng.random(n) ** 1.6 * customers_per_city[city_idx]).astype(int)

    df = pd.DataFrame({
        "order_id": np.arange(1, n + 1),
        "order_date": start + pd.to_timedelta(month_idx * 30 + rng.integers(0, 30, n), unit="D"),
        "customer_id": [f"C{ci:02d}-{cl:04d}" for ci, cl in zip(city_idx, cust_local)],
        "state": CITY_REF["state"].values[city_idx], "city": CITY_REF["city"].values[city_idx],
        "category": cats, "quantity": rng.integers(1, 12, n),
        "unit_price": unit.round(2), "discount_pct": rng.choice([0, 0, 0, 5, 10, 15], n),
    })

    # ---- inject mess ----------------------------------------------------
    for canon, alts in STATE_ALIASES.items():
        m = (df["state"] == canon) & (rng.random(n) < 0.25)
        df.loc[m, "state"] = rng.choice(alts, m.sum())
    for canon, alts in CITY_ALIASES.items():
        m = (df["city"] == canon) & (rng.random(n) < 0.25)
        df.loc[m, "city"] = rng.choice(alts, m.sum())
    df.loc[rng.random(n) < 0.02, "city"] = None
    df.loc[rng.random(n) < 0.01, "unit_price"] = None
    df.loc[rng.random(n) < 0.004, "quantity"] = -df["quantity"]  # returns / entry errors
    as_str = rng.random(n) < 0.15
    df["order_date"] = df["order_date"].dt.strftime("%Y-%m-%d").astype(object)
    df.loc[as_str, "order_date"] = pd.to_datetime(df.loc[as_str, "order_date"]).dt.strftime("%d/%m/%Y")
    dupes = df.sample(frac=0.012, random_state=seed)
    return pd.concat([df, dupes], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
