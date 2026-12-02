"""End-to-end pipeline: raw orders -> clean -> KPIs -> forecast -> segments -> expansion picks -> Excel + CSVs.

Usage:  python scripts/run_pipeline.py [--orders path/to/orders.csv]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from salesintel import expansion, forecast, kpis, segmentation
from salesintel.cleaning import clean_orders
from salesintel.data import generate_orders

OUT = ROOT / "outputs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", type=Path, help="real orders CSV; omit to use synthetic data")
    args = ap.parse_args()
    (OUT / "bi_exports").mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.orders) if args.orders else generate_orders()
    df, rep = clean_orders(raw)
    print("Cleaning:", json.dumps(rep.as_dict()))

    city_tbl, state_tbl = kpis.regional_table(df, "city"), kpis.regional_table(df, "state")
    monthly = kpis.monthly_revenue(df)

    bt = forecast.backtest(monthly)
    fc = forecast.forecast(monthly)

    seg_df, seg_info = segmentation.segment(df)
    top_states, top_cities = expansion.top_picks(city_tbl, state_tbl)
    stab_states = expansion.rank_stability(state_tbl, 5, "state")
    stab_cities = expansion.rank_stability(city_tbl[city_tbl["tier"] == 2], 10, "city")

    report = {"cleaning": rep.as_dict(), "headline": kpis.headline(df), "forecast_backtest": bt,
              "segmentation": seg_info,
              "top_states": top_states[["state", "opportunity_score"]].round(3).to_dict("records"),
              "top_tier2_cities": top_cities[["city", "state", "opportunity_score"]].round(3).to_dict("records")}
    (OUT / "report.json").write_text(json.dumps(report, indent=2, default=float))

    # ---- exports for Power BI / Tableau and an Excel workbook ----------------
    exports = {"fact_orders": df, "kpi_city": city_tbl, "kpi_state": state_tbl, "customer_segments": seg_df,
               "forecast": fc, "top_states": top_states, "top_tier2_cities": top_cities,
               "stability_states": stab_states, "stability_cities": stab_cities}
    for name, t in exports.items():
        t.to_csv(OUT / "bi_exports" / f"{name}.csv", index=False)
    with pd.ExcelWriter(OUT / "sales_intelligence.xlsx") as xl:
        for name, t in exports.items():
            if name != "fact_orders":
                t.to_excel(xl, sheet_name=name[:31], index=False)

    # ---- charts -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(monthly.index, monthly.values, label="Actual", color="#4C78A8")
    ax.plot(fc["month"], fc["forecast"], label="Forecast", color="#F58518", linestyle="--")
    ax.fill_between(fc["month"], fc["lower_80"], fc["upper_80"], color="#F58518", alpha=0.2, label="~80% interval")
    ax.set_title("Monthly revenue and 6-month forecast")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "forecast.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(top_cities["city"][::-1], top_cities["opportunity_score"][::-1], color="#54A24B")
    ax.set_title("Top Tier-II expansion candidates (opportunity score)")
    fig.tight_layout()
    fig.savefig(OUT / "top_cities.png", dpi=150)
    plt.close(fig)

    print(json.dumps({k: report[k] for k in ("headline", "forecast_backtest", "top_states", "top_tier2_cities")}, indent=2))
    print("Segmentation: k =", seg_info["chosen_k"], seg_info["silhouette_by_k"])
    print("Stability (states):\n", stab_states.head(8).to_string(index=False))
    print("Stability (cities):\n", stab_cities.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
