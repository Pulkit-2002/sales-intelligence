# Regional Sales Intelligence

A data-analyst portfolio project that mirrors a common business task: take messy regional sales data, clean it,
measure performance, forecast demand, segment customers, and recommend **which states and Tier-II cities to
expand into**, along with how much to trust that recommendation.

> **Data note.** All data here is **synthetic**. Cities, states and tiers are real names, but the market
> potential index, sales volumes and customer behaviour are generated. Nothing here reflects any real company.
> The data was built with deliberate problems (typos, abbreviations, duplicates, mixed date formats, missing
> values) so the cleaning step has real work to do. To run on your own data, see "Using your own data".

## What it does

| Step | Module | Output |
|---|---|---|
| 1. Clean | `cleaning.py` | Parses mixed dates, standardises state/city (aliases, abbreviations, fuzzy match), removes duplicates and bad rows, imputes missing prices (flagged), with an audit report of every change |
| 2. Measure | `kpis.py` | Revenue, YoY growth, AOV, customers, revenue share vs market-potential share per city and state |
| 3. Forecast | `forecast.py` | Holt-Winters forecast with prediction band, **backtested against a seasonal-naive baseline** |
| 4. Segment | `segmentation.py` | RFM features and K-Means, with k chosen by silhouette score |
| 5. Prioritise | `expansion.py` | Opportunity score for the top 5 states and top 10 Tier-II cities, plus a **weight-sensitivity test** |
| 6. Deliver | `scripts/run_pipeline.py` | Excel workbook, BI-ready CSVs, charts, `report.json` |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_pipeline.py     # about 10 seconds
pytest -q tests                    # 8 tests
```

Outputs land in `outputs/`: `sales_intelligence.xlsx`, `report.json`, `forecast.png`, `top_cities.png`, and
`bi_exports/*.csv` for Power BI or Tableau.

## Results on the synthetic data

**Cleaning:** 48,432 raw rows became 47,635 clean rows. It removed 574 duplicate orders and 193 non-positive
quantities, standardised about 5.6k state values and 3.6k city values, recovered 921 missing cities from each
customer's other orders, and imputed 466 missing prices with the category median.

**Headline (last 12 months):** revenue 8.28M, up 2.4% year on year, 16,198 orders, 7,389 customers, AOV 511.

**Forecast, honest result:** on a 6-month holdout the Holt-Winters model got a MAPE of **4.74%** versus
**4.62%** for the seasonal-naive baseline. **The model did not beat the baseline**, so it adds no accuracy over
"repeat last year's pattern" on this series. The forecast is included as a planning aid, not as an improvement
over the baseline. The band is an approximation based on in-sample residuals.

**Segmentation:** the silhouette score picked **k = 2** (0.43), giving "Champions" (6,229 customers, 6.4 orders
on average, recency 137 days) and "Lapsed low spend" (3,907 customers, recency 462 days). Finer 4-way
segments scored worse (0.33), so any 4-segment marketing split would be a business choice, not something
the data demands.

**Expansion picks (default weights: 45% market-share gap, 35% growth, 20% AOV):**

* Top states: Karnataka, Rajasthan, Maharashtra, Uttar Pradesh, Tamil Nadu
* Top Tier-II cities: Rajkot, Jaipur, Warangal, Mysuru, Nagpur, Indore, Lucknow, Vadodara, Jodhpur, Agra

**How robust are the picks?** The weights are assumptions, so the project re-ranks under 500 random weight sets.
Karnataka, Maharashtra and Rajasthan stay in the top 5 states in at least 99.6% of scenarios, but Tamil Nadu
(80%) and Uttar Pradesh (64%) are weaker picks. Rajkot, Jaipur and Nagpur are in the top 10 cities in every
scenario, while Jodhpur (55%) is borderline. Treat the borderline names as "worth a closer look", not as
decisions.

## Methodology notes and limits

* **Opportunity score** is a weighted average of percentile ranks of share gap (potential share minus revenue
  share), YoY growth and AOV. Percentile ranks make the three scales comparable but ignore the size of the
  differences.
* The **market-potential index is a synthetic proxy**. In real work you would replace it with population,
  income, retail density or category demand data, and that choice matters more than any modelling step.
* A **projected increase in sales footprint** should come from a stated assumption (for example, "reach the
  revenue share these cities would have if they matched peers at the same potential") and should be labelled a
  projection. This project does not make such a claim.
* Cities with the lowest 2% of revenue are excluded from ranking because their growth rates are noise.
* No causal claim is made: a high score means a city *looks* under-served relative to the proxy, not that
  expanding there will work.

## Using your own data

Provide a CSV with columns `order_id, order_date, customer_id, state, city, category, quantity, unit_price,
discount_pct` and run `python scripts/run_pipeline.py --orders your_orders.csv`. Edit `CITY_REF` in
`src/salesintel/data.py` with your own cities, tiers and potential index, and add your own spellings to the
alias maps in the same file.

## Dashboards

`outputs/bi_exports/` is a ready star-schema feed. Suggested layout for the dashboard:

1. **Overview:** KPI cards (revenue, YoY, customers, AOV), monthly revenue line with forecast, state map.
2. **Regions:** revenue share vs potential share scatter by city, with a tier slicer.
3. **Expansion:** ranked table of opportunity scores, with the stability percentage next to each name.

The `.pbix` and `.twbx` files are not included because they are built in the desktop apps.

## Layout

```
src/salesintel/   library       scripts/   pipeline entry point
tests/            pytest suite  outputs/   generated (git-ignored except charts)
```

## License

MIT
