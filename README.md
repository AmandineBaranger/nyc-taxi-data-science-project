# NYC Yellow Taxi Data Science Project (March 2026)

Final project of the **Programming for Data Science** course: a KDD analysis of the NYC Yellow Taxi trip records of March 2026 with a visualization dashboard.

## Team & Repository
- **Team leader**: Amandine Baranger
- **Team members**: Amandine Baranger, Ambre Debrou, Felicia Afonso
- **GitHub repository**: https://github.com/AmandineBaranger/nyc-taxi-data-science-project

## Dataset
- `data/yellow_tripdata_2026-03.parquet`: NYC TLC Yellow Taxi Trip Records, March 2026 (3,952,451 trips, 20 columns). Source: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- `data/taxi_zone_lookup.csv`: NYC Taxi Zone lookup table (borough and zone name of the 265 location IDs), from the same page.

The dataset is multidimensional: **temporal** (pickup/dropoff date and time), **spatial** (pickup/dropoff taxi zone and borough) and **analytical** (distance, passengers, payment type, fare, tip, total amount).

## Project Structure
```
├── Baranger_notebook.ipynb   # Main deliverable: documented step-by-step analysis + main()
├── src/main.py               # Same functions as the notebook, runnable as a script
├── dashboard/
│   ├── app.py                # Launches the pipeline and generates the dashboard
│   ├── dashboard.png         # Dashboard image (4 queries, team, dataset)
│   └── dashboard.html        # Standalone HTML evidence that the dashboard works
├── data/                     # Input data (see above)
└── requirements.txt          # Python dependencies
```
The presentation slides (`Baranger_slides.pdf`) are submitted separately on DVLC.

## Methodology & Key Findings
1. **Exploration & cleaning**: join trips with pickup (`PU_`) and dropoff (`DO_`) zones; audit of types, missing values and ranges. The 945,748 rows with missing values are exactly the trips with `payment_type = 0` (no payment metadata) and are kept. Out-of-range dates, non-positive or extreme distances/amounts and durations outside 1-180 min are removed → **3,750,872 trips kept (5.1% removed)**.
2. **Query 1 - Grouping by pickup borough**: Manhattan = 86% of trips (short, ~17.7 USD); Queens = 8.8% of trips but long, expensive airport trips (11.4 miles, ~49.5 USD).
3. **Query 2 - Frequent pattern mining (Apriori)** on a 100,000-trip sample: *Queens pickup → long trip* (confidence 0.80, lift 5.0), *Queens → long trip paid by card* (lift 5.9); short evening-rush trips inside Manhattan are paid by card in 76% of cases.
4. **Query 3 - Temporal analysis & forecasting**: strong weekly cycle (low on Sunday/Monday, peak Thursday-Saturday). An additive Holt-Winters model (weekly seasonality) evaluated on March 25-31 reaches **MAPE 5.3%** vs 8.4% for a naive t-7 baseline, then forecasts April 1-7, 2026.
5. **Query 4 - Spatial clustering (K-Means, k = 4)** of 232 pickup zones on trip volume, distance, fare and tip (k chosen with elbow + silhouette): Manhattan core, airports, secondary hubs and peripheral zones.

## How to Run
```bash
# 1. Install the dependencies
pip install -r requirements.txt

# 2. Open the notebook and run all cells (Kernel > Restart & Run All)
jupyter notebook Baranger_notebook.ipynb

# Or run the full pipeline as a script (from the project root)
python -m src.main

# Or only regenerate the dashboard (PNG + HTML in dashboard/)
python -m dashboard.app
```
