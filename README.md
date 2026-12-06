# NYC Yellow Taxi Data Science Project (March 2026)

## Project Overview
This project analyzes New York City Yellow Taxi trip records for **March 2026** (`yellow_tripdata_2026-03.parquet`) enriched with the NYC Taxi Zone lookup table (`taxi_zone_lookup.csv`)—totaling 3,952,451 rows and 28 columns before cleaning. Following a KDD-style workflow, the project explores and cleans the dataset, extracts mobility and revenue indicators, forecasts short-term daily demand, groups pickup zones into clusters, and presents the results through a notebook and a dashboard.

## Team & Repository
- **Team Leader**: [FirstName FamilyName]
- **Team Members**: Amandine Baranger, Ambre Debrou, Felicia Afonso
- **GitHub Repository**: [https://github.com/...]

## Project Structure
- `Baranger_notebook.ipynb` *(or `familyNameLeader_notebook.ipynb` for final submission)*: Step-by-step analysis notebook with documented functions (`Input` / `Output`), Markdown explanations, and visualizations.
- `src/main.py`: Modular Python pipeline implementing data loading/joining, exploration, cleaning, the four analytical queries, and the `if __name__ == "__main__":` entry point.
- `dashboard/app.py`: Dashboard script generating the 4-panel visual summary (`dashboard/dashboard.png`) and standalone proof file (`dashboard/dashboard.html`) with team member names and dataset details.
- `data/`: Input datasets (`yellow_tripdata_2026-03.parquet` and `taxi_zone_lookup.csv`).
- `slides/`: Presentation slides (`familyNameLeader_slides.pdf`).

## Methodology & Key Findings
1. **Data Exploration & Cleaning**: Joins trip records with pickup (`PU_`) and dropoff (`DO_`) zone metadata, audits missing values and anomalies (such as out-of-range dates, negative fares, and extreme distances), filters realistic March 2026 trips (3,750,872 cleaned rows), and derives temporal features (`pickup_hour`, `pickup_date`, `day_of_week`, `duration_min`).
2. **Query 1 — Borough Aggregation**: Aggregates trip volume, total revenue, average fare, average distance, and average tip by pickup borough (`PU_Borough`), showing high trip volume in Manhattan and higher average fares/distances in Queens.
3. **Query 2 — Frequent Pattern Mining (Apriori)**: Samples 100,000 cleaned trips, discretizes trip attributes (pickup/dropoff borough, time slot, distance category, payment type), and extracts association rules ranked by `lift`, highlighting strong links between Queens pickups and long-distance rides.
4. **Query 3 — Temporal Analysis & 7-Day Forecast**: Tracks daily trip counts across March 2026 and fits a 7-day seasonal Holt-Winters model to forecast daily demand from April 1 to April 7, capturing the weekly weekday/weekend wave.
5. **Query 4 — Spatial Clustering (K-Means)**: Aggregates active pickup zones (`>= 50` trips) across trip count, average distance, average fare, and average tip, standardizes features, and groups zones into 4 clusters (such as dense short-ride Manhattan hubs vs. long-distance/high-fare airport zones like JFK).

## Dependencies
Main Python libraries used:
- `pandas`, `numpy`
- `scikit-learn`
- `statsmodels`
- `mlxtend`
- `matplotlib`

## How to Run
Run commands from the project root directory inside your Python environment:

```bash
# Run the full pipeline script
python -m src.main

# Generate and display the 4-panel dashboard (PNG & HTML)
python -m dashboard.app