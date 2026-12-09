# =============================================================================
# NYC Yellow Taxi Data Science Project (March 2026)
# Programming for Data Science - Final project
#
# Team members
#   Amandine Baranger (team leader)
#   Ambre Debrou (team member)
#   Felicia Afonso (team member)
# GitHub repository: https://github.com/AmandineBaranger/nyc-taxi-data-science-project
#
# This script contains exactly the same functions as Baranger_notebook.ipynb.
# Run it from the project root:  python -m src.main
# =============================================================================

# Import libraries
import base64                                   # Encode the dashboard PNG inside the HTML file
import warnings                                 # Silence the known Holt-Winters convergence warning
from io import BytesIO                          # In-memory buffer for the dashboard image

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from mlxtend.frequent_patterns import apriori, association_rules
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# -----------------------------------------------------------------------------
# Project constants
# -----------------------------------------------------------------------------
TRIPS_FILE = "data/yellow_tripdata_2026-03.parquet"    # Monthly TLC trip file
ZONES_FILE = "data/taxi_zone_lookup.csv"               # TLC zone lookup table
DATASET_NAME = "NYC Yellow Taxi Trip Records (March 2026) + Taxi Zone Lookup"
TEAM_MEMBERS = ["Amandine Baranger (leader)", "Ambre Debrou", "Felicia Afonso"]
INVALID_BOROUGHS = ["Unknown"]                          # LocationID 264 (NaN borough = LocationID 265)


# =============================================================================
# STEP 1 - Data loading and exploration
# =============================================================================

# Function to load the March 2026 Yellow Taxi trips and join the Taxi Zone lookup table
# Input: trips_path (str) path to the parquet file, zones_path (str) path to the zone CSV
# Output: merged pandas DataFrame (trips + PU_* pickup zone columns + DO_* dropoff zone columns)
def load_and_merge_data(trips_path, zones_path):
    trips_df = pd.read_parquet(trips_path)          # Load the monthly trip records
    zones_df = pd.read_csv(zones_path)              # Load the zone metadata (borough, zone name)

    # Add borough / zone names for the pickup location (prefix PU_)
    df = trips_df.merge(zones_df.add_prefix("PU_"), left_on="PULocationID",
                        right_on="PU_LocationID", how="left")
    # Add borough / zone names for the dropoff location (prefix DO_)
    df = df.merge(zones_df.add_prefix("DO_"), left_on="DOLocationID",
                  right_on="DO_LocationID", how="left")
    return df


# Function to summarize the dataset: dimensions, data types, missing values and value ranges
# Input: df (pandas DataFrame)
# Output: summary pandas DataFrame (one row per column: dtype, missing values, min, max)
def explore_dataset(df):
    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    is_range = [pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_datetime64_any_dtype(df[c])
                for c in df.columns]                # Numeric/date columns get a min-max range
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),                                  # Data type of each column
        "missing_values": df.isna().sum(),                               # Missing values per column
        "missing_pct": (df.isna().mean() * 100).round(2),                # Same, in percent
        "min_or_unique": [df[c].min() if r else f"{df[c].nunique()} unique values"
                          for c, r in zip(df.columns, is_range)],
        "max": [df[c].max() if r else "-" for c, r in zip(df.columns, is_range)],
    })
    # Check where the missing values come from (they all belong to payment_type = 0 trips)
    missing_rows = df["passenger_count"].isna()
    print(f"Trips with missing passenger_count: {missing_rows.sum():,} "
          f"(of which payment_type = 0: {(df.loc[missing_rows, 'payment_type'] == 0).sum():,})")
    return summary


# Function to remove invalid records and create the temporal features used by the queries
# Input: df (merged pandas DataFrame)
# Output: cleaned pandas DataFrame with duration_min, pickup_hour, pickup_date, day_of_week
def clean_taxi_data(df):
    df = df.copy()
    # Trip duration in minutes = dropoff time - pickup time
    df["duration_min"] = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60

    # Keep only realistic March 2026 trips (thresholds justified in the notebook)
    mask = (
        (df["tpep_pickup_datetime"] >= "2026-03-01") & (df["tpep_pickup_datetime"] < "2026-04-01")
        & (df["trip_distance"] > 0) & (df["trip_distance"] < 100)
        & (df["total_amount"] > 0) & (df["total_amount"] < 500)
        & (df["duration_min"] > 1) & (df["duration_min"] < 180)
    )
    df = df[mask].copy()

    # Temporal dimension: hour, calendar day and weekday of the pickup
    df["pickup_hour"] = df["tpep_pickup_datetime"].dt.hour
    df["pickup_date"] = df["tpep_pickup_datetime"].dt.normalize()
    df["day_of_week"] = df["tpep_pickup_datetime"].dt.day_name()
    print(f"Cleaned rows: {len(df):,} (removed {mask.size - len(df):,} invalid rows)")
    return df


# =============================================================================
# QUERY 1 - Grouping query: trip volume and revenue by pickup borough
# =============================================================================

# Function to aggregate trip volume, revenue, fare, distance and tip by pickup borough
# Input: df (cleaned pandas DataFrame)
# Output: pandas DataFrame with one row per borough, sorted by trip count
def query_1_borough_aggregation(df):
    # Remove unmapped zones: 'Unknown' (ID 264) and NaN borough (ID 265, outside NYC)
    valid = df[df["PU_Borough"].notna() & ~df["PU_Borough"].isin(INVALID_BOROUGHS)]
    agg_df = (
        valid.groupby("PU_Borough")
        .agg(trip_count=("VendorID", "count"),              # Number of trips
             total_revenue=("total_amount", "sum"),          # Revenue in USD
             avg_fare=("fare_amount", "mean"),               # Average metered fare
             avg_distance=("trip_distance", "mean"),         # Average distance (miles)
             avg_tip=("tip_amount", "mean"))                 # Average recorded tip
        .sort_values("trip_count", ascending=False)
        .reset_index()
    )
    agg_df["trip_share_pct"] = (agg_df["trip_count"] / agg_df["trip_count"].sum() * 100).round(2)
    return agg_df.round(2)


# Function to plot Query 1 (trip volume and average fare per borough)
# Input: q1_df (output of query_1_borough_aggregation)
# Output: None (displays a figure)
def plot_query_1(q1_df):
    data = q1_df.sort_values("trip_count")                   # Smallest bar at the bottom
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].barh(data["PU_Borough"], data["trip_count"], color="#1f77b4")
    axes[0].set_xscale("log")                                # Log scale: Manhattan is ~10x larger
    axes[0].set_title("Trips by pickup borough (log scale)")
    axes[0].set_xlabel("Number of trips")
    axes[1].barh(data["PU_Borough"], data["avg_fare"], color="#ff7f0e")
    axes[1].set_title("Average fare by pickup borough")
    axes[1].set_xlabel("Average fare (USD)")
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
    plt.suptitle("Query 1 - Trip volume and fare by pickup borough (March 2026)")
    plt.tight_layout()
    plt.show()


# =============================================================================
# QUERY 2 - Frequent pattern mining (Apriori association rules)
# =============================================================================

# Function to turn each trip into a "basket" of categorical items for Apriori
# Input: df (cleaned pandas DataFrame), sample_size (int), random_state (int)
# Output: boolean one-hot pandas DataFrame (one column per item, one row per trip)
def build_trip_baskets(df, sample_size=100000, random_state=42):
    # Apriori on 3.7M rows needs too much memory: a random sample keeps the same proportions
    sample = df.sample(n=min(sample_size, len(df)), random_state=random_state)

    time_slot = pd.cut(sample["pickup_hour"], bins=[-1, 5, 11, 16, 20, 23],
                       labels=["Night", "Morning", "Afternoon", "EveningRush", "LateEvening"])
    dist_cat = pd.cut(sample["trip_distance"], bins=[0, 2, 6, 100],
                      labels=["Short", "Medium", "Long"])
    # payment_type codes from the TLC data dictionary; 0 = trips without payment metadata
    pay = sample["payment_type"].map({1: "CreditCard", 2: "Cash", 0: "Unrecorded"}).fillna("Other")

    items = pd.DataFrame({
        "PU": "PU_" + sample["PU_Borough"].fillna("Unknown").astype(str),
        "DO": "DO_" + sample["DO_Borough"].fillna("Unknown").astype(str),
        "Time": "Time_" + time_slot.astype(str),
        "Dist": "Dist_" + dist_cat.astype(str),
        "Pay": "Pay_" + pay.astype(str),
    }, index=sample.index)
    # prefix="" avoids duplicated names such as PU_PU_Queens
    return pd.get_dummies(items, prefix="", prefix_sep="").astype(bool)


# Function to mine frequent itemsets and association rules, keeping one rule per itemset pair
# Input: df (cleaned pandas DataFrame), min_support (float), min_lift (float), top_n (int)
# Output: pandas DataFrame of the top_n rules sorted by lift (antecedents/consequents as text)
def query_2_frequent_patterns(df, min_support=0.05, min_lift=1.1, top_n=10):
    basket = build_trip_baskets(df)
    frequent_itemsets = apriori(basket, min_support=min_support, use_colnames=True)
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=min_lift)

    # Rules A -> B and B -> A have the same lift: keep only the one with the highest confidence
    rules["itemset"] = rules.apply(lambda r: frozenset(r["antecedents"] | r["consequents"]), axis=1)
    rules = (rules.sort_values(["lift", "confidence"], ascending=False)
                  .drop_duplicates(subset="itemset")
                  .head(top_n)
                  .reset_index(drop=True))
    # Readable text labels
    rules["antecedents"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    rules["consequents"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
    return rules[["antecedents", "consequents", "support", "confidence", "lift"]].round(3)


# Function to plot the top association rules by lift
# Input: q2_df (output of query_2_frequent_patterns)
# Output: None (displays a figure)
def plot_query_2(q2_df):
    labels = [f"{a}  ->  {c}" for a, c in zip(q2_df["antecedents"], q2_df["consequents"])]
    plt.figure(figsize=(10, 5))
    plt.barh(labels[::-1], q2_df["lift"][::-1], color="#2ca02c")
    plt.axvline(1, color="grey", linestyle="--", linewidth=1)   # Lift = 1 means independence
    plt.title("Query 2 - Top association rules by lift (one rule per itemset)")
    plt.xlabel("Lift")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.show()


# =============================================================================
# QUERY 3 - Temporal analysis: daily demand, forecast evaluation and 7-day forecast
# =============================================================================

# Function to count the number of trips per day
# Input: df (cleaned pandas DataFrame)
# Output: pandas Series indexed by date (daily frequency)
def build_daily_series(df):
    daily = df.groupby("pickup_date").size()          # Trips per calendar day
    daily.index = pd.to_datetime(daily.index)
    return daily.asfreq("D").astype(float)


# Function to fit an additive Holt-Winters model with weekly seasonality and forecast
# Input: series (daily pandas Series), horizon (int, number of days to forecast)
# Output: pandas Series with the forecasted values
def fit_holt_winters(series, horizon=7):
    with warnings.catch_warnings():
        # Only 31 points: the optimizer may warn about convergence, results stay usable
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = ExponentialSmoothing(series, trend="add", seasonal="add",
                                     seasonal_periods=7, initialization_method="estimated").fit()
    return model.forecast(horizon)


# Function to evaluate Holt-Winters on the last days of March against a naive weekly baseline
# Input: daily (daily pandas Series), test_days (int)
# Output: (metrics DataFrame with MAE/MAPE per model, DataFrame with actual and predicted values)
def evaluate_forecast(daily, test_days=7):
    train, test = daily.iloc[:-test_days], daily.iloc[-test_days:]
    hw_pred = fit_holt_winters(train, horizon=test_days)
    hw_pred.index = test.index
    naive_pred = daily.shift(7).loc[test.index]       # Naive: same weekday of the previous week

    def scores(pred):                                  # MAE in trips, MAPE in percent
        return {"MAE": np.mean(np.abs(test - pred)),
                "MAPE_%": np.mean(np.abs((test - pred) / test)) * 100}

    metrics = pd.DataFrame({"Holt-Winters": scores(hw_pred),
                            "Naive (t-7)": scores(naive_pred)}).T.round(2)
    predictions = pd.DataFrame({"actual": test, "holt_winters": hw_pred, "naive_t-7": naive_pred})
    return metrics, predictions


# Function to run Query 3: daily series, holdout evaluation and forecast of April 1-7, 2026
# Input: df (cleaned pandas DataFrame), horizon (int)
# Output: dict with daily series, forecast, metrics and test predictions
def query_3_temporal_forecast(df, horizon=7):
    daily = build_daily_series(df)
    metrics, test_predictions = evaluate_forecast(daily, test_days=7)
    forecast = fit_holt_winters(daily, horizon=horizon)   # Refit on the full month
    return {"daily": daily, "forecast": forecast,
            "metrics": metrics, "test_predictions": test_predictions}


# Function to plot Query 3 (March series, test predictions and April forecast)
# Input: q3 (dict returned by query_3_temporal_forecast)
# Output: None (displays a figure)
def plot_query_3(q3):
    daily, forecast, test_pred = q3["daily"], q3["forecast"], q3["test_predictions"]
    plt.figure(figsize=(12, 4.5))
    plt.plot(daily.index, daily.values, marker="o", label="Actual daily trips (March 2026)")
    plt.plot(test_pred.index, test_pred["holt_winters"], linestyle=":", marker="s",
             label="Holt-Winters on test week (evaluation)")
    plt.plot(forecast.index, forecast.values, linestyle="--", marker="x", color="#d62728",
             label="Forecast April 1-7, 2026")
    plt.axvspan(test_pred.index[0], test_pred.index[-1], color="grey", alpha=0.1)
    plt.title("Query 3 - Daily yellow taxi trips and 7-day Holt-Winters forecast")
    plt.ylabel("Trips per day")
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%a %b %d"))
    plt.xticks(rotation=45, ha="right")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# =============================================================================
# QUERY 4 - Spatial clustering of pickup zones (K-Means)
# =============================================================================

CLUSTER_FEATURES = ["trip_count", "avg_distance", "avg_fare", "avg_tip"]


# Function to compute one row of indicators per pickup zone
# Input: df (cleaned pandas DataFrame), min_trips (int, zones below this are dropped)
# Output: pandas DataFrame (one row per zone with trip_count, avg_distance, avg_fare, avg_tip)
def build_zone_features(df, min_trips=50):
    valid = df[df["PU_Borough"].notna() & ~df["PU_Borough"].isin(INVALID_BOROUGHS)]
    zones = (valid.groupby(["PULocationID", "PU_Borough", "PU_Zone"])
                  .agg(trip_count=("VendorID", "count"),
                       avg_distance=("trip_distance", "mean"),
                       avg_fare=("fare_amount", "mean"),
                       avg_tip=("tip_amount", "mean"))
                  .reset_index())
    # Zones with very few trips give unstable averages: they are removed
    return zones[zones["trip_count"] >= min_trips].reset_index(drop=True)


# Function to compute the elbow (inertia) and silhouette score for several values of k
# Input: zone_df (output of build_zone_features), k_values (iterable of int)
# Output: pandas DataFrame with k, inertia and silhouette
def choose_k(zone_df, k_values=range(2, 9)):
    X = StandardScaler().fit_transform(zone_df[CLUSTER_FEATURES])
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows).round(3)


# Function to cluster pickup zones with K-Means on standardized indicators
# Input: df (cleaned pandas DataFrame), n_clusters (int), min_trips (int)
# Output: (zone DataFrame with a 'cluster' column, k-selection DataFrame)
def query_4_spatial_clustering(df, n_clusters=4, min_trips=50):
    zones = build_zone_features(df, min_trips=min_trips)
    k_scores = choose_k(zones)
    X = StandardScaler().fit_transform(zones[CLUSTER_FEATURES])    # Same scale for all features
    zones["cluster"] = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(X)

    # Renumber clusters by average trip volume (0 = busiest) so labels are stable between runs
    order = zones.groupby("cluster")["trip_count"].mean().sort_values(ascending=False).index
    zones["cluster"] = zones["cluster"].map({old: new for new, old in enumerate(order)})
    return zones, k_scores


# Function to summarize each cluster (size, averages and main borough)
# Input: zones (zone DataFrame with cluster labels)
# Output: pandas DataFrame with one row per cluster
def describe_clusters(zones):
    summary = zones.groupby("cluster")[CLUSTER_FEATURES].mean().round(2)
    summary["n_zones"] = zones.groupby("cluster").size()
    summary["main_borough"] = zones.groupby("cluster")["PU_Borough"].agg(lambda s: s.mode()[0])
    summary["example_zones"] = zones.sort_values("trip_count", ascending=False) \
        .groupby("cluster")["PU_Zone"].apply(lambda s: ", ".join(s.head(3)))
    return summary


# Function to plot Query 4 (k selection, zones per cluster, clusters per borough)
# Input: zones (zone DataFrame with clusters), k_scores (output of choose_k)
# Output: None (displays a figure)
def plot_query_4(zones, k_scores):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    # Panel 1: elbow and silhouette
    axes[0].plot(k_scores["k"], k_scores["inertia"], marker="o", label="Inertia")
    ax_s = axes[0].twinx()
    ax_s.plot(k_scores["k"], k_scores["silhouette"], marker="s", color="#ff7f0e", label="Silhouette")
    axes[0].set_title("Choice of k: elbow (blue) and silhouette (orange)")
    axes[0].set_xlabel("k")
    # Panel 2: every zone, coloured by cluster
    for c, grp in zones.groupby("cluster"):
        axes[1].scatter(grp["avg_distance"], grp["avg_fare"], s=np.sqrt(grp["trip_count"]),
                        alpha=0.7, label=f"Cluster {c} ({len(grp)} zones)")
    axes[1].set_title("Pickup zones by cluster (size = trip volume)")
    axes[1].set_xlabel("Average distance (miles)")
    axes[1].set_ylabel("Average fare (USD)")
    axes[1].legend(fontsize=8)
    # Panel 3: spatial distribution - number of zones of each cluster in each borough
    pd.crosstab(zones["PU_Borough"], zones["cluster"]).plot(kind="bar", stacked=True, ax=axes[2])
    axes[2].set_title("Where are the clusters? (zones per borough)")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=30)
    for ax in axes:
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# =============================================================================
# DASHBOARD - 4-panel visual summary saved as PNG and standalone HTML
# =============================================================================

# Function to build the dashboard of the 4 queries and save it as PNG + HTML evidence
# Input: results (dict with q1, q2, q3, q4_zones), team_members (list of str), dataset_name (str),
#        output_png (str), output_html (str), show (bool)
# Output: path of the HTML file
def build_and_save_dashboard(results, team_members=TEAM_MEMBERS, dataset_name=DATASET_NAME,
                             output_png="dashboard/dashboard.png",
                             output_html="dashboard/dashboard.html", show=True):
    q1, q2, q3, zones = results["q1"], results["q2"], results["q3"], results["q4_zones"]
    fig, axes = plt.subplots(2, 2, figsize=(17, 10), constrained_layout=True)
    fig.suptitle(f"{dataset_name}\nTeam: {', '.join(team_members)}", fontsize=13, fontweight="bold")

    # Panel 1 - Query 1
    d1 = q1.sort_values("trip_count")
    axes[0, 0].barh(d1["PU_Borough"], d1["trip_count"])
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_title("Q1 - Trips by pickup borough (log scale)")
    axes[0, 0].set_xlabel("Trips")

    # Panel 2 - Query 2
    top = q2.head(6)
    labels = [f"{a}\n-> {c}" for a, c in zip(top["antecedents"], top["consequents"])]
    axes[0, 1].barh(labels[::-1], top["lift"][::-1], color="#2ca02c")
    axes[0, 1].set_title("Q2 - Top Apriori rules (lift)")
    axes[0, 1].set_xlabel("Lift")

    # Panel 3 - Query 3
    m = q3["metrics"].loc["Holt-Winters"]
    axes[1, 0].plot(q3["daily"].index, q3["daily"].values, marker="o", markersize=3, label="March 2026")
    axes[1, 0].plot(q3["forecast"].index, q3["forecast"].values, "--x", color="#d62728",
                    label="Forecast April 1-7")
    axes[1, 0].set_title(f"Q3 - Daily trips & forecast (test MAPE = {m['MAPE_%']:.1f}%)")
    axes[1, 0].set_ylabel("Trips per day")
    axes[1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[1, 0].legend()

    # Panel 4 - Query 4
    for c, grp in zones.groupby("cluster"):
        axes[1, 1].scatter(grp["avg_distance"], grp["avg_fare"], s=np.sqrt(grp["trip_count"]),
                           alpha=0.7, label=f"Cluster {c} ({len(grp)} zones)")
    axes[1, 1].set_title("Q4 - K-Means clusters of pickup zones (size = trips)")
    axes[1, 1].set_xlabel("Average distance (miles)")
    axes[1, 1].set_ylabel("Average fare (USD)")
    axes[1, 1].legend(fontsize=8)

    for ax in axes.flat:
        ax.grid(alpha=0.3)

    # Save the PNG and embed it in a standalone HTML file (evidence that the dashboard works)
    fig.savefig(output_png, dpi=120)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>NYC Taxi Dashboard</title>
<style>body{{font-family:Arial,sans-serif;margin:24px;background:#fafafa;color:#222}}
.meta{{background:#fff;padding:14px 18px;border:1px solid #ddd;border-radius:8px;margin-bottom:18px}}
img{{max-width:100%;border:1px solid #ddd;border-radius:8px;background:#fff}}</style></head>
<body><div class="meta"><h1>NYC Yellow Taxi - Data Science Dashboard</h1>
<p><strong>Dataset:</strong> {dataset_name}</p>
<p><strong>Team members:</strong> {', '.join(team_members)}</p></div>
<img src="data:image/png;base64,{img_b64}" alt="Dashboard"></body></html>"""
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Dashboard saved to {output_png} and {output_html}")

    if show:
        plt.show()
    else:
        plt.close(fig)
    return output_html


# =============================================================================
# MAIN FUNCTION - calls every function of the project and launches the dashboard
# =============================================================================

# Function to run the whole KDD pipeline: loading, exploration, cleaning, 4 queries, dashboard
# Input: trips_path (str), zones_path (str), raw_df (optional already-loaded DataFrame, to avoid
#        reading the 4M-row file twice in the notebook), show_plots (bool, query figures)
# Output: dict with every result (summary, cleaned data, q1, q2, q3, q4, dashboard path)
def main(trips_path=TRIPS_FILE, zones_path=ZONES_FILE, raw_df=None, show_plots=True):
    # Step 1: data collection and exploration
    if raw_df is None:
        raw_df = load_and_merge_data(trips_path, zones_path)
    summary = explore_dataset(raw_df)
    clean_df = clean_taxi_data(raw_df)

    # Step 2: indicator construction (the 4 queries)
    q1 = query_1_borough_aggregation(clean_df)
    q2 = query_2_frequent_patterns(clean_df)
    q3 = query_3_temporal_forecast(clean_df)
    q4_zones, k_scores = query_4_spatial_clustering(clean_df)

    print("\n--- Query 1: borough aggregation ---\n", q1)
    print("\n--- Query 2: top association rules ---\n", q2)
    print("\n--- Query 3: forecast evaluation ---\n", q3["metrics"])
    print("\n--- Query 3: forecast April 1-7 ---\n", q3["forecast"].round(0))
    print("\n--- Query 4: cluster summary ---\n", describe_clusters(q4_zones))

    if show_plots:
        plot_query_1(q1)
        plot_query_2(q2)
        plot_query_3(q3)
        plot_query_4(q4_zones, k_scores)

    # Step 3: visualization prototype (dashboard)
    results = {"q1": q1, "q2": q2, "q3": q3, "q4_zones": q4_zones}
    dashboard_path = build_and_save_dashboard(results, show=True)   # Always display the dashboard
    results.update({"summary": summary, "clean_df": clean_df, "k_scores": k_scores,
                    "dashboard": dashboard_path})
    return results


if __name__ == "__main__":
    main()
