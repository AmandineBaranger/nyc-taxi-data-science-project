# Team members and GitHub link
# Amandine Baranger (Team Leader)
# Felicia Afonso (Team Member)
# Ambre Debrou(Team Member)
# GitHub repository: https://github.com/AmandineBaranger/nyc-taxi-data-science-project.git

import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# Function to load March 2026 Yellow Taxi data and merge with NYC taxi zone lookup
# Input: trips_path (str), zones_path (str)
# Output: merged pandas DataFrame
def load_and_merge_data(trips_path, zones_path):
    trips = pd.read_parquet(trips_path)  # Load trip records
    zones = pd.read_csv(zones_path)      # Load zone metadata

    # Merge pickup and dropoff location IDs with borough and zone names
    merged = trips.merge(
        zones.add_prefix("PU_"),
        left_on="PULocationID",
        right_on="PU_LocationID",
        how="left"
    ).merge(
        zones.add_prefix("DO_"),
        left_on="DOLocationID",
        right_on="DO_LocationID",
        how="left"
    )
    return merged


# Function to summarize dataset dimensions, data types, missing values, and value ranges
# Input: df (pandas DataFrame)
# Output: summary pandas DataFrame
def explore_dataset(df):
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_values": df.isna().sum(),
        "min_or_unique": [
            df[col].min() if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_datetime64_any_dtype(df[col])
            else f"{df[col].nunique(dropna=True)} unique"
            for col in df.columns
        ],
        "max": [
            df[col].max() if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_datetime64_any_dtype(df[col])
            else "-"
            for col in df.columns
        ]
    })
    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    return summary


# Function to clean invalid records and create temporal features
# Input: df (merged pandas DataFrame)
# Output: cleaned pandas DataFrame
def clean_taxi_data(df):
    df = df.copy()
    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"])
    df["tpep_dropoff_datetime"] = pd.to_datetime(df["tpep_dropoff_datetime"])

    # Compute trip duration in minutes
    df["duration_min"] = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60.0

    # Keep valid March 2026 trips with positive realistic distance, fare, and duration
    mask = (
        (df["tpep_pickup_datetime"] >= "2026-03-01") &
        (df["tpep_pickup_datetime"] < "2026-04-01") &
        (df["trip_distance"] > 0) & (df["trip_distance"] < 100) &
        (df["total_amount"] > 0) & (df["total_amount"] < 500) &
        (df["duration_min"] > 1) & (df["duration_min"] < 180)
    )
    df = df[mask].copy()

    # Extract temporal dimensions
    df["pickup_hour"] = df["tpep_pickup_datetime"].dt.hour
    df["pickup_date"] = df["tpep_pickup_datetime"].dt.date
    df["day_of_week"] = df["tpep_pickup_datetime"].dt.day_name()
    return df


# Query 1: Aggregate trip volume, revenue, distance, fare, and tips by pickup borough
# Input: df (cleaned pandas DataFrame)
# Output: aggregated pandas DataFrame
def query_1_borough_aggregation(df):
    agg_df = (
        df.groupby("PU_Borough", dropna=False)
        .agg(
            trip_count=("VendorID", "count"),
            total_revenue=("total_amount", "sum"),
            avg_fare=("fare_amount", "mean"),
            avg_distance=("trip_distance", "mean"),
            avg_tip=("tip_amount", "mean")
        )
        .sort_values(by="trip_count", ascending=False)
        .reset_index()
    )
    return agg_df


# Query 2: Mine frequent trip attribute patterns and association rules using Apriori
# Input: df (cleaned pandas DataFrame), min_support (float), sample_size (int)
# Output: top 10 association rules pandas DataFrame
def query_2_frequent_patterns(df, min_support=0.05, sample_size=100000):
    sample = df.sample(n=min(sample_size, len(df)), random_state=42).copy()

    # Discretize continuous variables into categories
    sample["time_slot"] = pd.cut(
        sample["pickup_hour"],
        bins=[-1, 5, 11, 16, 20, 23],
        labels=["Night", "Morning", "Afternoon", "Evening_Rush", "Late_Evening"]
    )
    sample["dist_cat"] = pd.cut(
        sample["trip_distance"],
        bins=[0, 2, 6, 100],
        labels=["Short_Trip", "Medium_Trip", "Long_Trip"]
    )
    sample["pay_type"] = sample["payment_type"].map({1: "Credit_Card", 2: "Cash"}).fillna("Other_Pay")

    items = pd.DataFrame({
        "PU": "PU_" + sample["PU_Borough"].fillna("Unknown").astype(str),
        "DO": "DO_" + sample["DO_Borough"].fillna("Unknown").astype(str),
        "Time": "Time_" + sample["time_slot"].astype(str),
        "Dist": "Dist_" + sample["dist_cat"].astype(str),
        "Pay": "Pay_" + sample["pay_type"].astype(str)
    })

    basket = pd.get_dummies(items).astype(bool)
    frequent_itemsets = apriori(basket, min_support=min_support, use_colnames=True)
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.1)
    return rules.sort_values(by="lift", ascending=False).head(10)


# Query 3: Analyze daily trip demand in March 2026 and forecast the next 7 days
# Input: df (cleaned pandas DataFrame), show_plot (bool)
# Output: daily_trips (pandas Series), forecast (pandas Series)
def query_3_temporal_forecast(df, show_plot=False):
    daily_trips = df.groupby("pickup_date").size()
    daily_trips.index = pd.to_datetime(daily_trips.index)
    daily_trips = daily_trips.asfreq("D")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = ExponentialSmoothing(
            daily_trips,
            trend="add",
            seasonal="add",
            seasonal_periods=7
        ).fit()
    forecast = model.forecast(7)

    if show_plot:
        plt.figure(figsize=(10, 4))
        plt.plot(daily_trips.index, daily_trips.values, label="Daily Trips (March 2026)", marker="o")
        plt.plot(forecast.index, forecast.values, label="7-Day Forecast", linestyle="--", marker="x")
        plt.title("NYC Yellow Taxi Daily Trips and 7-Day Forecast")
        plt.xlabel("Date")
        plt.ylabel("Number of Trips")
        plt.xticks(rotation=30, ha="right")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    return daily_trips, forecast


# Query 4: Group active pickup zones into clusters using K-Means
# Input: df (cleaned pandas DataFrame), n_clusters (int)
# Output: zone_stats pandas DataFrame with cluster labels
def query_4_spatial_clustering(df, n_clusters=4):
    zone_stats = (
        df.groupby(["PULocationID", "PU_Borough", "PU_Zone"], dropna=False)
        .agg(
            trip_count=("VendorID", "count"),
            avg_distance=("trip_distance", "mean"),
            avg_fare=("fare_amount", "mean"),
            avg_tip=("tip_amount", "mean")
        )
        .reset_index()
    )

    zone_stats = zone_stats[zone_stats["trip_count"] >= 50].copy()
    features = ["trip_count", "avg_distance", "avg_fare", "avg_tip"]
    X_scaled = StandardScaler().fit_transform(zone_stats[features])

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    zone_stats["cluster"] = kmeans.fit_predict(X_scaled)
    return zone_stats


# Main block
if __name__ == "__main__":
    # Step 1: Data loading, exploration, and cleaning
    trips_file = "data/yellow_tripdata_2026-03.parquet"
    zones_file = "data/taxi_zone_lookup.csv"

    taxi_df = load_and_merge_data(trips_file, zones_file)
    summary_df = explore_dataset(taxi_df)
    clean_df = clean_taxi_data(taxi_df)

    # Step 2: Run the 4 analytical queries
    q1_borough = query_1_borough_aggregation(clean_df)
    q2_rules = query_2_frequent_patterns(clean_df)
    q3_daily, q3_forecast = query_3_temporal_forecast(clean_df, show_plot=True)
    q4_zones = query_4_spatial_clustering(clean_df)

    print("\n--- Query 1: Borough Aggregation ---")
    print(q1_borough)
    print("\n--- Query 2: Top Association Rules ---")
    print(q2_rules[["antecedents", "consequents", "support", "confidence", "lift"]])
    print("\n--- Query 3: 7-Day Forecast ---")
    print(q3_forecast)
    print("\n--- Query 4: Cluster Averages ---")
    print(q4_zones.groupby("cluster")[["trip_count", "avg_distance", "avg_fare", "avg_tip"]].mean().round(2))