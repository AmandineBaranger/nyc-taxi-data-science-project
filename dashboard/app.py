# Dashboard script to display all 4 query results, team members, and dataset name
# Input: clean_df (pandas DataFrame), team_members (list of str), dataset_name (str)
# Output: saves HTML and PNG visual dashboard evidence and displays the figure
import base64
from io import BytesIO
import matplotlib.pyplot as plt
from src.main import (
    load_and_merge_data,
    clean_taxi_data,
    query_1_borough_aggregation,
    query_2_frequent_patterns,
    query_3_temporal_forecast,
    query_4_spatial_clustering,
)


def build_and_save_dashboard(
    clean_df,
    team_members,
    dataset_name="NYC Yellow Taxi Trip Data (March 2026) + Taxi Zone Lookup",
    output_html="dashboard/dashboard.html",
    output_png="dashboard/dashboard.png",
):
    q1 = query_1_borough_aggregation(clean_df)
    q2 = query_2_frequent_patterns(clean_df)
    daily_trips, forecast = query_3_temporal_forecast(clean_df, show_plot=False)
    q4 = query_4_spatial_clustering(clean_df)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    fig.suptitle(
        f"{dataset_name} | Team: {', '.join(team_members)}",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1 (Query 1): Trip volume by pickup borough
    q1_valid = q1.dropna(subset=["PU_Borough"]).head(6)
    axes[0, 0].barh(q1_valid["PU_Borough"][::-1], q1_valid["trip_count"][::-1])
    axes[0, 0].set_title("Query 1: Trips by Pickup Borough")
    axes[0, 0].set_xlabel("Trip Count")
    axes[0, 0].grid(True, axis="x", alpha=0.3)

    # Panel 2 (Query 2): Top association rules by lift
    top_q2 = q2.head(6).copy()
    rule_labels = [
        f"{', '.join(sorted(a))} -> {', '.join(sorted(c))}"
        for a, c in zip(top_q2["antecedents"], top_q2["consequents"])
    ]
    axes[0, 1].barh(rule_labels[::-1], top_q2["lift"][::-1])
    axes[0, 1].set_title("Query 2: Top Apriori Rules (Lift)")
    axes[0, 1].set_xlabel("Lift")
    axes[0, 1].grid(True, axis="x", alpha=0.3)

    # Panel 3 (Query 3): Daily trips and 7-day forecast
    axes[1, 0].plot(daily_trips.index, daily_trips.values, label="March 2026", marker="o", markersize=3)
    axes[1, 0].plot(forecast.index, forecast.values, label="7-Day Forecast", linestyle="--", marker="x")
    axes[1, 0].set_title("Query 3: Daily Trips & 7-Day Forecast")
    axes[1, 0].set_xlabel("Date")
    axes[1, 0].set_ylabel("Trips")
    axes[1, 0].tick_params(axis="x", rotation=30)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Panel 4 (Query 4): Cluster average fare vs average distance
    cluster_means = q4.groupby("cluster")[["avg_distance", "avg_fare", "trip_count"]].mean().reset_index()
    axes[1, 1].scatter(
        cluster_means["avg_distance"],
        cluster_means["avg_fare"],
        s=cluster_means["trip_count"] / 80,
        alpha=0.8,
    )
    axes[1, 1].set_xlim(1, 13)
    for _, row in cluster_means.iterrows():
        c_id = int(row["cluster"])
        offset = (-55, -14) if c_id == 2 else (6, 4)
        axes[1, 1].annotate(
            f"C{c_id} (fare ~${row['avg_fare']:.0f})",
            (row["avg_distance"], row["avg_fare"]),
            textcoords="offset points",
            xytext=offset,
        )
    axes[1, 1].set_title("Query 4: K-Means Zone Clusters (Size = Avg Trips)")
    axes[1, 1].set_xlabel("Average Distance (miles)")
    axes[1, 1].set_ylabel("Average Fare ($)")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.subplots_adjust(bottom=0.12)
    plt.savefig(output_png, dpi=150)

    # Embed PNG inside a standalone HTML file as proof of working dashboard
    buf = BytesIO()
    plt.savefig(buf, format="png", dpi=150)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode("utf-8")

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>NYC Taxi Dashboard</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #fafafa; color: #222; }}
    .meta {{ background: #fff; padding: 14px 18px; border-radius: 8px; border: 1px solid #ddd; margin-bottom: 18px; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 8px; background: #fff; }}
  </style>
</head>
<body>
  <div class="meta">
    <h1>NYC Yellow Taxi Data Science Dashboard</h1>
    <p><strong>Dataset:</strong> {dataset_name}</p>
    <p><strong>Team Members:</strong> {', '.join(team_members)}</p>
  </div>
  <img src="data:image/png;base64,{img_b64}" alt="NYC Taxi Dashboard" />
</body>
</html>
"""
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html_content)

    plt.show()
    return output_html


if __name__ == "__main__":
    raw = load_and_merge_data("data/yellow_tripdata_2026-03.parquet", "data/taxi_zone_lookup.csv")
    cleaned = clean_taxi_data(raw)
    members = ["Amandine Baranger", "Ambre Debrou", "Felicia Afonso"]
    build_and_save_dashboard(cleaned, members)