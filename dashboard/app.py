# Dashboard script: runs the full pipeline and generates the 4-panel dashboard
# (dashboard/dashboard.png + standalone dashboard/dashboard.html) with the team members
# and the dataset name. All the logic lives in src/main.py (same functions as the notebook).
#
# Run from the project root:  python -m dashboard.app
from src.main import main


# Function to launch the visualization prototype
# Input: none (uses the default data paths of src/main.py)
# Output: dict of results returned by main(), dashboard files written in dashboard/
def run_dashboard():
    return main(show_plots=False)   # Query figures are skipped, the dashboard is built and displayed


if __name__ == "__main__":
    run_dashboard()
