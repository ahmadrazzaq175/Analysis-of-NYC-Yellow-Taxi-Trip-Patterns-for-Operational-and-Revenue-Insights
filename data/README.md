# Dataset setup

The analysis notebooks use NYC TLC Yellow Taxi trip data for October and December 2025.

Download the source Parquet files from the official NYC TLC Trip Record Data page:
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

Place these files in this directory:
- yellow_tripdata_2025-10.parquet
- yellow_tripdata_2025-12.parquet

Run notebook 1 from top to bottom. It creates:
- df_clean_taxi_2025.parquet

Notebook 2 uses that cleaned dataset. Large Parquet data files are intentionally excluded from GitHub.
