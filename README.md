# Dataset files

Place the following NYC TLC Yellow Taxi Parquet files in this directory before running notebook 01:

- `yellow_tripdata_2025-10.parquet`
- `yellow_tripdata_2025-12.parquet`

Notebook 01 writes `df_clean_taxi_2025.parquet` to this directory. Notebook 02 reads that cleaned file. These datasets are intentionally not committed to Git because of their size and source licensing/terms; obtain them from the official NYC TLC Trip Record Data portal: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
