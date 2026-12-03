# Analysis of NYC Yellow Taxi Trip Patterns for Operational and Revenue Insights

This project analyzes NYC TLC Yellow Taxi trip records for October and December 2025.

## Analysis approaches
1. Clustering: K-Means and DBSCAN.
2. Time series: daily trip counts and revenue trends.
3. Classification: Decision Tree, Random Forest, KNN, and SVM for the high_revenue_trip target.
4. Association rules: Apriori frequent itemsets and rules.

## Notebooks
- [Data preparation, clustering, and time series](01_data_preparation_clustering_timeseries.ipynb)
- [Classification and association rules](02_classification_association_rules.ipynb)

## Dataset setup
Parquet datasets are excluded due to their size. See [data/README.md](data/README.md).

## Run
Install dependencies with pip install -r requirements.txt, then run notebook 1 followed by notebook 2. Notebook 1 creates data/df_clean_taxi_2025.parquet used by notebook 2.

## Source
NYC TLC Trip Record Data: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
