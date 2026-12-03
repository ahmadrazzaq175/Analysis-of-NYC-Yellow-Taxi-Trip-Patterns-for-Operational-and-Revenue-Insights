import os
import tempfile
import streamlit as st
import pandas as pd
import duckdb

st.set_page_config(page_title="NYC Yellow Taxi Analytics", layout="wide")
st.title("NYC Yellow Taxi Analytics")
st.caption("Clustering | Time Series | Classification | Association Rules")

@st.cache_resource
def get_db():
    return duckdb.connect(database=":memory:")

db=get_db()
upload=st.file_uploader("Upload CLEANED dataset: df_clean_taxi_2025.parquet", type=["parquet"])
if upload is None:
    local="data/df_clean_taxi_2025.parquet"
    if not os.path.isfile(local):
        st.info("Upload the cleaned Parquet from notebook 01 to start.")
        st.stop()
    parquet_path=os.path.abspath(local)
else:
    # Write the uploaded buffer directly; avoid upload.getvalue() creating another 200MB copy.
    suffix=".parquet"
    if "taxi_parquet_path" not in st.session_state:
        fd, path=tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        st.session_state.taxi_parquet_path=path
    parquet_path=st.session_state.taxi_parquet_path
    with open(parquet_path,"wb") as target:
        target.write(upload.getbuffer())

parquet_path=parquet_path.replace("'","''")
source=f"read_parquet('{parquet_path}')"

try:
    row_count=db.execute(f"SELECT count(*) FROM {source}").fetchone()[0]
except Exception as e:
    st.error("Parquet gagal dibaca. Pastikan file yang diunggah adalah cleaned dataset dari notebook 01.")
    st.code(str(e))
    st.stop()

st.success(f"Dataset ready: {row_count:,} rows (queried directly; no full DataFrame loaded)")
approach=st.sidebar.radio("Analysis",["Overview","Clustering","Time Series","Classification","Association Rules"])

def columns():
    return set(db.execute(f"DESCRIBE SELECT * FROM {source}").df()["column_name"])

def check(required):
    missing=[c for c in required if c not in columns()]
    if missing:
        st.error("Missing columns: "+", ".join(missing))
        st.stop()

if approach=="Overview":
    check(["trip_distance","duration_min","high_revenue_trip","pickup_hour","PULocationID"])
    metrics=db.execute(f"""SELECT avg(trip_distance), avg(duration_min),
        avg(CAST(high_revenue_trip AS DOUBLE)), count(*) FROM {source}""").fetchone()
    c=st.columns(4)
    c[0].metric("Trips",f"{metrics[3]:,}")
    c[1].metric("Avg distance",f"{metrics[0]:.2f} mi")
    c[2].metric("Avg duration",f"{metrics[1]:.1f} min")
    c[3].metric("High revenue share",f"{metrics[2]:.1%}")
    st.subheader("Trips by pickup hour")
    hourly=db.execute(f"SELECT pickup_hour, count(*) trips FROM {source} GROUP BY 1 ORDER BY 1").df().set_index("pickup_hour")
    st.bar_chart(hourly)
    st.subheader("Top pickup locations")
    loc=db.execute(f"SELECT PULocationID, count(*) trips FROM {source} GROUP BY 1 ORDER BY trips DESC LIMIT 10").df().set_index("PULocationID")
    st.bar_chart(loc)
elif approach=="Clustering":
    cols=["trip_distance","duration_min","pickup_hour","is_weekend","fare_amount","total_amount"]
    check(cols)
    k=st.slider("K clusters",2,8,4)
    if st.button("Run K-Means (sample 8,000 rows)"):
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        sample=db.execute(f"SELECT {','.join(cols)} FROM {source} USING SAMPLE reservoir(8000 ROWS)").df().dropna()
        sample=sample.sample(min(8000,len(sample)),random_state=42)
        sample["cluster"]=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(StandardScaler().fit_transform(sample[cols])).astype(str)
        st.dataframe(sample.groupby("cluster")[cols].mean().round(2))
        st.scatter_chart(sample,x="trip_distance",y="total_amount",color="cluster")
elif approach=="Time Series":
    check(["tpep_pickup_datetime","total_amount"])
    daily=db.execute(f"""SELECT CAST(date_trunc('day', try_cast(tpep_pickup_datetime AS TIMESTAMP)) AS DATE) AS date,
        count(total_amount) AS trips, sum(total_amount) AS revenue
        FROM {source} WHERE try_cast(tpep_pickup_datetime AS TIMESTAMP) IS NOT NULL
        GROUP BY 1 ORDER BY 1""").df().set_index("date")
    daily["trips_7day_avg"]=daily.trips.rolling(7,min_periods=1).mean()
    st.line_chart(daily[["trips","trips_7day_avg"]])
    st.line_chart(daily[["revenue"]])
    st.dataframe(daily.tail(15))
elif approach=="Classification":
    cols=["trip_distance","duration_min","speed_mph","pickup_hour","is_weekend","passenger_count","RatecodeID","PULocationID","DOLocationID","payment_type","tolls_amount","high_revenue_trip"]
    check(cols)
    model_name=st.selectbox("Classifier",["Decision Tree","Random Forest","KNN","SVM"])
    if st.button("Train and evaluate"):
        from sklearn.model_selection import train_test_split
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.svm import SVC
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
        sample=db.execute(f"SELECT {','.join(cols)} FROM {source} USING SAMPLE reservoir(10000 ROWS)").df().dropna()
        X=sample[cols[:-1]]; y=sample.high_revenue_trip.astype(int)
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
        models={"Decision Tree":DecisionTreeClassifier(max_depth=6,random_state=42),
        "Random Forest":RandomForestClassifier(n_estimators=50,max_depth=10,n_jobs=-1,random_state=42),
        "KNN":make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=7)),
        "SVM":make_pipeline(StandardScaler(),SVC(C=1.0))}
        model=models[model_name]; model.fit(Xtr,ytr); pred=model.predict(Xte)
        values=[accuracy_score(yte,pred),precision_score(yte,pred,zero_division=0),recall_score(yte,pred,zero_division=0),f1_score(yte,pred,zero_division=0)]
        metrics=st.columns(4)
        for col,name,value in zip(metrics,["Accuracy","Precision","Recall","F1"],values):
            col.metric(name,f"{value:.3f}")
else:
    cols=["time_slot","is_weekend","passenger_count","payment_type","trip_distance","duration_min","high_revenue_trip"]
    check(cols)
    st.caption("Apriori association rules are calculated from a 7,000-row sample of the uploaded full dataset.")
    support=st.slider("Minimum support",.02,.15,.05,.01)
    lift=st.slider("Minimum lift",1.0,3.0,1.2,.1)
    if st.button("Generate rules"):
        from mlxtend.frequent_patterns import apriori,association_rules
        sample=db.execute(f"SELECT {','.join(cols)} FROM {source} USING SAMPLE reservoir(7000 ROWS)").df().dropna().copy()
        sample["distance_band"]=pd.cut(sample.trip_distance,[0,2,5,15,200],labels=["short","medium","long","very long"])
        sample["duration_band"]=pd.cut(sample.duration_min,[0,10,20,40,300],labels=["quick","moderate","long","very long"])
        sample["weekend"]=sample.is_weekend.map({0:"weekday",1:"weekend"})
        sample["payment"]=sample.payment_type.map({1:"card",2:"cash"}).fillna("other")
        sample["revenue"]=sample.high_revenue_trip.map({0:"standard",1:"high"})
        basket=pd.get_dummies(sample[["time_slot","distance_band","duration_band","weekend","payment","revenue"]].astype(str)).astype(bool)
        frequent=apriori(basket,min_support=support,use_colnames=True)
        if len(frequent)<2:
            st.warning("No frequent itemsets. Lower support.")
        else:
            rules=association_rules(frequent,metric="lift",min_threshold=lift)
            if rules.empty: st.warning("No rules at this lift threshold.")
            else:
                rules["antecedents"]=rules.antecedents.apply(lambda s:", ".join(sorted(s)))
                rules["consequents"]=rules.consequents.apply(lambda s:", ".join(sorted(s)))
                st.dataframe(rules.sort_values("lift",ascending=False)[["antecedents","consequents","support","confidence","lift"]].head(20))
