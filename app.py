import io, os
import streamlit as st
import pandas as pd

st.set_page_config(page_title="NYC Yellow Taxi Analytics", layout="wide")
st.title("NYC Yellow Taxi Analytics")
st.caption("Clustering | Time Series | Classification | Association Rules")

@st.cache_data(show_spinner=False)
def read_parquet(raw):
    return pd.read_parquet(io.BytesIO(raw))

upload=st.file_uploader("Upload CLEANED dataset: df_clean_taxi_2025.parquet", type=["parquet"])
df=None
local="data/df_clean_taxi_2025.parquet"
if upload:
    try:
        df=read_parquet(upload.getvalue())
    except Exception as e:
        st.error("Parquet tidak terbaca. Upload file cleaned dari notebook 01.")
        st.exception(e)
        st.stop()
elif os.path.isfile(local):
    try:
        df=pd.read_parquet(local)
    except Exception as e:
        st.warning("File data lokal tidak dapat dibaca; upload cleaned Parquet di atas.")
        st.code(str(e))
        st.stop()
else:
    st.info("App sudah aktif. Upload file cleaned Parquet di atas untuk mulai.")
    st.write("Jalankan notebook 01 hingga menyimpan df_clean_taxi_2025.parquet. Jangan upload file raw.")
    st.stop()

st.success(f"Dataset loaded: {len(df):,} rows")
approach=st.sidebar.radio("Analysis",["Overview","Clustering","Time Series","Classification","Association Rules"])

def check(cols):
    missing=[c for c in cols if c not in df.columns]
    if missing:
        st.error("Missing columns in cleaned data: "+", ".join(missing))
        st.stop()

if approach=="Overview":
    check(["trip_distance","duration_min","high_revenue_trip","pickup_hour","PULocationID"])
    c=st.columns(4)
    c[0].metric("Trips",f"{len(df):,}")
    c[1].metric("Avg distance",f"{df.trip_distance.mean():.2f} mi")
    c[2].metric("Avg duration",f"{df.duration_min.mean():.1f} min")
    c[3].metric("High revenue share",f"{df.high_revenue_trip.mean():.1%}")
    st.subheader("Trips by pickup hour")
    st.bar_chart(df.groupby("pickup_hour").size())
    st.subheader("Top pickup locations")
    st.bar_chart(df.PULocationID.value_counts().head(10))
elif approach=="Clustering":
    check(["trip_distance","duration_min","pickup_hour","is_weekend","fare_amount","total_amount"])
    if st.button("Run K-Means (sample up to 8,000 rows)"):
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        cols=["trip_distance","duration_min","pickup_hour","is_weekend","fare_amount","total_amount"]
        sample=df[cols].sample(min(8000,len(df)),random_state=42).dropna().copy()
        k=st.slider("K clusters",2,8,4)
        sample["cluster"]=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(StandardScaler().fit_transform(sample[cols])).astype(str)
        st.dataframe(sample.groupby("cluster")[cols].mean().round(2))
        st.scatter_chart(sample,x="trip_distance",y="total_amount",color="cluster")
elif approach=="Time Series":
    check(["tpep_pickup_datetime","total_amount"])
    x=df[["tpep_pickup_datetime","total_amount"]].copy()
    x["date"]=pd.to_datetime(x.tpep_pickup_datetime,errors="coerce").dt.floor("D")
    daily=x.dropna(subset=["date"]).groupby("date").agg(trips=("total_amount","count"),revenue=("total_amount","sum")).sort_index()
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
        sample=df[cols].sample(min(10000,len(df)),random_state=42).dropna()
        X=sample[cols[:-1]]; y=sample.high_revenue_trip.astype(int)
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
        models={"Decision Tree":DecisionTreeClassifier(max_depth=6,random_state=42),"Random Forest":RandomForestClassifier(n_estimators=50,max_depth=10,n_jobs=-1,random_state=42),"KNN":make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=7)),"SVM":make_pipeline(StandardScaler(),SVC(C=1.0))}
        model=models[model_name]
        model.fit(Xtr,ytr); pred=model.predict(Xte)
        metric_names = ["Accuracy", "Precision", "Recall", "F1"]
        metric_values = [
            accuracy_score(yte, pred),
            precision_score(yte, pred, zero_division=0),
            recall_score(yte, pred, zero_division=0),
            f1_score(yte, pred, zero_division=0),
        ]
        metric_columns = st.columns(4)
        for metric_column, metric_name, metric_value in zip(metric_columns, metric_names, metric_values):
            metric_column.metric(metric_name, f"{metric_value:.3f}")
else:
    check(["time_slot","is_weekend","passenger_count","payment_type","trip_distance","duration_min","high_revenue_trip"])
    st.caption("Association Rules menggunakan Apriori. Tekan tombol untuk menjalankan analisis pada sampel.")
    support=st.slider("Minimum support",.02,.15,.05,.01)
    lift=st.slider("Minimum lift",1.0,3.0,1.2,.1)
    if st.button("Generate rules"):
        from mlxtend.frequent_patterns import apriori,association_rules
        x=df[["time_slot","is_weekend","passenger_count","payment_type","trip_distance","duration_min","high_revenue_trip"]].sample(min(7000,len(df)),random_state=42).dropna().copy()
        x["distance_band"]=pd.cut(x.trip_distance,[0,2,5,15,200],labels=["short","medium","long","very long"])
        x["duration_band"]=pd.cut(x.duration_min,[0,10,20,40,300],labels=["quick","moderate","long","very long"])
        x["weekend"]=x.is_weekend.map({0:"weekday",1:"weekend"})
        x["payment"]=x.payment_type.map({1:"card",2:"cash"}).fillna("other")
        x["revenue"]=x.high_revenue_trip.map({0:"standard",1:"high"})
        basket=pd.get_dummies(x[["time_slot","distance_band","duration_band","weekend","payment","revenue"]].astype(str)).astype(bool)
        frequent=apriori(basket,min_support=support,use_colnames=True)
        if len(frequent)<2: st.warning("No frequent itemsets. Lower support.")
        else:
            rules=association_rules(frequent,metric="lift",min_threshold=lift)
            if rules.empty: st.warning("No rules at this lift threshold.")
            else:
                rules["antecedents"]=rules.antecedents.apply(lambda s:", ".join(sorted(s)))
                rules["consequents"]=rules.consequents.apply(lambda s:", ".join(sorted(s)))
                st.dataframe(rules.sort_values("lift",ascending=False)[["antecedents","consequents","support","confidence","lift"]].head(20))
