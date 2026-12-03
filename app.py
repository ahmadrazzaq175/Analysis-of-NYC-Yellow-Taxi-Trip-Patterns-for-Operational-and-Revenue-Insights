import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="NYC Yellow Taxi Analytics", layout="wide")
st.title("NYC Yellow Taxi: Operational & Revenue Insights")
st.caption("Clustering • Time Series • Classification • Association Rules")

@st.cache_data(show_spinner=False)
def read_parquet_bytes(raw):
    import io
    return pd.read_parquet(io.BytesIO(raw))

uploaded = st.file_uploader("Upload cleaned df_clean_taxi_2025.parquet", type=["parquet"])
try:
    df = read_parquet_bytes(uploaded.getvalue()) if uploaded else pd.read_parquet("data/df_clean_taxi_2025.parquet")
except Exception as err:
    st.error("Parquet gagal dibaca. Gunakan df_clean_taxi_2025.parquet hasil notebook 01, bukan file raw.")
    st.code(str(err))
    st.stop()

st.success(f"Dataset loaded: {len(df):,} rows")
mode = st.sidebar.selectbox("Pilih approach", ["Overview", "Clustering", "Time Series", "Classification", "Association Rules"])

if mode == "Overview":
    x,y,z,w=st.columns(4)
    x.metric("Trips",f"{len(df):,}")
    y.metric("Average distance",f"{df['trip_distance'].mean():.2f} mi")
    z.metric("Average duration",f"{df['duration_min'].mean():.1f} min")
    w.metric("High revenue share",f"{df['high_revenue_trip'].mean():.1%}")
    st.bar_chart(df.groupby("pickup_hour").size())
    st.bar_chart(df["PULocationID"].value_counts().head(10))

elif mode == "Clustering":
    cols=["trip_distance","duration_min","pickup_hour","is_weekend","fare_amount","total_amount"]
    sample=df[cols].sample(min(10000,len(df)),random_state=42).dropna()
    k=st.slider("K-Means clusters",2,8,4)
    scaled=StandardScaler().fit_transform(sample)
    sample=sample.copy()
    sample["cluster"]=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(scaled).astype(str)
    st.dataframe(sample.groupby("cluster")[cols].mean().round(2),use_container_width=True)
    st.scatter_chart(sample,x="trip_distance",y="total_amount",color="cluster")
    st.caption("K-Means dijalankan pada sampel agar lebih ringan untuk hosting.")

elif mode == "Time Series":
    ts=df[["tpep_pickup_datetime","total_amount"]].copy()
    ts["date"]=pd.to_datetime(ts["tpep_pickup_datetime"]).dt.date
    daily=ts.groupby("date").agg(trips=("total_amount","count"),revenue=("total_amount","sum")).reset_index()
    daily["date"]=pd.to_datetime(daily["date"])
    daily=daily.sort_values("date")
    daily["rolling_7d"]=daily["trips"].rolling(7,min_periods=1).mean()
    st.line_chart(daily.set_index("date")[["trips","rolling_7d"]])
    st.line_chart(daily.set_index("date")[["revenue"]])
    st.dataframe(daily.tail(15),use_container_width=True)
    st.caption("Analisis tren/rolling average dari notebook, bukan prediksi tanggal mendatang.")

elif mode == "Classification":
    features=["trip_distance","duration_min","speed_mph","pickup_hour","is_weekend","passenger_count","RatecodeID","PULocationID","DOLocationID","payment_type","tolls_amount"]
    sample=df[features+["high_revenue_trip"]].sample(min(12000,len(df)),random_state=42).dropna()
    chosen=st.selectbox("Model",["Decision Tree","Random Forest","KNN","SVM"])
    if st.button("Train & evaluate"):
        Xtr,Xte,ytr,yte=train_test_split(sample[features],sample["high_revenue_trip"].astype(int),test_size=.2,random_state=42,stratify=sample["high_revenue_trip"])
        if chosen=="Decision Tree": model=DecisionTreeClassifier(max_depth=6,random_state=42)
        elif chosen=="Random Forest": model=RandomForestClassifier(n_estimators=60,max_depth=10,n_jobs=-1,random_state=42)
        elif chosen=="KNN": model=make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=7))
        else: model=make_pipeline(StandardScaler(),SVC(kernel="rbf",C=1.0))
        model.fit(Xtr,ytr)
        pred=model.predict(Xte)
        a,b,c,d=st.columns(4)
        a.metric("Accuracy",f"{accuracy_score(yte,pred):.3f}")
        b.metric("Precision",f"{precision_score(yte,pred,zero_division=0):.3f}")
        c.metric("Recall",f"{recall_score(yte,pred,zero_division=0):.3f}")
        d.metric("F1",f"{f1_score(yte,pred,zero_division=0):.3f}")

else:
    cols=["time_slot","is_weekend","passenger_count","payment_type","trip_distance","duration_min","high_revenue_trip"]
    sample=df[cols].sample(min(10000,len(df)),random_state=42).dropna().copy()
    sample["distance_group"]=pd.cut(sample["trip_distance"],[0,2,5,15,200],labels=["short","medium","long","very long"])
    sample["duration_group"]=pd.cut(sample["duration_min"],[0,10,20,40,300],labels=["quick","moderate","long","very long"])
    sample["weekend"]=sample["is_weekend"].map({0:"weekday",1:"weekend"})
    sample["payment"]=sample["payment_type"].map({1:"card",2:"cash"}).fillna("other")
    sample["revenue"]=sample["high_revenue_trip"].map({0:"standard",1:"high"})
    basket=pd.get_dummies(sample[["time_slot","distance_group","duration_group","weekend","payment","revenue"]].astype(str)).astype(bool)
    support=st.slider("Minimum support",0.02,0.15,0.05,0.01)
    lift=st.slider("Minimum lift",1.0,3.0,1.2,0.1)
    if st.button("Generate rules"):
        frequent=apriori(basket,min_support=support,use_colnames=True)
        if frequent.empty or len(frequent)<2:
            st.warning("Frequent itemsets tidak ditemukan. Coba minimum support lebih rendah.")
        else:
            rules=association_rules(frequent,metric="lift",min_threshold=lift)
            if rules.empty: st.warning("Tidak ada rules untuk threshold ini.")
            else:
                rules["antecedents"]=rules["antecedents"].apply(lambda s:", ".join(sorted(s)))
                rules["consequents"]=rules["consequents"].apply(lambda s:", ".join(sorted(s)))
                st.dataframe(rules.sort_values(["lift","confidence"],ascending=False)[["antecedents","consequents","support","confidence","lift"]].head(20),use_container_width=True)
