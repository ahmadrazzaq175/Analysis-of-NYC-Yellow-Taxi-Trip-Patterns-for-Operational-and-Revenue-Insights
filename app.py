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
    st.info("Analisis historis saja. Dataset tersedia untuk Oktober dan Desember 2025; November tidak tersedia, sehingga tidak dilakukan forecasting.")
    daily=db.execute(f"""SELECT CAST(date_trunc('day', try_cast(tpep_pickup_datetime AS TIMESTAMP)) AS DATE) AS date,
        count(*) AS trips, sum(total_amount) AS revenue
        FROM {source} WHERE try_cast(tpep_pickup_datetime AS TIMESTAMP) IS NOT NULL
        GROUP BY 1 ORDER BY 1""").df()
    if daily.empty:
        st.warning("Tidak ada data tanggal yang valid.")
    else:
        daily["date"]=pd.to_datetime(daily["date"])
        daily["month"]=daily["date"].dt.strftime("%B %Y")
        daily=daily.sort_values("date")
        daily["trips_7day_avg"]=daily.groupby(daily["date"].dt.to_period("M"))["trips"].transform(lambda s:s.rolling(7,min_periods=1).mean())
        # Reindex to calendar days: dates with no observations remain null, so the plot visibly breaks across missing November.
        full_index=pd.date_range(daily.date.min(),daily.date.max(),freq="D")
        plot=daily.set_index("date")[["trips","trips_7day_avg","revenue"]].reindex(full_index)
        plot.index.name="date"
        st.subheader("Daily trips (7-day average calculated within each available month)")
        st.line_chart(plot[["trips","trips_7day_avg"]])
        st.subheader("Daily revenue")
        st.line_chart(plot[["revenue"]])
        monthly=daily.groupby(daily["date"].dt.strftime("%B %Y")).agg(
            trips=("trips","sum"),revenue=("revenue","sum"),observed_days=("date","nunique")).reset_index(names="month")
        st.subheader("Monthly comparison — available months only")
        st.dataframe(monthly,use_container_width=True,hide_index=True)
        st.caption("The gap for November is intentionally left blank. No values are forecast or interpolated.")
        st.dataframe(daily.tail(15),use_container_width=True,hide_index=True)
elif approach=="Classification":
    cols=["trip_distance","duration_min","speed_mph","pickup_hour","is_weekend","passenger_count","RatecodeID","PULocationID","DOLocationID","payment_type","tolls_amount","high_revenue_trip"]
    check(cols)
    st.caption("Keempat algoritma diuji pada sampel dan train/test split yang sama. Model terbaik dipilih berdasarkan F1-score; tabel tetap menampilkan Accuracy, Precision, Recall, dan F1.")
    if st.button("Compare all 4 classifiers"):
        from sklearn.model_selection import train_test_split
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.svm import SVC
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
        sample=db.execute(f"SELECT {','.join(cols)} FROM {source} USING SAMPLE reservoir(8000 ROWS)").df().dropna()
        if len(sample)<100 or sample.high_revenue_trip.nunique()<2:
            st.error("Sampel tidak cukup atau target hanya memiliki satu kelas. Coba ulangi.")
            st.stop()
        X=sample[cols[:-1]]; y=sample.high_revenue_trip.astype(int)
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
        models={
            "Decision Tree":DecisionTreeClassifier(max_depth=6,random_state=42),
            "Random Forest":RandomForestClassifier(n_estimators=60,max_depth=10,n_jobs=-1,random_state=42),
            "KNN":make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=7)),
            "SVM":make_pipeline(StandardScaler(),SVC(C=1.0,kernel="linear"))
        }
        rows=[]; fitted={}
        progress=st.progress(0)
        status=st.empty()
        for i,(name,model) in enumerate(models.items(),start=1):
            status.write(f"Training {name} ({i}/4)...")
            model.fit(Xtr,ytr); pred=model.predict(Xte); fitted[name]=model
            rows.append({"Model":name,"Accuracy":accuracy_score(yte,pred),
                "Precision":precision_score(yte,pred,zero_division=0),
                "Recall":recall_score(yte,pred,zero_division=0),
                "F1-score":f1_score(yte,pred,zero_division=0)})
            progress.progress(i/4)
        status.empty(); progress.empty()
        results=pd.DataFrame(rows).sort_values("F1-score",ascending=False).reset_index(drop=True)
        best_name=results.iloc[0]["Model"]
        st.success(f"Best model by F1-score: {best_name} (F1 = {results.iloc[0]['F1-score']:.3f})")
        st.dataframe(results.style.format({c:"{:.3f}" for c in ["Accuracy","Precision","Recall","F1-score"]}),use_container_width=True,hide_index=True)
        rf=fitted["Random Forest"]
        st.session_state["classification_rf_model"]=rf
        st.session_state["classification_rf_features"]=list(X.columns)
        st.session_state["classification_rf_defaults"]=X.median(numeric_only=True).to_dict()
        st.subheader("Feature importance — Random Forest")
        st.caption("Feature importance menunjukkan kontribusi relatif fitur pada model Random Forest. Nilainya bukan input yang diisi pengguna.")
        importance=pd.DataFrame({"Feature":X.columns,"Importance":rf.feature_importances_}).sort_values("Importance",ascending=True).set_index("Feature")
        st.bar_chart(importance)
        st.dataframe(importance.sort_values("Importance",ascending=False).round(4),use_container_width=True)

    if "classification_rf_model" in st.session_state:
        st.subheader("Prediksi kategori pendapatan perjalanan")
        st.caption("Isi karakteristik satu perjalanan. Model Random Forest menggunakan fitur dan target yang sama dengan analisis notebook.")
        features=st.session_state["classification_rf_features"]
        defaults=st.session_state["classification_rf_defaults"]
        with st.form("rf_trip_prediction_form"):
            a,b,c=st.columns(3)
            duration=a.number_input("Durasi (menit)",min_value=0.0,value=float(defaults.get("duration_min",20)),step=1.0)
            distance=b.number_input("Jarak (mil)",min_value=0.0,value=float(defaults.get("trip_distance",3)),step=0.1)
            speed=c.number_input("Kecepatan (mph)",min_value=0.0,value=float(defaults.get("speed_mph",10)),step=1.0)
            d,e,f=st.columns(3)
            pickup_hour=d.number_input("Jam pickup (0–23)",min_value=0,max_value=23,value=int(round(defaults.get("pickup_hour",12))))
            weekend=e.selectbox("Hari",options=[0,1],index=int(round(defaults.get("is_weekend",0))),format_func=lambda x:"Weekend" if x==1 else "Weekday")
            passenger=f.number_input("Jumlah penumpang",min_value=0,max_value=9,value=int(round(defaults.get("passenger_count",1))))
            g,h,i=st.columns(3)
            ratecode=g.number_input("RatecodeID",min_value=1,max_value=99,value=max(1,int(round(defaults.get("RatecodeID",1)))))
            pu=h.number_input("PULocationID",min_value=1,max_value=999,value=max(1,int(round(defaults.get("PULocationID",161)))))
            do=i.number_input("DOLocationID",min_value=1,max_value=999,value=max(1,int(round(defaults.get("DOLocationID",236)))))
            j,k=st.columns(2)
            payment=j.number_input("Payment type",min_value=1,max_value=99,value=max(1,int(round(defaults.get("payment_type",1)))))
            toll=k.number_input("Tolls (USD)",min_value=0.0,value=float(defaults.get("tolls_amount",0)),step=0.5)
            predict=st.form_submit_button("Prediksi perjalanan")
        if predict:
            values={"trip_distance":distance,"duration_min":duration,"speed_mph":speed,"pickup_hour":pickup_hour,
                    "is_weekend":weekend,"passenger_count":passenger,"RatecodeID":ratecode,
                    "PULocationID":pu,"DOLocationID":do,"payment_type":payment,"tolls_amount":toll}
            row=pd.DataFrame([[values[col] for col in features]],columns=features)
            model=st.session_state["classification_rf_model"]
            result=int(model.predict(row)[0])
            st.success("Prediksi: **High Revenue Trip**" if result==1 else "Prediksi: **Standard Revenue Trip**")
            if hasattr(model,"predict_proba"):
                probability=float(model.predict_proba(row)[0][list(model.classes_).index(1)])
                st.metric("Probabilitas High Revenue",f"{probability:.1%}")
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
