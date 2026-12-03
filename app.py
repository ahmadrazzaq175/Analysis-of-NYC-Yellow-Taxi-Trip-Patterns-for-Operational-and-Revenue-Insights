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

st.set_page_config(page_title='NYC Yellow Taxi Analytics', layout='wide')
st.title('NYC Yellow Taxi: Operational & Revenue Insights')
st.write('Four approaches: clustering, time-series exploration, classification, and association rules.')
uploaded = st.file_uploader('Upload cleaned df_clean_taxi_2025.parquet', type=['parquet'])
try:
    df = pd.read_parquet(uploaded) if uploaded else pd.read_parquet('data/df_clean_taxi_2025.parquet')
except Exception:
    st.info('Dataset belum tersedia. Upload file cleaned Parquet, atau jalankan notebook 01 dan letakkan hasilnya di data/df_clean_taxi_2025.parquet. Data tidak disertakan karena ukurannya besar.')
    st.stop()

tabs = st.tabs(['Overview','Clustering','Time Series','Classification','Association Rules'])
with tabs[0]:
    a,b,c,d = st.columns(4)
    a.metric('Trips', f'{len(df):,}')
    b.metric('Avg distance', f'{df.trip_distance.mean():.2f} mi')
    c.metric('Avg duration', f'{df.duration_min.mean():.1f} min')
    d.metric('High revenue share', f'{df.high_revenue_trip.mean():.1%}')
    st.bar_chart(df.groupby('pickup_hour').size())
    st.bar_chart(df.PULocationID.value_counts().head(10))
with tabs[1]:
    feats=['trip_distance','duration_min','pickup_hour','is_weekend','fare_amount','total_amount']
    sample=df.sample(min(20000,len(df)),random_state=42)[feats].dropna()
    k=st.slider('K-Means clusters',2,8,4)
    X=StandardScaler().fit_transform(sample)
    sample=sample.copy(); sample['cluster']=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(X).astype(str)
    st.dataframe(sample.groupby('cluster')[feats].mean().round(2))
    st.scatter_chart(sample,x='trip_distance',y='total_amount',color='cluster')
with tabs[2]:
    t=df.copy(); t['date']=pd.to_datetime(t.tpep_pickup_datetime).dt.date
    daily=t.groupby('date').agg(trips=('total_amount','count'),revenue=('total_amount','sum')).reset_index()
    daily['date']=pd.to_datetime(daily.date); daily=daily.sort_values('date')
    daily['rolling_7d']=daily.trips.rolling(7,min_periods=1).mean()
    st.line_chart(daily.set_index('date')[['trips','rolling_7d']])
    st.line_chart(daily.set_index('date')[['revenue']])
    st.caption('Descriptive daily trend and rolling average, not a trained future forecasting model.')
with tabs[3]:
    features=['trip_distance','duration_min','speed_mph','pickup_hour','is_weekend','passenger_count','RatecodeID','PULocationID','DOLocationID','payment_type','tolls_amount']
    data=df[features+['high_revenue_trip']].dropna()\n    data=data.sample(min(20000,len(data)),random_state=42)
    model_name=st.selectbox('Classifier',['Decision Tree','Random Forest','KNN','SVM'])
    if st.button('Train and evaluate'):
        X_train,X_test,y_train,y_test=train_test_split(data[features],data.high_revenue_trip.astype(int),test_size=.2,random_state=42,stratify=data.high_revenue_trip)
        if model_name=='Decision Tree': model=DecisionTreeClassifier(max_depth=6,random_state=42)
        elif model_name=='Random Forest': model=RandomForestClassifier(n_estimators=80,max_depth=12,n_jobs=-1,random_state=42)
        elif model_name=='KNN': model=make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=7))
        else: model=make_pipeline(StandardScaler(),SVC(kernel='rbf',C=1.0))
        model.fit(X_train,y_train); pred=model.predict(X_test)
        x,y,z,w=st.columns(4)
        x.metric('Accuracy',f'{accuracy_score(y_test,pred):.3f}'); y.metric('Precision',f'{precision_score(y_test,pred,zero_division=0):.3f}'); z.metric('Recall',f'{recall_score(y_test,pred,zero_division=0):.3f}'); w.metric('F1',f'{f1_score(y_test,pred,zero_division=0):.3f}')
with tabs[4]:
    cols=['time_slot','is_weekend','passenger_count','payment_type','trip_distance','duration_min','high_revenue_trip']
    ar=df[cols].dropna().sample(min(20000,len(df)),random_state=42).copy()
    ar['distance_band']=pd.cut(ar.trip_distance,[0,2,5,15,200],labels=['short','medium','long','very long'])
    ar['duration_band']=pd.cut(ar.duration_min,[0,10,20,40,300],labels=['quick','moderate','long','very long'])
    ar['weekend']=ar.is_weekend.map({0:'weekday',1:'weekend'}); ar['payment']=ar.payment_type.map({1:'card',2:'cash'}).fillna('other'); ar['revenue']=ar.high_revenue_trip.map({0:'standard',1:'high'})
    basket=pd.get_dummies(ar[['time_slot','distance_band','duration_band','weekend','payment','revenue']].astype(str)).astype(bool)
    support=st.slider('Minimum support',.02,.15,.05,.01); min_lift=st.slider('Minimum lift',1.0,3.0,1.2,.1)
    if st.button('Generate rules'):
        freq=apriori(basket,min_support=support,use_colnames=True); rules=association_rules(freq,metric='lift',min_threshold=min_lift)
        if rules.empty: st.warning('No rules found for this threshold.')
        else:
            rules['antecedents']=rules.antecedents.apply(lambda s:', '.join(sorted(s))); rules['consequents']=rules.consequents.apply(lambda s:', '.join(sorted(s)))
            st.dataframe(rules.sort_values(['lift','confidence'],ascending=False)[['antecedents','consequents','support','confidence','lift']].head(20))