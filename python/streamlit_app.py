# python/streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from db import get_collection
from extract_reviews import extract_all, run_full_extraction
from utils import contains_crash_text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import altair as alt
import time

st.set_page_config(page_title="Play Reviews Dashboard", layout="wide")

COLL = get_collection()

# --- Helpers
@st.cache_data(ttl=120)
def fetch_sample_reviews(limit=200, apps=None):
    query = {}
    if apps:
        query["app"] = {"$in": apps}
    cursor = COLL.find(query).sort("at", -1).limit(limit)
    df = pd.DataFrame(list(cursor))
    if not df.empty and 'at' in df.columns:
        df['at'] = pd.to_datetime(df['at'])
    return df

@st.cache_data(ttl=120)
def fetch_all_reviews_for_apps(apps=None):
    query = {}
    if apps:
        query["app"] = {"$in": apps}
    cursor = COLL.find(query).sort("at", -1)
    df = pd.DataFrame(list(cursor))
    if not df.empty and 'at' in df.columns:
        df['at'] = pd.to_datetime(df['at'])
    return df

def human_readable_dt(x):
    if pd.isna(x): return ""
    return x.strftime("%Y-%m-%d %H:%M:%S")

def filter_df(df, app_sel, rating_sort, date_range, username, polarity):
    if app_sel:
        df = df[df['app'].isin(app_sel)]
    if date_range:
        start, end = date_range
        df = df[(df['at'] >= pd.to_datetime(start)) & (df['at'] <= pd.to_datetime(end) + pd.Timedelta(days=1))]
    if username:
        df = df[df['userName'].str.contains(username, case=False, na=False)]
    if polarity == "Positive":
        df = df[df['score'] >= 4]
    elif polarity == "Critical":
        df = df[df['score'] <= 2]
    if rating_sort:
        ascending = (rating_sort == "Rating: Low → High")
        df = df.sort_values("score", ascending=ascending)
    else:
        df = df.sort_values("at", ascending=False)
    return df

# --- Sidebar controls
st.sidebar.title("Controls")
page = st.sidebar.radio("Select Page", ["Dashboard", "Time-Series & Clusters", "Crash Analysis", "Manual Extract"])

# fetch distinct apps for controls
apps_list = COLL.distinct("app")
apps_list = sorted([a for a in apps_list if a])

if page == "Manual Extract":
    st.header("Manual Extract Reviews")
    st.write("Click the button below to run the extraction script (this will fetch reviews from Google Play and append to MongoDB).")
    if st.button("Run Extract (this may take time)"):
        with st.spinner("Running extractor..."):
            info = run_full_extraction()
        st.success("Extraction finished.")
        st.write(info)
    st.info("Note: For production schedule, run this extractor from a cron job or cloud function.")

elif page == "Dashboard":
    st.title("Reviews Dashboard")
    st.markdown("Sample of latest reviews (from DB).")

    apps_selected = st.multiselect("Select app(s)", options=apps_list, default=apps_list[:3])
    rating_sort = st.selectbox("Sort by rating or date", options=["Date (newest first)", "Rating: High → Low", "Rating: Low → High"])
    date_range = st.date_input("Date range", value=(datetime.utcnow().date() - timedelta(days=7), datetime.utcnow().date()))
    username = st.text_input("Filter by username (partial match)")
    polarity = st.selectbox("Polarity filter", options=["All", "Positive", "Critical"])
    limit = st.slider("Number of reviews to show", min_value=10, max_value=1000, value=200, step=10)

    # map sorting text to param
    rating_sort_param = None
    if rating_sort == "Rating: High → Low":
        rating_sort_param = "Rating: High → Low"
    elif rating_sort == "Rating: Low → High":
        rating_sort_param = "Rating: Low → High"

    df = fetch_sample_reviews(limit=limit*2, apps=apps_selected)  # fetch more to allow filtering
    if df.empty:
        st.warning("No reviews found. Run extractor first or check your DB.")
    else:
        df = filter_df(df, apps_selected, rating_sort_param, date_range, username, polarity if polarity != "All" else None)
        st.write(f"Showing {len(df)} reviews")
        # show table with selected columns
        display_df = df[['app', 'userName', 'score', 'content', 'at', 'reviewId']].copy()
        display_df['at'] = display_df['at'].apply(human_readable_dt)
        st.dataframe(display_df.reset_index(drop=True).rename(columns={
            "app":"App", "userName":"User", "score":"Rating", "content":"Review", "at":"Date", "reviewId":"ReviewId"
        }), use_container_width=True)

elif page == "Time-Series & Clusters":
    st.title("Time-Series Analysis & Clustering")

    app_for_analysis = st.selectbox("Select an app for analysis", options=apps_list)
    df = fetch_all_reviews_for_apps(apps=[app_for_analysis])
    if df.empty:
        st.warning("No data for selected app.")
    else:
        # hourly time series for past 24 hours (or fallback if no data)
        now = datetime.utcnow()
        last_24h = now - timedelta(hours=24)
        recent = df[df['at'] >= last_24h]
        if recent.empty:
            st.info("No reviews in the last 24 hours for this app.")
        # create hourly avg rating
        ts = df.copy()
        ts['hour'] = ts['at'].dt.floor('H')
        hourly = ts.groupby('hour')['score'].mean().reset_index().rename(columns={'score':'avg_rating'})
        if not hourly.empty:
            chart = alt.Chart(hourly).mark_line(point=True).encode(
                x=alt.X('hour:T', title='Hour'),
                y=alt.Y('avg_rating:Q', title='Average Rating')
            ).properties(title=f"Hourly average rating for {app_for_analysis}", width=800, height=300)
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("Not enough data for hourly chart.")

        # Clustering: use TF-IDF + PCA for visual clusters (3 clusters)
        st.subheader("Cluster chart (TF-IDF on review text)")
        text_df = df.dropna(subset=['content']).reset_index(drop=True)
        if text_df.shape[0] < 10:
            st.info("Not enough text reviews to cluster (need >=10).")
        else:
            # limit for speed
            sample = text_df.sample(n=min(2000, len(text_df)), random_state=42)
            contents = sample['content'].astype(str).tolist()
            vectorizer = TfidfVectorizer(max_features=2000, stop_words='english')
            X = vectorizer.fit_transform(contents)
            pca = PCA(n_components=2, random_state=42)
            X2 = pca.fit_transform(X.toarray())
            k = 3
            kmeans = KMeans(n_clusters=k, random_state=42)
            labels = kmeans.fit_predict(X2)

            plot_df = pd.DataFrame({
                'x': X2[:,0],
                'y': X2[:,1],
                'cluster': labels,
                'score': sample['score'].values,
                'snippet': sample['content'].str[:200].values
            })
            scatter = alt.Chart(plot_df).mark_circle(size=60).encode(
                x='x:Q', y='y:Q',
                color=alt.Color('cluster:N', title='Cluster'),
                tooltip=['snippet:N', 'score:Q']
            ).interactive().properties(width=800, height=450)
            st.altair_chart(scatter, use_container_width=True)
            st.markdown("**Cluster snippets** (randomly sampled):")
            for c in range(k):
                st.write(f"Cluster {c} sample review:")
                sample_row = plot_df[plot_df['cluster']==c].sample(1).iloc[0]
                st.write(f"Rating: {sample_row['score']} — {sample_row['snippet']}")

    # multi-app charts
    st.subheader("Daily average rating (all apps)")
    df_all = fetch_all_reviews_for_apps()
    if not df_all.empty:
        df_all['date'] = df_all['at'].dt.date
        daily_avg = df_all.groupby(['app','date'])['score'].mean().reset_index()
        # pick last day for bar chart
        last_date = daily_avg['date'].max()
        last_day = daily_avg[daily_avg['date'] == last_date]
        bar = alt.Chart(last_day).mark_bar().encode(
            x=alt.X('app:N', sort='-y', title='App'),
            y=alt.Y('score:Q', title=f'Average rating on {last_date}'),
            tooltip=['app','score']
        ).properties(width=900)
        st.altair_chart(bar, use_container_width=True)
    else:
        st.info("No reviews for daily avg chart.")

    st.subheader("Worm graph: compare two apps over last 24 hours")
    app1 = st.selectbox("App 1", options=apps_list, index=0, key="app1")
    app2 = st.selectbox("App 2", options=apps_list, index=1, key="app2")
    now = datetime.utcnow()
    since = now - timedelta(hours=24)
    df_recent = df_all[df_all['at'] >= since]
    if df_recent.empty:
        st.info("No data in last 24 hours across apps.")
    else:
        df_recent['hour'] = df_recent['at'].dt.floor('H')
        compare = df_recent[df_recent['app'].isin([app1, app2])].groupby(['hour','app'])['score'].mean().reset_index()
        line = alt.Chart(compare).mark_line(point=True).encode(
            x='hour:T',
            y='score:Q',
            color='app:N',
            tooltip=['app','hour','score']
        ).properties(width=900)
        st.altair_chart(line, use_container_width=True)

elif page == "Crash Analysis":
    st.title("Crash Analysis (last 24 hours)")
    app_choice = st.selectbox("Select app to analyze", options=apps_list)
    hours = st.slider("Look back (hours)", min_value=1, max_value=72, value=24)
    now = datetime.utcnow()
    since = now - timedelta(hours=hours)
    df = fetch_all_reviews_for_apps(apps=[app_choice])
    if df.empty:
        st.warning("No data for this app.")
    else:
        df_recent = df[df['at'] >= since]
        total_recent = len(df_recent)
        if total_recent == 0:
            st.info(f"No reviews in the last {hours} hours.")
        else:
            df_recent['has_crash'] = df_recent['content'].fillna('').apply(contains_crash_text)
            crash_count = int(df_recent['has_crash'].sum())
            pct = 100.0 * crash_count / total_recent
            st.metric(label="Reviews in period", value=total_recent)
            st.metric(label="Crash-related reviews", value=crash_count, delta=f"{pct:.2f}% of period")
            st.write("Sample crash reviews:")
            if crash_count > 0:
                sample_crash = df_recent[df_recent['has_crash']].head(20)
                sample_crash_display = sample_crash[['at','userName','score','content']].copy()
                sample_crash_display['at'] = sample_crash_display['at'].dt.strftime("%Y-%m-%d %H:%M:%S")
                st.dataframe(sample_crash_display.reset_index(drop=True), use_container_width=True)
            else:
                st.info("No crash-like reviews found in this period.")

# Footer
st.sidebar.markdown("---")
st.sidebar.write("Tip: run the extractor on a schedule (cron) or via a cloud function to keep DB updated.")
