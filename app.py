# app.py - Streamlit Netflix Analytics Dashboard

import streamlit as st
import pandas as pd
import plotly.express as px
import os

# ------------------- PAGE CONFIG ---------------------
st.set_page_config(layout="wide", page_title="Netflix Analytics Dashboard")
st.title("🎬 Netflix Analytics Dashboard")

# ------------------- LOAD DATA ---------------------
if os.path.exists("ml_enriched_netflix.csv"):
    df = pd.read_csv("ml_enriched_netflix.csv")
else:
    df = pd.read_csv("cleaned_netflix.csv")

# ------------------- CLEAN & NORMALIZE ---------------------
# Normalize type column
df['type'] = df['type'].astype(str).str.lower().str.strip()
df['type'] = df['type'].replace({
    "tv show": "TV Show",
    "tv": "TV Show",
    "series": "TV Show",
    "show": "TV Show",
    "movie": "Movie"
})

# Normalize genres
df['genres'] = df['genres'].fillna("Unknown").astype(str)

# ------------------- SIDEBAR FILTERS ---------------------
st.sidebar.header("Filters")

types = ["All"] + sorted(df['type'].dropna().unique().tolist())
type_sel = st.sidebar.selectbox("Content Type", types, index=0)

genre_q = st.sidebar.text_input("Filter by genre substring")

# ------------------- APPLY FILTERS ---------------------
df_display = df.copy()

if type_sel != "All":
    df_display = df_display[df_display['type'] == type_sel]

if genre_q.strip():
    df_display = df_display[df_display['genres'].str.contains(genre_q, case=False, na=False)]

# ------------------- KPIs ---------------------
col1, col2, col3 = st.columns(3)

col1.metric("Total Titles", len(df_display))
col2.metric("Movies", len(df_display[df_display['type'] == "Movie"]))
col3.metric("TV Shows", len(df_display[df_display['type'] == "TV Show"]))

# ---------------- VISUALIZATIONS -----------------
st.header("📊 Exploratory Visualizations")

left, right = st.columns([2, 1])

with left:
    # Movies vs TV Shows
    fig1 = px.histogram(df_display, x='type', title="Movies vs TV Shows")
    st.plotly_chart(fig1, use_container_width=True)

    # Top Genres
    genres = (
        df_display['genres']
        .dropna()
        .astype(str)
        .str.split(',')
        .explode()
        .str.strip()
    )
    top_gen = genres.value_counts().head(10)

    fig2 = px.bar(
        x=top_gen.values,
        y=top_gen.index,
        orientation='h',
        title="Top Genres"
    )
    st.plotly_chart(fig2, use_container_width=True)

# Scatter Plot
if 'release_year' in df_display.columns and 'runtime_mins' in df_display.columns:
    st.subheader("Release Year vs Runtime (minutes)")
    fig_sc = px.scatter(
        df_display,
        x='release_year',
        y='runtime_mins',
        color='type',
        hover_data=['title'],
        title="Release Year vs Runtime"
    )
    st.plotly_chart(fig_sc, use_container_width=True)

# ------------------- RECOMMENDER ---------------------
st.header("🎯 Content-based Recommender")

from ml_models import recommend

q = st.text_input("Enter exact title (case-insensitive):")

if q:
    recs = recommend(q, topn=5)
    st.subheader("Recommendations:")
    for r in recs:
        st.write("•", r)

# ------------------- CLUSTERING ---------------------
st.header("🔵 KMeans Clustering Visualization")

if 'cluster' in df_display.columns:
    fig_cluster = px.scatter(
        df_display,
        x='release_year',
        y='runtime_mins',
        color=df_display['cluster'].astype(str),
        hover_data=['title'],
        title="Clusters (Color = Cluster)"
    )
    fig_cluster.update_layout(
        xaxis_title="Release Year",
        yaxis_title="Runtime (minutes)"
    )
    st.plotly_chart(fig_cluster, use_container_width=True)

# ------------------- DATA TABLE ---------------------
st.header("📄 Data Table")
st.dataframe(df_display.sample(min(500, len(df_display))).reset_index(drop=True))
