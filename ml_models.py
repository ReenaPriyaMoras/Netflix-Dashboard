# ml_models.py — creates TF-IDF based recommender and KMeans clusters

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -------------------------------------------------------------
# Load cleaned Netflix dataset
# -------------------------------------------------------------
try:
    df = pd.read_csv("cleaned_netflix.csv")
except FileNotFoundError:
    raise FileNotFoundError("cleaned_netflix.csv not found. Run the cleaning script first.")


# -------------------------------------------------------------
# Prepare text field → combine genres + description
# -------------------------------------------------------------
df['genres'] = df['genres'].fillna("").astype(str)
df['description'] = df['description'].fillna("").astype(str)

df['text'] = df['genres'] + " " + df['description']


# -------------------------------------------------------------
# TF-IDF Matrix
# -------------------------------------------------------------
tfidf = TfidfVectorizer(
    stop_words='english',
    max_df=0.8,
    min_df=2
)

tfidf_matrix = tfidf.fit_transform(df['text'].fillna(''))


# -------------------------------------------------------------
# Cosine similarity matrix
# -------------------------------------------------------------
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)


# -------------------------------------------------------------
# Index mapping for title lookup
# -------------------------------------------------------------
df['title'] = df['title'].astype(str)
indices = pd.Series(df.index, index=df['title'].str.lower()).drop_duplicates()


# -------------------------------------------------------------
# Recommendation function
# -------------------------------------------------------------
def recommend(title, topn=5):
    """
    Returns top N recommended movies based on TF-IDF similarity.
    """
    title_l = str(title).strip().lower()

    if title_l not in indices:
        return ["Title not found — try exact title from dataset"]

    idx = indices[title_l]

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Exclude the same movie
    sim_scores = [s for s in sim_scores if s[0] != idx]

    top_idx = [i[0] for i in sim_scores[:topn]]
    return df['title'].iloc[top_idx].tolist()


# -------------------------------------------------------------
# KMeans clustering
# -------------------------------------------------------------
feature_cols = [col for col in ['imdb_score', 'runtime_mins', 'release_year'] if col in df.columns]

if len(feature_cols) == 0:
    raise ValueError("No numeric columns available for clustering.")

X = df[feature_cols].fillna(df[feature_cols].median())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Suppress sklearn warnings for future-proofing
kmeans = KMeans(n_clusters=4, random_state=42, n_init='auto')
df['cluster'] = kmeans.fit_predict(X_scaled)


# -------------------------------------------------------------
# Save enriched dataset
# -------------------------------------------------------------
df.to_csv("ml_enriched_netflix.csv", index=False)


# -------------------------------------------------------------
# Main entry point
# -------------------------------------------------------------
if __name__ == "__main__":
    print("ML enrichment saved to ml_enriched_netflix.csv")
    print("Total titles processed:", len(df))

