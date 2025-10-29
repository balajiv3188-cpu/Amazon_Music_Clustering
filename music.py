# ==========================================
# 🎵 Amazon Music Clustering – Optimized Streamlit App
# ==========================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ------------------------------------------------------------
# 1️⃣ PAGE CONFIG
# ------------------------------------------------------------
st.set_page_config(page_title="Amazon Music Cluster Visualizer", layout="wide")
st.title("🎧 Amazon Music Clustering Dashboard (Optimized)")
st.markdown("""
Explore clustering patterns in Amazon Music data using  
*K-Means, DBSCAN, and Hierarchical Clustering.*
---
""")

# ------------------------------------------------------------
# 2️⃣ LOAD & CACHE DATA
# ------------------------------------------------------------
@st.cache_data
def load_data():
    path = r"C:\Users\balaj\OneDrive\Documents\Guvi_Projects\Amazon_Music_Clustering\amazon_music_clusters_all_methods.csv"
    return pd.read_csv(path)

df = load_data()
numeric_features = ['danceability', 'energy', 'valence', 'tempo']

# ------------------------------------------------------------
# 3️⃣ SIDEBAR FILTERS
# ------------------------------------------------------------
st.sidebar.header("⚙ Filter Options")
method = st.sidebar.selectbox("Select Clustering Method", ["K-Means", "DBSCAN", "Hierarchical"])
cluster_col = {"K-Means": "cluster", "DBSCAN": "cluster_dbscan", "Hierarchical": "cluster_hc"}[method]

st.sidebar.markdown("""
### 💡 Business Use Cases
- Personalized Playlist Curation  
- Improved Song Discovery  
- Artist Analysis  
- Market Segmentation
""")

# Filter out invalid cluster rows
df_vis = df.dropna(subset=[cluster_col]).copy()
df_vis[cluster_col] = df_vis[cluster_col].astype(int)

# ------------------------------------------------------------
# 4️⃣ DATA OVERVIEW
# ------------------------------------------------------------
st.subheader("📊 Dataset Overview")
st.dataframe(df_vis.head(10))

cols = st.columns(3)
cols[0].metric("Number of Songs", len(df_vis))
cols[1].metric("Number of Clusters", df_vis[cluster_col].nunique())
cols[2].metric("Genres", df_vis['genres'].nunique())

# ------------------------------------------------------------
# 5️⃣ CLUSTER DISTRIBUTION
# ------------------------------------------------------------
st.subheader(f"🎨 {method} Cluster Distribution")

fig, ax = plt.subplots(figsize=(8, 4))
sns.barplot(x=df_vis[cluster_col].value_counts().index,
            y=df_vis[cluster_col].value_counts().values,
            ax=ax, palette="viridis")
ax.set_title(f"{method} – Cluster Size Distribution")
ax.set_xlabel("Cluster ID")
ax.set_ylabel("Number of Songs")
st.pyplot(fig)

# ------------------------------------------------------------
# 6️⃣ FEATURE PROFILE PER CLUSTER
# ------------------------------------------------------------
st.subheader("🎼 Average Feature Values per Cluster")

cluster_profile = df_vis.groupby(cluster_col)[numeric_features].mean()

fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(cluster_profile, annot=True, cmap='YlGnBu', fmt=".2f", ax=ax)
ax.set_title(f"{method} – Feature Profile Heatmap")
st.pyplot(fig)

# ------------------------------------------------------------
# 7️⃣ PCA VISUALIZATION
# ------------------------------------------------------------
st.subheader("🌀 PCA Visualization (2D Projection)")

@st.cache_data
def run_pca(data):
    pca = PCA(n_components=2)
    return pca.fit_transform(data[numeric_features])

pca_result = run_pca(df_vis)
df_vis[['pca1', 'pca2']] = pca_result

fig_pca = px.scatter(
    df_vis, x='pca1', y='pca2',
    color=df_vis[cluster_col].astype(str),
    hover_data=['genres'],
    title=f"{method} – PCA Cluster Visualization",
    color_discrete_sequence=px.colors.qualitative.Vivid
)
st.plotly_chart(fig_pca, use_container_width=True)

# ------------------------------------------------------------
# 8️⃣ FEATURE CORRELATION
# ------------------------------------------------------------
with st.expander("🔍 Feature Correlation Heatmap"):
    corr = df_vis[numeric_features].corr()
    fig_corr, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
    ax.set_title("Feature Correlation Matrix")
    st.pyplot(fig_corr)
st.caption("High correlation values indicate similar musical characteristics between features.")

# ------------------------------------------------------------
# 9️⃣ GENRE DISTRIBUTION PER CLUSTER
# ------------------------------------------------------------
st.subheader("🎶 Top Genres by Cluster")

top_genres = (
    df_vis.groupby(['genres', cluster_col])
    .size().reset_index(name='count')
    .sort_values('count', ascending=False)
    .head(15)
)

fig_genres = px.bar(
    top_genres, x='genres', y='count', color=cluster_col,
    title=f"Top Genres across {method} Clusters",
    color_discrete_sequence=px.colors.qualitative.Bold
)
st.plotly_chart(fig_genres, use_container_width=True)

# ------------------------------------------------------------
# 🔎 10️⃣ CLUSTER INTERPRETATION SUMMARY
# ------------------------------------------------------------
st.subheader("🧠 Cluster Interpretation Summary")

summary = df_vis.groupby(cluster_col)[numeric_features].mean().round(2)

for c_id, row in summary.iterrows():
    traits = []
    if row['energy'] > 0.7: traits.append("high-energy")
    if row['danceability'] > 0.7: traits.append("danceable")
    if row['valence'] > 0.6: traits.append("positive/happy")
    if row['tempo'] > 120: traits.append("fast-tempo")
    if not traits: traits.append("mellow or balanced")
    st.markdown(f"**Cluster {c_id}:** likely contains {', '.join(traits)} tracks.")

# ------------------------------------------------------------
# 11️⃣ QUALITY COMPARISON ACROSS METHODS
# ------------------------------------------------------------
st.subheader("📊 Cluster Quality Comparison Across Methods")

@st.cache_data
def compute_quality_summary(df):
    results = []
    for method_name, col in {
        "K-Means": "cluster",
        "DBSCAN": "cluster_dbscan",
        "Hierarchical": "cluster_hc"
    }.items():
        temp = df.dropna(subset=[col])
        X = temp[numeric_features]
        labels = temp[col]
        if len(set(labels)) > 1:
            if len(X) > 2000:
                X = X.sample(2000, random_state=42)
                labels = labels.loc[X.index]
            sil = silhouette_score(X, labels)
            dbi = davies_bouldin_score(X, labels)
            results.append([method_name, sil, dbi])
    return pd.DataFrame(results, columns=["Method", "Silhouette", "Davies–Bouldin"])

metrics_df = compute_quality_summary(df)
st.dataframe(metrics_df.style.format({"Silhouette": "{:.3f}", "Davies–Bouldin": "{:.3f}"}))
st.caption("✅ Higher Silhouette = Better | ✅ Lower Davies–Bouldin = Better")

# ------------------------------------------------------------
# 12️⃣ DOWNLOAD RESULTS
# ------------------------------------------------------------
st.subheader("⬇ Download Filtered Cluster Data")
csv = df_vis.to_csv(index=False).encode('utf-8')
st.download_button("Download CSV", csv, f"music_clusters_{method.lower()}.csv", "text/csv")

st.markdown("---")
st.caption("Built with ❤️ using Streamlit | Dataset: Amazon Music Single-Genre Artists")
