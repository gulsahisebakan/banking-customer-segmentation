import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ── 1. LOAD & PREPARE DATA ────────────────────────────────────────────────────
df = pd.read_csv("Bank Customer Churn Prediction.csv")

print("=" * 60)
print("🔍 CUSTOMER SEGMENTATION ANALYSIS")
print("=" * 60)

# ── 2. SELECT FEATURES FOR CLUSTERING ────────────────────────────────────────
# We choose features that describe customer behavior and value
# NOT customer_id (irrelevant) or churn (that's what we want to predict)
# We'll use churn later to see how segments relate to it

features = [
    "credit_score",      # Financial health
    "age",               # Life stage
    "tenure",            # Loyalty
    "balance",           # Wealth/engagement
    "products_number",   # Relationship depth
    "active_member",     # Engagement
    "estimated_salary",  # Income level
]

X = df[features].copy()

print(f"\n📊 Features used for clustering:")
for f in features:
    print(f"   → {f}")

# ── 3. SCALE THE DATA ─────────────────────────────────────────────────────────
# K-Means uses distance to group customers
# If one feature has values 0-1 and another has values 0-200,000
# the large-value feature will dominate completely
# StandardScaler fixes this by bringing all features to the same scale

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"\n✅ Data scaled using StandardScaler")

# ── 4. FIND OPTIMAL NUMBER OF CLUSTERS ───────────────────────────────────────
# The Elbow Method: run K-Means with different k values
# Plot inertia (how tight the clusters are) — look for the "elbow"
# Silhouette Score: measures how well-separated the clusters are (higher = better)

print(f"\n🔢 Finding optimal number of clusters...")
print(f"{'K':>4} | {'Inertia':>12} | {'Silhouette Score':>16}")
print("-" * 40)

inertias = []
silhouette_scores = []
k_range = range(2, 9)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    inertia = kmeans.inertia_
    sil_score = silhouette_score(X_scaled, labels)
    inertias.append(inertia)
    silhouette_scores.append(sil_score)
    print(f"{k:>4} | {inertia:>12.1f} | {sil_score:>16.4f}")

# Best k by silhouette score
best_k = k_range[np.argmax(silhouette_scores)]
print(f"\n✅ Best k by silhouette score: {best_k}")

# ── 5. FINAL CLUSTERING ───────────────────────────────────────────────────────
print(f"\n🎯 Running final K-Means with k={best_k}...")

kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["segment"] = kmeans_final.fit_predict(X_scaled)

# ── 6. ANALYZE SEGMENTS ───────────────────────────────────────────────────────
print(f"\n📊 Segment Profiles:")
print("=" * 60)

segment_profile = df.groupby("segment").agg(
    count=       ("customer_id",    "count"),
    avg_age=     ("age",            "mean"),
    avg_balance= ("balance",        "mean"),
    avg_salary=  ("estimated_salary","mean"),
    avg_credit=  ("credit_score",   "mean"),
    avg_tenure=  ("tenure",         "mean"),
    avg_products=("products_number","mean"),
    pct_active=  ("active_member",  "mean"),
    churn_rate=  ("churn",          "mean"),
).round(2)

segment_profile["avg_balance"] = segment_profile["avg_balance"].apply(lambda x: f"${x:,.0f}")
segment_profile["avg_salary"]  = segment_profile["avg_salary"].apply(lambda x: f"${x:,.0f}")
segment_profile["churn_rate"]  = segment_profile["churn_rate"].apply(lambda x: f"{x*100:.1f}%")
segment_profile["pct_active"]  = segment_profile["pct_active"].apply(lambda x: f"{x*100:.1f}%")

print(segment_profile.to_string())

# ── 7. NAME THE SEGMENTS ──────────────────────────────────────────────────────
# Based on the profiles we'll give each segment a business-friendly name
# This is what real analysts do — translate numbers into personas

print(f"\n💡 Saving segmented data...")
df.to_csv("customers_segmented.csv", index=False)
print(f"✅ Saved to customers_segmented.csv")
print(f"\n{'='*60}")
print(f"✅ Segmentation complete!")
print(f"{'='*60}")