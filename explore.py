import pandas as pd
import numpy as np

# ── 1. LOAD DATA ──────────────────────────────────────────────────────────────
df = pd.read_csv("Bank Customer Churn Prediction.csv")

print("=" * 60)
print("📊 BANK CUSTOMER CHURN DATASET — INITIAL EXPLORATION")
print("=" * 60)

# ── 2. BASIC INFO ─────────────────────────────────────────────────────────────
print(f"\n📐 Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"\n📋 Column Names:")
for col in df.columns:
    print(f"   → {col}")

# ── 3. DATA TYPES ─────────────────────────────────────────────────────────────
print(f"\n🔢 Data Types:")
print(df.dtypes)

# ── 4. MISSING VALUES ─────────────────────────────────────────────────────────
print(f"\n❓ Missing Values:")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("   ✅ No missing values found!")
else:
    print(missing[missing > 0])

# ── 5. BASIC STATISTICS ───────────────────────────────────────────────────────
print(f"\n📈 Basic Statistics:")
print(df.describe().round(2))

# ── 6. CHURN DISTRIBUTION ─────────────────────────────────────────────────────
print(f"\n🎯 Churn Distribution:")
churn_counts = df["churn"].value_counts()
churn_pct    = df["churn"].value_counts(normalize=True) * 100
print(f"   Stayed:  {churn_counts[0]:,} customers ({churn_pct[0]:.1f}%)")
print(f"   Churned: {churn_counts[1]:,} customers ({churn_pct[1]:.1f}%)")

# ── 7. CATEGORICAL COLUMNS ────────────────────────────────────────────────────
print(f"\n🏷️  Unique Values in Categorical Columns:")
cat_cols = df.select_dtypes(include="object").columns
for col in cat_cols:
    print(f"   {col}: {df[col].unique().tolist()}")

# ── 8. KEY BUSINESS QUESTIONS ─────────────────────────────────────────────────
print(f"\n💡 Key Business Insights:")

print(f"\n   Average account balance:")
print(f"   → Overall: ${df['balance'].mean():,.2f}")
print(f"   → Churned: ${df[df['churn']==1]['balance'].mean():,.2f}")
print(f"   → Stayed:  ${df[df['churn']==0]['balance'].mean():,.2f}")

print(f"\n   Average credit score:")
print(f"   → Overall: {df['credit_score'].mean():.0f}")
print(f"   → Churned: {df[df['churn']==1]['credit_score'].mean():.0f}")
print(f"   → Stayed:  {df[df['churn']==0]['credit_score'].mean():.0f}")

print(f"\n   Churn rate by country:")
print(df.groupby("country")["churn"].mean().mul(100).round(1).apply(lambda x: f"{x}%"))

print(f"\n   Churn rate by gender:")
print(df.groupby("gender")["churn"].mean().mul(100).round(1).apply(lambda x: f"{x}%"))

print(f"\n   Churn rate by number of products:")
print(df.groupby("products_number")["churn"].mean().mul(100).round(1).apply(lambda x: f"{x}%"))

print("\n" + "=" * 60)
print("✅ Exploration complete!")
print("=" * 60)