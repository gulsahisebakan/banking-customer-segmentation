import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── 1. PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bank Customer Segmentation",
    page_icon="🏦",
    layout="wide"
)

# ── 2. LOAD DATA ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("customers_segmented.csv")
    # Give segments business-friendly names based on their profiles
    segment_names = {
        0: "💰 Wealthy Actives",
        1: "👻 Dormant Low-Value",
        2: "👴 Senior At-Risk",
        3: "⚠️ Wealthy Inactives",
        4: "⭐ Engaged Loyalists",
        5: "🔴 High-Value Churners",
    }
    df["segment_name"] = df["segment"].map(segment_names)
    return df

df = load_data()

# Color map for segments
COLORS = {
    "💰 Wealthy Actives":     "#2ecc71",
    "👻 Dormant Low-Value":   "#95a5a6",
    "👴 Senior At-Risk":      "#e67e22",
    "⚠️ Wealthy Inactives":   "#e74c3c",
    "⭐ Engaged Loyalists":   "#3498db",
    "🔴 High-Value Churners": "#c0392b",
}

# ── 3. HEADER ─────────────────────────────────────────────────────────────────
st.title("🏦 Bank Customer Segmentation Dashboard")
st.markdown("*K-Means clustering analysis of 10,000 bank customers across 7 behavioral dimensions*")
st.divider()

# ── 4. SIDEBAR ────────────────────────────────────────────────────────────────
st.sidebar.title("🔍 Filters")
selected_segments = st.sidebar.multiselect(
    "Select Segments",
    options=df["segment_name"].unique().tolist(),
    default=df["segment_name"].unique().tolist()
)

selected_countries = st.sidebar.multiselect(
    "Select Countries",
    options=df["country"].unique().tolist(),
    default=df["country"].unique().tolist()
)

# Apply filters
filtered = df[
    (df["segment_name"].isin(selected_segments)) &
    (df["country"].isin(selected_countries))
]

# ── 5. KPI CARDS ──────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Customers",    f"{len(filtered):,}")
col2.metric("Overall Churn Rate", f"{filtered['churn'].mean()*100:.1f}%")
col3.metric("Avg Balance",        f"${filtered['balance'].mean():,.0f}")
col4.metric("Avg Credit Score",   f"{filtered['credit_score'].mean():.0f}")
col5.metric("Active Members",     f"{filtered['active_member'].mean()*100:.1f}%")

st.divider()

# ── 6. SEGMENT OVERVIEW ───────────────────────────────────────────────────────
st.subheader("👥 Customer Segments Overview")

col_left, col_right = st.columns(2)

with col_left:
    # Segment size pie chart
    seg_counts = filtered["segment_name"].value_counts().reset_index()
    seg_counts.columns = ["segment", "count"]
    fig_pie = px.pie(
        seg_counts,
        values="count",
        names="segment",
        title="Segment Size Distribution",
        color="segment",
        color_discrete_map=COLORS,
        hole=0.4
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    fig_pie.update_layout(showlegend=False)
    st.plotly_chart(fig_pie, use_container_width=True)

with col_right:
    # Churn rate by segment
    churn_by_seg = filtered.groupby("segment_name")["churn"].mean().mul(100).round(1).reset_index()
    churn_by_seg.columns = ["segment", "churn_rate"]
    churn_by_seg = churn_by_seg.sort_values("churn_rate", ascending=True)

    fig_churn = px.bar(
        churn_by_seg,
        x="churn_rate", y="segment",
        orientation="h",
        title="Churn Rate by Segment (%)",
        color="churn_rate",
        color_continuous_scale="RdYlGn_r",
        text="churn_rate",
        labels={"churn_rate": "Churn Rate (%)", "segment": ""}
    )
    fig_churn.update_traces(texttemplate="%{text}%", textposition="outside")
    fig_churn.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig_churn, use_container_width=True)

st.divider()

# ── 7. SEGMENT DEEP DIVE ──────────────────────────────────────────────────────
st.subheader("🔬 Segment Deep Dive")

col_a, col_b = st.columns(2)

with col_a:
    # Balance by segment box plot
    fig_box = px.box(
        filtered,
        x="segment_name", y="balance",
        color="segment_name",
        color_discrete_map=COLORS,
        title="Balance Distribution by Segment",
        labels={"balance": "Account Balance ($)", "segment_name": ""}
    )
    fig_box.update_layout(showlegend=False, xaxis_tickangle=-20)
    st.plotly_chart(fig_box, use_container_width=True)

with col_b:
    # Age distribution by segment
    fig_age = px.violin(
        filtered,
        x="segment_name", y="age",
        color="segment_name",
        color_discrete_map=COLORS,
        title="Age Distribution by Segment",
        labels={"age": "Age", "segment_name": ""}
    )
    fig_age.update_layout(showlegend=False, xaxis_tickangle=-20)
    st.plotly_chart(fig_age, use_container_width=True)

st.divider()

# ── 8. GEOGRAPHIC ANALYSIS ────────────────────────────────────────────────────
st.subheader("🌍 Geographic Analysis")

col_g1, col_g2 = st.columns(2)

with col_g1:
    # Churn by country
    churn_country = filtered.groupby("country")["churn"].mean().mul(100).round(1).reset_index()
    fig_country = px.bar(
        churn_country,
        x="country", y="churn",
        color="churn",
        color_continuous_scale="RdYlGn_r",
        title="Churn Rate by Country (%)",
        text="churn",
        labels={"churn": "Churn Rate (%)", "country": "Country"}
    )
    fig_country.update_traces(texttemplate="%{text}%", textposition="outside")
    fig_country.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig_country, use_container_width=True)

with col_g2:
    # Segment distribution by country
    seg_country = filtered.groupby(["country", "segment_name"]).size().reset_index(name="count")
    fig_seg_country = px.bar(
        seg_country,
        x="country", y="count",
        color="segment_name",
        color_discrete_map=COLORS,
        title="Segment Distribution by Country",
        labels={"count": "Customers", "country": "Country", "segment_name": "Segment"}
    )
    st.plotly_chart(fig_seg_country, use_container_width=True)

st.divider()

# ── 9. SCATTER PLOT ───────────────────────────────────────────────────────────
st.subheader("🔭 Customer Scatter Explorer")

col_x, col_y = st.columns(2)
numeric_cols = ["credit_score", "age", "tenure", "balance", "estimated_salary", "products_number"]

with col_x:
    x_axis = st.selectbox("X Axis", numeric_cols, index=3)  # balance
with col_y:
    y_axis = st.selectbox("Y Axis", numeric_cols, index=0)  # credit_score

fig_scatter = px.scatter(
    filtered.sample(min(2000, len(filtered))),
    x=x_axis, y=y_axis,
    color="segment_name",
    color_discrete_map=COLORS,
    opacity=0.6,
    title=f"{x_axis.replace('_',' ').title()} vs {y_axis.replace('_',' ').title()} by Segment",
    labels={"segment_name": "Segment"},
    hover_data=["age", "country", "churn"]
)
st.plotly_chart(fig_scatter, use_container_width=True)

st.divider()

# ── 10. SEGMENT SUMMARY TABLE ─────────────────────────────────────────────────
st.subheader("📋 Segment Summary Table")

summary = filtered.groupby("segment_name").agg(
    Customers=      ("customer_id",      "count"),
    Avg_Age=        ("age",              "mean"),
    Avg_Balance=    ("balance",          "mean"),
    Avg_Salary=     ("estimated_salary", "mean"),
    Avg_Credit=     ("credit_score",     "mean"),
    Avg_Products=   ("products_number",  "mean"),
    Active_Pct=     ("active_member",    "mean"),
    Churn_Rate=     ("churn",            "mean"),
).round(2).reset_index()

summary["Avg_Balance"] = summary["Avg_Balance"].apply(lambda x: f"${x:,.0f}")
summary["Avg_Salary"]  = summary["Avg_Salary"].apply(lambda x: f"${x:,.0f}")
summary["Churn_Rate"]  = summary["Churn_Rate"].apply(lambda x: f"{x*100:.1f}%")
summary["Active_Pct"]  = summary["Active_Pct"].apply(lambda x: f"{x*100:.1f}%")
summary.columns = ["Segment", "Customers", "Avg Age", "Avg Balance",
                   "Avg Salary", "Avg Credit", "Avg Products", "Active %", "Churn Rate"]

st.dataframe(summary, use_container_width=True, hide_index=True)

st.divider()

# ── 11. BUSINESS RECOMMENDATIONS ─────────────────────────────────────────────
st.subheader("💼 Business Recommendations")

st.markdown("""
| Segment | Priority | Recommended Action |
|---------|----------|-------------------|
| ⚠️ Wealthy Inactives | 🔴 Critical | Re-engagement campaign — offer premium products, personal banker |
| 🔴 High-Value Churners | 🔴 Critical | Immediate retention offers — discounts, loyalty rewards |
| 👴 Senior At-Risk | 🟠 High | Dedicated senior banking program, simplified products |
| 👻 Dormant Low-Value | 🟡 Medium | Low-cost digital re-engagement, automated nudges |
| 💰 Wealthy Actives | 🟢 Grow | Upsell premium products, wealth management services |
| ⭐ Engaged Loyalists | 🟢 Retain | Loyalty rewards, referral programs |
""")