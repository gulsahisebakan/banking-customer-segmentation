# 🏦 Bank Customer Segmentation Analysis

> An end-to-end data analysis project that applies K-Means clustering to 10,000 real bank customers to identify behavioral segments and deliver actionable retention strategies.

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.54-red?logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.8-orange?logo=scikit-learn)
![Plotly](https://img.shields.io/badge/Plotly-6.6-darkblue?logo=plotly)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 📌 Project Overview

This project performs a full customer segmentation analysis on a real Kaggle banking dataset. Starting from raw exploration, it identifies 6 distinct customer personas using unsupervised machine learning, and presents findings through an interactive dashboard with business recommendations.

This mirrors the work done by data analysts at banks, fintechs, and financial institutions to understand customer behavior and reduce churn.

**Dataset:** [Bank Customer Churn Dataset — Kaggle](https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset)
10,000 customers × 12 features including credit score, balance, age, tenure, activity status, and churn label.

---

## 🔍 Key Findings

| Finding | Insight |
|---------|---------|
| **Germany churn rate** | 32.4% vs 16% in France/Spain — critical regional problem |
| **Product paradox** | 3-4 product customers churn at 83-100% — counterintuitive and alarming |
| **Wealthy churners** | Churned customers have $18K higher avg balance — bank losing best customers |
| **Gender gap** | Women churn at 25.1% vs 16.5% for men |
| **Best segment** | Engaged Loyalists churn at only 8% |
| **Worst segment** | Wealthy Inactives — high balance, 0% active, 32% churn |

---

## 👥 Customer Segments

| Segment | Size | Churn Rate | Profile |
|---------|------|-----------|---------|
| 💰 Wealthy Actives | 2,505 | 13% | High balance, 100% active — growth opportunity |
| ⚠️ Wealthy Inactives | 1,979 | 32% | High balance, completely disengaged — critical risk |
| 👻 Dormant Low-Value | 1,728 | 16% | Near-zero balance, inactive — low priority |
| ⭐ Engaged Loyalists | 1,725 | 8% | Low balance, 100% active — best retention |
| 🔴 High-Value Churners | 1,102 | 31% | High balance, multi-product, barely active |
| 👴 Senior At-Risk | 961 | 32% | Avg age 61, moderate activity — needs attention |

---

## 🧠 How It Works

### 1. `explore.py` — Exploratory Data Analysis
- Loads and inspects the raw dataset
- Checks data types, missing values, distributions
- Reveals key business insights — churn by country, gender, product count
- Identifies the most important patterns before any modeling

### 2. `segment.py` — K-Means Clustering
- Selects 7 behavioral features for clustering
- Scales data using StandardScaler (essential for distance-based algorithms)
- Uses Elbow Method + Silhouette Score to find optimal k=6
- Profiles each segment by age, balance, activity, churn rate
- Saves segmented data to `customers_segmented.csv`

### 3. `dashboard.py` — Interactive Streamlit Dashboard
- Segment size donut chart
- Churn rate by segment bar chart
- Balance distribution box plots
- Age distribution violin charts
- Geographic analysis — churn and segments by country
- Interactive scatter explorer — any metric vs any metric
- Segment summary table
- Business recommendations table

---

## 🛠️ Technology Stack

| Tool | Purpose |
|------|---------|
| **Python 3.14** | Core programming language |
| **Pandas** | Data loading, cleaning, exploration |
| **Scikit-learn** | StandardScaler + KMeans clustering |
| **Streamlit** | Interactive dashboard |
| **Plotly** | Charts — pie, bar, box, violin, scatter |
| **NumPy** | Numerical operations |

---

## ⚙️ Installation & Setup
```bash
# 1. Clone the repository
git clone https://github.com/gulsahisebakan/banking-customer-segmentation.git
cd banking-customer-segmentation

# 2. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run exploration
python explore.py

# 5. Run segmentation
python segment.py

# 6. Launch dashboard
python -m streamlit run dashboard.py
```

Open your browser at **http://localhost:8501**

---

## 📁 Project Structure
```
banking-customer-segmentation/
├── explore.py                        # EDA and initial insights
├── segment.py                        # K-Means clustering pipeline
├── dashboard.py                      # Interactive Streamlit dashboard
├── Bank Customer Churn Prediction.csv # Raw dataset from Kaggle
├── customers_segmented.csv           # Processed data with segment labels
├── requirements.txt                  # Dependencies
└── README.md
```

---

## 💡 What I Learned

- **Exploratory Data Analysis (EDA)** — systematically uncovering patterns before modeling
- **Feature scaling** — why StandardScaler is essential for K-Means
- **Unsupervised ML** — K-Means clustering with silhouette score optimization
- **Customer segmentation** — translating clusters into business personas
- **Business storytelling** — turning numbers into actionable recommendations

---

## 📄 License
MIT License