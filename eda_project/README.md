# Advanced EDA & Feature Engineering
### DecodeLabs Industrial Training Kit — Project 1 | Batch 2026

---

## Project Overview

A **production-grade Exploratory Data Analysis and Feature Engineering pipeline**
built on the **Input → Process → Output (IPO) architecture** from the DecodeLabs framework.

**Dataset:** IMDb Movie Reviews (text + binary sentiment label)  
**Goal:** Transform raw, chaotic text data into a mathematically clean, ML-ready feature matrix.

---

## Folder Structure

```
eda_project/
├── data/
│   ├── raw/
│   │   └── dataset.csv              ← original IMDb reviews
│   └── processed/
│       └── cleaned_data.csv         ← final ML-ready output
│
├── notebooks/
│   └── EDA_Feature_Engineering.ipynb ← 15-cell production notebook
│
├── outputs/
│   └── figures/
│       ├── 01_missing_values.png
│       ├── 02_imputation_comparison.png
│       ├── 03_histograms.png
│       ├── 04_boxplots_outliers.png
│       ├── 05_winsorization.png
│       ├── 06_correlation_heatmap.png
│       └── 07_eda_dashboard.png
│
├── reports/
│   └── final_report.md
│
├── run_pipeline.py                  ← standalone script (same as notebook)
├── requirements.txt
└── README.md
```

---

## Pipeline Architecture

```
RAW TEXT (review, sentiment)
        │
        ▼
┌───────────────────────────────┐
│  PHASE 1 — INPUT FIDELITY     │
│  • HTML tag stripping         │
│  • Lowercase + punct removal  │
│  • Missing value audit        │
│  • IQR outlier detection      │
│  • Winsorization capping      │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│  PHASE 2 — PROCESSING ENGINE  │
│  • 8 features engineered      │
│  • Mean / Median / KNN demo   │
│  • Pearson correlation matrix │
│  • Multicollinearity removal  │
│  • One-Hot Encoding           │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│  PHASE 3 — OUTPUT CONTRACTS   │
│  • 4 quality assertions       │
│  • cleaned_data.csv saved     │
│  • 7 visualizations exported  │
└───────────────────────────────┘
```

---

## Features Engineered

| # | Feature | Formula | ML Signal |
|---|---------|---------|-----------|
| 1 | `review_word_count` | `len(tokens)` | Review length proxy |
| 2 | `unique_word_count` | `len(set(tokens))` | Vocabulary richness |
| 3 | `lexical_diversity` | unique / total | Writing sophistication |
| 4 | `positive_word_ratio` | pos_hits / total | Direct sentiment (+) |
| 5 | `negative_word_ratio` | neg_hits / total | Direct sentiment (−) |
| 6 | `avg_word_length` | mean(len(word)) | Stylometric signal |
| 7 | `sentence_count` | split on `[.!?]` | Structural complexity |
| 8 | `sentiment_score` | pos_ratio − neg_ratio | Net sentiment |

After multicollinearity removal (`|r| > 0.80`), **5 features retained** in final output.

---

## Key Decisions

### Missing Value Strategy
| Missingness | Method | Rationale |
|-------------|--------|-----------|
| < 5% | `dropna()` | Preserves volume, no synthetic bias |
| 5–20% (skewed) | Median | Robust to the very outliers it fills |
| 5–20% (correlated) | Group-wise | Retains sub-population variance |
| > 20% | KNN (k=5) | Captures multi-dimensional relationships; O(N²) cost |

### Outlier Treatment
- **Detection:** Z-Score (parametric, `|z| > 2.5`) + IQR (non-parametric, `1.5×IQR`)
- **Neutralization:** Winsorization via `pandas.Series.clip()` = `numpy.clip()` compiled C
- **NOT used:** Row deletion (destroys adjacent feature rows)

### Encoding
- **Binary target:** Direct `0/1` mapping
- **Multi-class:** One-Hot Encoding (`pd.get_dummies`) → orthogonal coordinate axes
- **NOT used:** Label Encoding for nominal data (introduces false ordinal distance)

---

## Visualizations

| File | Content | Insight |
|------|---------|---------|
| `01_missing_values.png` | Bar chart + pattern matrix | Missingness distribution per feature |
| `02_imputation_comparison.png` | KDE: Mean vs Median vs KNN | Distribution preservation comparison |
| `03_histograms.png` | 8-panel histograms | Skewness, kurtosis, mean vs median |
| `04_boxplots_outliers.png` | Boxplots split by sentiment | IQR boundaries, outlier flagging |
| `05_winsorization.png` | Before/After boxplots | Std reduction after capping |
| `06_correlation_heatmap.png` | Pearson matrix (lower triangle) | Feature–feature & feature–target |
| `07_eda_dashboard.png` | 12-panel summary | Full bivariate EDA |

---

## Quick Start

```bash
# 1. Clone / set up
cd eda_project

# 2. Install dependencies
pip install -r requirements.txt

# 3a. Run as script
python run_pipeline.py

# 3b. Run as notebook
jupyter notebook notebooks/EDA_Feature_Engineering.ipynb
```

---

## Resume Bullets

```
• Engineered 8 NLP features (lexical diversity, sentiment ratio, stylometric signals)
  from raw IMDb reviews via vectorized pandas/numpy ops; applied IQR Winsorization
  and Pearson-guided collinearity eradication (|r| > 0.80), reducing feature set by 37%.

• Built production-grade EDA pipeline (IPO architecture): HTML cleaning → statistical
  imputation comparison (Mean/Median/KNN) → outlier detection (Z-Score + IQR) →
  OHE encoding → quality-asserted cleaned_data.csv export.

• Delivered 7-figure EDA artifact suite (missing value matrix, imputation KDE comparison,
  12-panel dashboard, correlation heatmap) with per-visualization insight annotations,
  following DecodeLabs enterprise data engineering standards.
```

---

## Tech Stack

`Python 3.10+` | `pandas` | `numpy` | `matplotlib` | `seaborn` | `scikit-learn` | `scipy`

---

*DecodeLabs Industrial Training Kit — Batch 2026*
