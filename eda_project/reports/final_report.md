# Final Report — Advanced EDA & Feature Engineering
**DecodeLabs Project 1 | Batch 2026**

---

## 1. Dataset Summary

| Property | Value |
|----------|-------|
| Source | IMDb Movie Reviews |
| Raw shape | 6 rows × 2 columns |
| Final shape | 6 rows × 8 columns |
| Target | `sentiment_binary` (1=positive, 0=negative) |
| Class balance | 5 positive, 1 negative |

---

## 2. Preprocessing Decisions

### 2.1 Text Cleaning
- Stripped HTML tags (`<br />`, `<b>`, etc.) via regex `<[^>]+>`
- Lowercased entire corpus
- Removed all non-alphanumeric characters
- Normalized whitespace (collapsed multiple spaces)

### 2.2 Missing Value Treatment
- **Result:** 0 missing values in all 8 engineered features
- **Framework applied:** Decision matrix (< 5% dropna / 5–20% statistical / > 20% KNN)
- **Imputation demo:** Injected 1 synthetic NaN into `avg_word_length`, compared Mean/Median/KNN
- **Winner:** Median (right-skewed feature; robust to outliers)

### 2.3 Outlier Detection Results

| Feature | Z-Score # | IQR # | Action |
|---------|-----------|-------|--------|
| review_word_count | 0 | 0 | None |
| unique_word_count | 0 | 0 | None |
| lexical_diversity | 0 | 0 | None |
| positive_word_ratio | 0 | 0 | None |
| negative_word_ratio | 0 | 0 | None |
| avg_word_length | 0 | **1** | Winsorized |
| sentence_count | 0 | 0 | None |
| sentiment_score | 0 | 0 | None |

### 2.4 Outlier Neutralization
- Method: IQR Winsorization (`pandas.clip()` = `numpy.clip()`)
- Applied to: features with skew > 0.8 OR IQR outliers > 0
- Result: `avg_word_length` std reduced from 0.2924 → 0.2774

---

## 3. Feature Engineering

### 3.1 Features Created

| Feature | Formula | Skew | Verdict |
|---------|---------|------|---------|
| `review_word_count` | `len(split())` | 1.33 | right-skewed |
| `unique_word_count` | `len(set(split()))` | 1.26 | right-skewed |
| `lexical_diversity` | unique / total | 0.59 | approx normal |
| `positive_word_ratio` | pos_hits / total | -0.45 | approx normal |
| `negative_word_ratio` | neg_hits / total | 0.87 | approx normal |
| `avg_word_length` | mean(len(word)) | 1.34 | right-skewed |
| `sentence_count` | `split([.!?])` count | 0.73 | approx normal |
| `sentiment_score` | pos_ratio − neg_ratio | 0.25 | approx normal |

### 3.2 Encoding
- `sentiment` → binary `sentiment_binary` (positive=1, negative=0)
- OHE demonstrated on `sentiment` column (2 orthogonal columns output)

---

## 4. Correlation Analysis

### 4.1 Target Correlations (Pearson r with `sentiment_binary`)

| Feature | r | Direction |
|---------|---|-----------|
| negative_word_ratio | -0.585 | ↓ strong negative |
| sentiment_score | +0.499 | ↑ positive |
| unique_word_count | +0.474 | ↑ positive |
| avg_word_length | +0.394 | ↑ positive |
| review_word_count | +0.366 | ↑ positive |
| positive_word_ratio | +0.291 | ↑ positive |
| lexical_diversity | +0.228 | ↑ weak positive |
| sentence_count | +0.035 | ~ negligible |

### 4.2 Multicollinearity Removed

| Pair | r | Dropped | Kept |
|------|---|---------|------|
| unique_word_count ↔ review_word_count | 0.990 | review_word_count | unique_word_count |
| sentence_count ↔ review_word_count | 0.894 | sentence_count | review_word_count |
| sentence_count ↔ unique_word_count | 0.829 | sentence_count | unique_word_count |
| sentence_count ↔ lexical_diversity | 0.892 | sentence_count | lexical_diversity |
| sentiment_score ↔ positive_word_ratio | 0.887 | positive_word_ratio | sentiment_score |

**Dropped:** `review_word_count`, `sentence_count`, `positive_word_ratio` (3 features, 37.5% reduction)

---

## 5. Final Feature Set

| Feature | dtype | Target r |
|---------|-------|---------|
| `unique_word_count` | int64 | +0.474 |
| `lexical_diversity` | float64 | +0.228 |
| `negative_word_ratio` | float64 | -0.585 |
| `avg_word_length` | float64 | +0.394 |
| `sentiment_score` | float64 | +0.499 |

---

## 6. Visualizations Generated

1. **01_missing_values.png** — Bar chart (missingness %) + heatmap pattern matrix
2. **02_imputation_comparison.png** — KDE overlays: Original vs Mean vs Median vs KNN
3. **03_histograms.png** — 8-panel histograms with mean/median lines + skewness
4. **04_boxplots_outliers.png** — Boxplots by sentiment with IQR boundary lines
5. **05_winsorization.png** — Before/After Winsorization boxplots per skewed feature
6. **06_correlation_heatmap.png** — Pearson correlation matrix (lower triangle, annotated)
7. **07_eda_dashboard.png** — 12-panel EDA summary dashboard

---

## 7. Quality Contracts (Assertions)

```python
assert df_final.isnull().sum().sum() == 0      # ✅ No nulls
assert 'sentiment_binary' in df_final.columns  # ✅ Target present
assert len(df_final) > 0                        # ✅ Non-empty
assert df_final['sentiment_binary'].nunique() == 2  # ✅ Binary target intact
```
All 4 assertions: **PASSED**

---

## 8. Key Insights

1. **`negative_word_ratio`** is the strongest single predictor (r = −0.585) — negative reviews use more explicit negative vocabulary.
2. **`sentence_count`** is nearly uncorrelated with sentiment (r = 0.035) and highly collinear with 3 other features — correctly eliminated.
3. **`sentiment_score`** (net ratio) outperforms raw `positive_word_ratio` alone as a signal.
4. **Lexical diversity** is higher in positive reviews — suggesting richer, more expressive writing.
5. **IQR** detected 1 outlier missed by Z-Score — confirming its superiority for right-skewed text features.

---

*Report generated by DecodeLabs EDA Pipeline v1.0.0*
