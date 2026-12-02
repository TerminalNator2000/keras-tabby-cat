# Lesson 1 — Tabular Classification

**Build:** `examples/01_tabular_classifier.py` — predict churn (yes/no) from customer rows.

## The shape of the problem

Each row is one example. Numeric columns (tenure, sessions, tickets, price)
and a categorical column (plan) go in; one probability comes out.

## What matters

1. **Split first, preprocess second.** If you fit a scaler or encoder on the
   whole dataset, information from the test rows leaks into training and your
   score is a lie you told yourself.
2. **One preprocessing pipeline.** The example uses scikit-learn's
   `ColumnTransformer` (StandardScaler for numerics, OneHotEncoder for
   categoricals) wrapped in a `Pipeline`. Whatever transforms training data
   must transform new data identically — a pipeline guarantees that.
3. **The architecture is boring on purpose.** Dense(64) → Dropout → Dense(32)
   → Dense(1, sigmoid). For tabular data, boring works. Gradient-boosted
   trees are also a strong tabular baseline — a neural net should have to
   justify itself against them, and against always guessing the majority class.
4. **Accuracy is not enough.** With imbalanced labels, also read AUC. The
   script prints the majority-class baseline next to the model score.

## Run it

```bash
python examples/01_tabular_classifier.py
```

## Swap in your data

Load your CSV, name your numeric/categorical columns, point `y` at your
label. Keep the split → fit-on-train-only order exactly as written.
