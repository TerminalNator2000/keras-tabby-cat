# Lesson 2 — Tabular Regression & Scaling

**Build:** `examples/02_tabular_regression.py` — predict a house-price-style number.

## Regression is classification's sibling

Same dense stack, two changes: the output layer is a single **linear** unit
(no activation — the answer can be any number), and the loss is MSE with
**MAE reported in real units**.

## Scaling, twice

- **Scale the features** (StandardScaler, fit on train only) so a column in
  the thousands doesn't drown a column in single digits.
- **Scale the target for training** (subtract train mean, divide by train
  std), train, then invert the transform on predictions. Networks optimize
  far better near zero.

## The baseline rule

The script fits a Ridge regression first and prints its MAE. The neural net
only earns its complexity if it beats that number on the test set. Report
MAE in dollars (or your unit) — "loss decreased" means nothing to anyone
who has to use the prediction.

## Run it

```bash
python examples/02_tabular_regression.py
```
