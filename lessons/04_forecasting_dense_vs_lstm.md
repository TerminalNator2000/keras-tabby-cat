# Lesson 4 — Forecasting: Dense Baseline vs LSTM

**Build:** `examples/04_time_series_forecast_lstm.py` — multivariate forecasting (demand + temperature + promotion flag).

## Why start with the dense model?

Flatten a 28-step window into one vector and a dense network often matches
an LSTM — especially on short windows with strong seasonality. It's faster
to train, faster to predict, and easier to debug.

## When the LSTM earns its keep

An LSTM reads the window **as a sequence**, preserving order. It tends to
win when dependencies stretch beyond the window's obvious patterns, or when
the timing of events matters more than their presence. It also costs more
compute and can overfit small datasets quickly.

## The multivariate step

Each timestep now carries several features. Scale **each column separately**
(from training data only) — demand in the hundreds and a 0/1 promo flag
cannot share a scale. The label stays one column: next-step demand.

## The verdict rule taught here

Both models are evaluated on the same held-out test slice, against the
naive baseline. If the LSTM doesn't beat the dense model on *your* data,
ship the dense one. Complexity must earn its place on the test set.

## Run it

```bash
python examples/04_time_series_forecast_lstm.py
```

**Going further:** multi-step forecasting = predict a vector of the next N
values (change the final Dense to `Dense(N)`), or feed predictions back
recursively — and watch the error compound.
