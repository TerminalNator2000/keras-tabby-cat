# Lesson 6 — Save, Load, Predict on New Data

**Build:** `examples/05_save_load_and_predict.py` — train, save, reload fresh, forecast.

## The trap

`model.save()` saves the network. It does **not** save your scaler, your
encoder, your column order, or your window size. Reload the model alone and
feed it unscaled data, and it will confidently return garbage — no error,
just wrong numbers.

## The rule

> Model file + preprocessing stats travel together, always.

The example saves `model.keras` alongside a small `scaler.pkl` holding the
training mean, std, and window size, then reloads both and forecasts the
next day from the most recent window.

## Production checklist

- Save in the native `.keras` format.
- Version the saved folder (`saved_forecaster/v1/`, `v2/`…) — never overwrite
  the model that's currently serving.
- Log the exact preprocessing (columns, order, scaler stats, window) with
  the model artifact.
- After loading, run one known input and confirm the output matches the
  pre-save prediction before you trust the reload.

## Run it

```bash
python examples/05_save_load_and_predict.py
```
