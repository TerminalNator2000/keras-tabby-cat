# Lesson 3 — Time Series Starts With Windowing

**Build:** `examples/03_time_series_windows.py` — turn a daily demand series into a forecasting dataset.

## The core transformation

A network can't consume a timeline. Windowing converts it to supervised learning:

```
input:  [day 1 ... day 28]   ->   label: day 29
input:  [day 2 ... day 29]   ->   label: day 30
```

Window size is a choice, not a default: it should cover at least one full
seasonal cycle you care about (28 days covers four weekly cycles here).

## Three rules that prevent most beginner disasters

1. **Split by time.** First 70% train, next 15% validation, last 15% test.
   Shuffling before splitting lets the model train on the future and
   "predict" the past — spectacular scores, useless model.
2. **Scale from training data only.** Mean/std come from the train slice,
   then apply to validation and test.
3. **Keep a naive baseline.** Predicting "tomorrow = today" (last value) is
   brutally hard to beat on noisy series. The script prints its MAE first.
   Your model is measured against that, not against zero.

The example uses `tf.data.Dataset.window` — the idiomatic TensorFlow way —
but the concept is identical in NumPy or pandas.

## Run it

```bash
python examples/03_time_series_windows.py
```
