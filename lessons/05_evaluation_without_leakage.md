# Lesson 5 — Evaluation Without Fooling Yourself

No new code — this lesson is the checklist behind every example in the repo.

## Leakage: the silent score-inflator

Leakage is any path by which information from evaluation data influences
training. The greatest hits:

- Fitting a scaler, encoder, or imputer on the full dataset before splitting
- Randomly splitting a time series
- Building features that use future values (a "trailing" average computed wrong)
- Selecting features or tuning hyperparameters against the test set
- Duplicated or near-duplicated rows straddling the split

## The honest evaluation protocol

1. Split first. For time series, split by time.
2. Fit **all** preprocessing on training data only.
3. Tune against **validation** data.
4. Touch the **test** set once, at the end, and report what you get —
   including when it's worse than you hoped.
5. Always print a dumb baseline beside the model: majority class, mean,
   Ridge regression, or last-value forecast. A model that can't beat dumb
   is not a model yet.

## Reading the training curves

- Train loss falls, validation loss rises → **overfitting**. Add Dropout,
  get more data, stop earlier (`EarlyStopping` is in every example).
- Both stall high → **underfitting** or bad scaling. Check scaling first;
  it's the cause more often than architecture is.
- Validation wildly better than test → suspect leakage in validation, or a
  test period that genuinely differs (concept drift — real in time series).

## A note on seeds

Every example sets a seed. Your numbers will still vary slightly across
hardware and TensorFlow versions. Report ranges and conditions, not a
single heroic decimal.
