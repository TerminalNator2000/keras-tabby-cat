"""
Lesson 3 - Time series starts with windowing.

A neural network cannot eat a timeline. You turn a series into supervised
examples: the last N values are the input, the next value is the label.
That transformation - windowing - is the whole lesson.

Also shown: split BY TIME (first 70% train, next 15% validation, last 15%
test). Never shuffle a time series before splitting: that leaks the future.
"""
import numpy as np
import tensorflow as tf

SEED = 42
tf.keras.utils.set_random_seed(SEED)


def make_series(n=2000):
    """Daily demand: trend + weekly + yearly seasonality + noise."""
    t = np.arange(n)
    series = (100 + 0.02 * t
              + 12 * np.sin(2 * np.pi * t / 7)
              + 25 * np.sin(2 * np.pi * t / 365)
              + np.random.default_rng(SEED).normal(0, 4, n))
    return series.astype("float32")


def window_dataset(series, window=28, horizon=1, batch=32, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices(series)
    ds = ds.window(window + horizon, shift=1, drop_remainder=True)
    ds = ds.flat_map(lambda w: w.batch(window + horizon))
    if shuffle:
        ds = ds.shuffle(1000, seed=SEED)
    return ds.map(lambda w: (w[:-horizon], w[-horizon:])).batch(batch).prefetch(1)


def main():
    series = make_series()
    n = len(series)
    train, val, test = series[:int(n * .7)], series[int(n * .7):int(n * .85)], series[int(n * .85):]
    mean, std = train.mean(), train.std()             # scale from TRAIN only
    train_s, val_s, test_s = tuple((s - mean) / std for s in (train, val, test))

    window = 28
    train_ds = window_dataset(train_s, window)
    val_ds = window_dataset(val_s, window, shuffle=False)

    for x, y in train_ds.take(1):
        print(f"One example -> input shape {tuple(x.shape)} (batch, {window} past days), "
              f"label shape {tuple(y.shape)} (next day)")

    # The dumb baseline every forecaster must beat: predict = last value.
    last_value_pred = test_s[window-1:-1]
    actual = test_s[window:]
    naive_mae = np.mean(np.abs(actual - last_value_pred)) * std
    print(f"Naive last-value baseline MAE (original units): {naive_mae:.2f}")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(window,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    model.fit(train_ds, validation_data=val_ds, epochs=15, verbose=2,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=3, restore_best_weights=True)])

    test_ds = window_dataset(test_s, window, shuffle=False)
    mae_scaled = model.evaluate(test_ds, verbose=0)[1]
    print(f"Windowed Dense model MAE (original units): {mae_scaled * std:.2f}")
    print("Compare against the naive baseline above - not against zero.")


if __name__ == "__main__":
    main()
