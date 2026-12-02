"""
Lesson 4 - Forecasting: dense baseline vs LSTM, compared honestly.

Same windowed data as Lesson 3, two models:
  A) Dense on a flattened window - fast, strong, embarrassingly hard to beat
     on short windows
  B) LSTM on the sequence - can use order and longer dependencies, costs more

Multivariate version: add extra columns to `make_frame()` and window them
together; scale each column from training data only.
"""
import numpy as np
import pandas as pd
import tensorflow as tf

SEED = 42
tf.keras.utils.set_random_seed(SEED)
WINDOW = 28


def make_frame(n=2500):
    rng = np.random.default_rng(SEED)
    t = np.arange(n)
    demand = (100 + 0.02 * t + 12 * np.sin(2 * np.pi * t / 7)
              + 25 * np.sin(2 * np.pi * t / 365) + rng.normal(0, 4, n))
    temp = 65 + 18 * np.sin(2 * np.pi * t / 365 - 1.2) + rng.normal(0, 3, n)
    promo = (rng.random(n) < 0.08).astype(float)
    demand = demand + promo * 15 + (temp - 65) * 0.3
    return pd.DataFrame({"demand": demand, "temp": temp, "promo": promo})


def to_windows(arr, window=WINDOW):
    X, y = [], []
    for i in range(len(arr) - window):
        X.append(arr[i:i + window])
        y.append(arr[i + window, 0])                  # predict demand only
    return np.array(X, dtype="float32"), np.array(y, dtype="float32")


def evaluate(model, X, y, y_std):
    pred = model.predict(X, verbose=0).flatten()
    return float(np.mean(np.abs(pred - y)) * y_std)


def main():
    df = make_frame()
    n = len(df)
    train_df, val_df, test_df = df[:int(n * .7)], df[int(n * .7):int(n * .85)], df[int(n * .85):]
    mean, std = train_df.mean(), train_df.std()       # per-column, TRAIN only
    scale = lambda d: ((d - mean) / std).to_numpy(dtype="float32")
    Xtr, ytr = to_windows(scale(train_df))
    Xva, yva = to_windows(scale(val_df))
    Xte, yte = to_windows(scale(test_df))
    y_std = float(std["demand"])

    naive = np.mean(np.abs(yte - Xte[:, -1, 0])) * y_std
    print(f"Naive last-value baseline MAE: {naive:.2f}")

    # A) Dense baseline - flatten (window, features) -> one vector
    dense = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(WINDOW, Xtr.shape[2])),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    dense.compile(optimizer="adam", loss="mse", metrics=["mae"])
    dense.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=20, batch_size=64,
              verbose=2, callbacks=[tf.keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=4, restore_best_weights=True)])
    print(f"Dense baseline MAE: {evaluate(dense, Xte, yte, y_std):.2f}")

    # B) LSTM - input stays a sequence: (window, features)
    lstm = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(WINDOW, Xtr.shape[2])),
        tf.keras.layers.LSTM(48),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    lstm.compile(optimizer="adam", loss="mse", metrics=["mae"])
    lstm.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=20, batch_size=64,
             verbose=2, callbacks=[tf.keras.callbacks.EarlyStopping(
                 monitor="val_loss", patience=4, restore_best_weights=True)])
    print(f"LSTM MAE: {evaluate(lstm, Xte, yte, y_std):.2f}")
    print("\nIf the LSTM does not beat the dense baseline on YOUR data, ship the dense one.")
    print("Complexity has to earn its place on the test set, not in the pitch.")


if __name__ == "__main__":
    main()
