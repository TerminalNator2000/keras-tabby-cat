"""
Lesson 6 - Save, load, and predict on new data.

The part tutorials skip: a model is useless if you cannot reload it WITH
its preprocessing. Save both - the Keras model and the fitted scaler -
or your predictions on new data will be quietly wrong.

Trains the Lesson 3 forecaster quickly, saves it, reloads it in a fresh
object, and predicts the next day from the most recent window.
"""
import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf

SEED = 42
tf.keras.utils.set_random_seed(SEED)
WINDOW = 28
OUT = Path(__file__).parent / "saved_forecaster"


def make_series(n=1200):
    t = np.arange(n)
    return (100 + 0.02 * t + 12 * np.sin(2 * np.pi * t / 7)
            + np.random.default_rng(SEED).normal(0, 4, n)).astype("float32")


def windows(series, window=WINDOW):
    X = np.array([series[i:i + window] for i in range(len(series) - window)])
    y = np.array([series[i + window] for i in range(len(series) - window)])
    return X.astype("float32"), y.astype("float32")


def main():
    series = make_series()
    train = series[:900]
    mean, std = float(train.mean()), float(train.std())
    X, y = windows((train - mean) / std)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(WINDOW,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=10, batch_size=32, verbose=2)

    OUT.mkdir(exist_ok=True)
    model.save(OUT / "model.keras")
    with open(OUT / "scaler.pkl", "wb") as f:
        pickle.dump({"mean": mean, "std": std, "window": WINDOW}, f)
    print(f"Saved model + scaler to {OUT}")

    # --- Later / in another process: load and predict ---
    loaded = tf.keras.models.load_model(OUT / "model.keras")
    with open(OUT / "scaler.pkl", "rb") as f:
        s = pickle.load(f)
    recent = series[-s["window"]:]
    x_new = ((recent - s["mean"]) / s["std"]).reshape(1, -1).astype("float32")
    forecast = float(loaded.predict(x_new, verbose=0)[0, 0] * s["std"] + s["mean"])
    print(f"Most recent value: {recent[-1]:.2f}")
    print(f"Forecast for next day: {forecast:.2f}")
    print("Rule: model file + preprocessing stats travel together, always.")


if __name__ == "__main__":
    main()
