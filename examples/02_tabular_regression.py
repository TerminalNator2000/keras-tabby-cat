"""
Lesson 2 - Tabular regression (predict a number) and why scaling matters.

Predicts a continuous target. Shows:
  - Scaling X *and* understanding the target scale
  - MAE as an interpretable metric ("on average we're off by about $X")
  - A linear-model baseline the neural net has to beat
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
tf.keras.utils.set_random_seed(SEED)


def make_data(n=3000):
    rng = np.random.default_rng(SEED)
    sqft = rng.normal(1600, 450, n).clip(500, 4000)
    bedrooms = rng.integers(1, 6, n)
    age_years = rng.integers(0, 80, n)
    distance_mi = rng.gamma(2.0, 3.0, n)
    price = (85000 + 145 * sqft + 9000 * bedrooms
             - 650 * age_years - 4200 * distance_mi
             + rng.normal(0, 18000, n))
    return pd.DataFrame({"sqft": sqft, "bedrooms": bedrooms,
                         "age_years": age_years, "distance_mi": distance_mi,
                         "price": price})


def main():
    df = make_data()
    X = df.drop(columns=["price"]).to_numpy(dtype="float32")
    y = df["price"].to_numpy(dtype="float32")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED)

    x_scaler = StandardScaler().fit(X_train)          # fit on TRAIN only
    y_mean, y_std = y_train.mean(), y_train.std()
    X_train_s = x_scaler.transform(X_train)
    X_test_s = x_scaler.transform(X_test)
    y_train_s = (y_train - y_mean) / y_std            # scale target for training

    baseline = Ridge().fit(X_train_s, y_train)
    base_mae = mean_absolute_error(y_test, baseline.predict(X_test_s))
    print(f"Linear (Ridge) baseline MAE: ${base_mae:,.0f}")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.1),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(1),                     # linear output = a number
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.003),
                  loss="mse", metrics=["mae"])
    model.fit(X_train_s, y_train_s, epochs=60, batch_size=64,
              validation_split=0.15, verbose=2,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=8, restore_best_weights=True)])

    pred = (model.predict(X_test_s, verbose=0).flatten() * y_std) + y_mean
    mae = mean_absolute_error(y_test, pred)
    print(f"Neural net MAE: ${mae:,.0f}")
    print("Report MAE in real units - 'loss went down' tells a stakeholder nothing.")


if __name__ == "__main__":
    main()
