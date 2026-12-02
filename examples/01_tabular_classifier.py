"""
Lesson 1 - Tabular classification.

Predict a category (will a customer churn? yes / no) from a table of
numeric and categorical features.

Key ideas:
  - Encode categoricals, scale numerics - and fit both on TRAIN data only
  - Split first, preprocess second (otherwise you leak test data)
  - Dense stack + Dropout is the right starting point for tabular data

Data is generated in code (seeded) so the script runs offline.
See the LOAD YOUR OWN DATA note at the bottom.
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

SEED = 42
tf.keras.utils.set_random_seed(SEED)


def make_data(n=4000):
    rng = np.random.default_rng(SEED)
    plan = rng.choice(["basic", "pro", "team"], size=n, p=[0.5, 0.3, 0.2])
    tenure_months = rng.integers(1, 61, size=n)
    monthly_sessions = rng.poisson(18, size=n) + (plan == "team") * 10
    support_tickets = rng.poisson(2, size=n)
    price = np.select([plan == "basic", plan == "pro", plan == "team"], [19, 49, 99])
    # Churn risk rises with tickets and price, falls with tenure and usage.
    logit = (-1.6 + 0.45 * support_tickets + 0.012 * price
             - 0.035 * tenure_months - 0.03 * monthly_sessions)
    churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({
        "plan": plan, "tenure_months": tenure_months,
        "monthly_sessions": monthly_sessions,
        "support_tickets": support_tickets, "price": price, "churn": churn,
    })


def main():
    df = make_data()
    X = df.drop(columns=["churn"])
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)

    numeric = ["tenure_months", "monthly_sessions", "support_tickets", "price"]
    categorical = ["plan"]
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    # One Pipeline for preprocessing so train and predict use identical steps.
    prep = Pipeline([("preprocess", preprocess)])
    X_train_p = np.asarray(prep.fit_transform(X_train), dtype="float32")
    X_test_p = np.asarray(prep.transform(X_test), dtype="float32")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train_p.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])

    model.fit(X_train_p, y_train, epochs=20, batch_size=64,
              validation_split=0.15, verbose=2,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=4, restore_best_weights=True)])

    loss, acc, auc = model.evaluate(X_test_p, y_test, verbose=0)
    baseline = max(y_test.mean(), 1 - y_test.mean())
    print(f"\nTest accuracy: {acc:.3f}  AUC: {auc:.3f}")
    print(f"Always-guess-majority baseline: {baseline:.3f}")
    print("The model only counts if it beats that baseline.")


if __name__ == "__main__":
    main()

# LOAD YOUR OWN DATA:
#   df = pd.read_csv("your.csv")
#   Set `numeric` / `categorical` to your columns, `y` to your label column,
#   and keep everything else. Keep the column order identical at predict time.
