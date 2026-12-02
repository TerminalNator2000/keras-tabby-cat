# keras-tabby-cat 🐈
## Building Neural Networks with TensorFlow — Tabular & Time-Series Prediction

A hands-on, code-first tutorial for building predictors on the two kinds of
data most real projects actually have: **rows in a table** and **values over
time**.

Every lesson pairs a short explanation with a complete, runnable script.
No fragments, no "exercise for the reader" gaps — each example runs end to end.

### What you will build

1. A **tabular classifier** — predict a category from mixed numeric/categorical rows
2. A **tabular regression model** — predict a continuous number, with proper scaling
3. A **windowed time-series dataset** — the step most beginners get wrong
4. A **forecasting model** — dense baseline first, then an LSTM, compared honestly
5. A **saved, reloadable predictor** — train once, load anywhere, predict on new rows

## Who this is for

- Python developers with tabular or time-series data and a prediction to make
- Analysts moving from spreadsheets / linear models to neural networks
- Anyone who tried an image tutorial and thought: *but my data is a CSV*

Prerequisites: Python 3.10+, basic Python. No prior ML assumed.

## Quick start

```bash
git clone <this-repo-url>
cd keras-tabby-cat
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python examples/01_tabular_classifier.py
python examples/03_time_series_windows.py
python examples/04_time_series_forecast_lstm.py
```

All examples generate their data in code (seeded, reproducible) so they run
offline with no downloads — then Lesson notes show exactly where to swap in
your own CSV.

## Lessons

| # | Lesson | Example |
|---|--------|---------|
| 1 | [Tabular Classification](lessons/01_tabular_classification.md) | `examples/01_tabular_classifier.py` |
| 2 | [Tabular Regression & Scaling](lessons/02_tabular_regression_and_scaling.md) | `examples/02_tabular_regression.py` |
| 3 | [Time Series Starts With Windowing](lessons/03_time_series_windowing.md) | `examples/03_time_series_windows.py` |
| 4 | [Forecasting: Dense Baseline vs LSTM](lessons/04_forecasting_dense_vs_lstm.md) | `examples/04_time_series_forecast_lstm.py` |
| 5 | [Evaluation Without Fooling Yourself](lessons/05_evaluation_without_leakage.md) | all examples |
| 6 | [Save, Load, Predict on New Data](lessons/06_save_load_predict.md) | `examples/05_save_load_and_predict.py` |

## The rules this tutorial teaches by example

1. **Split by time for time series, never randomly.** Random splits leak the future into training.
2. **Fit scalers on training data only.** A scaler fit on all data is leakage too.
3. **Beat a dumb baseline first.** Last-value and mean forecasts are the bar a neural net must clear.
4. **Normalize inputs, understand your target.** Networks train poorly on raw, mismatched scales.
5. **Evaluate on data the model has never seen** — and say so plainly when reporting numbers.

## Choosing a model

| Problem | Start with |
|---------|-----------|
| Tabular → category | `Dense` stack + `Dropout`, softmax output |
| Tabular → number | `Dense` stack, linear output, MSE/MAE loss |
| Time series, short window | Flattened window + `Dense` (strong, fast baseline) |
| Time series, long dependencies | `LSTM` (or `Conv1D` for speed) |
| Multivariate series | Window all features together; scale each feature separately |

## Repository layout

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── lessons/      <- written tutorial, one file per lesson
└── examples/     <- complete runnable scripts
    ├── 01_tabular_classifier.py
    ├── 02_tabular_regression.py
    ├── 03_time_series_windows.py
    ├── 04_time_series_forecast_lstm.py
    └── 05_save_load_and_predict.py
```

## Using your own data

Each script has a clearly marked `LOAD YOUR OWN DATA` section. In short:
load your CSV with pandas, keep the same column order at prediction time,
fit any scaler on training rows only, and for time series sort by time
*before* you window or split.

## License

MIT — see [LICENSE](LICENSE).

## Contributing

Issues and pull requests welcome. If an example breaks on a newer TensorFlow
version, open an issue with the version and full error — that is the most
valuable contribution there is.
