# temporal-weather-net

A CNN + Attention + LSTM model that predicts the next 24 hours of temperature from weather time series data (Jena Climate dataset, 2009–2016).

## Architecture

```text
Input → CNN (spatial features) → Attention → LSTM → Linear → 24h prediction
```

The model takes a 24-hour window of weather variables and predicts the temperature delta for the next 24 hours.

## Installation

```bash
pip install -r requirements.txt
```

Make sure the dataset is at `data/jena_climate_2009_2016.csv`.

---

## Option 1 — Automated pipeline (`pipeline.py`)

Run everything in one shot: data loading, preprocessing, training, evaluation, and predictions.

```bash
python pipeline.py
```

What it does, in order:

1. Loads data for years 2010–2014
2. Fits the preprocessor (feature selection + normalization)
3. Trains the model for 36 epochs using `CurriculumLoss`
4. Logs validation metrics (RMSE, MAE, etc.)
5. Saves the model and preprocessor to `models/`
6. Generates 4 prediction plots on 2015–2016 data and saves them to the model folder

Outputs are saved in `models/model_pipeline_<timestamp>/`.

To change the loss function, number of epochs, or training years, edit the constants at the top of [pipeline.py](pipeline.py):

```python
BATCH_SIZE       = 512
NB_EPOCH         = 36
LSTM_HIDDEN_SIZE = 128
LOSS_CLASS       = CurriculumLoss   # change this
TRAIN_YEARS      = list(range(2010, 2015))
```

---

## Option 2 — Interactive CLI (`main.py`)

A step-by-step menu to train, load, predict, and inspect a model.

```bash
python main.py
```

### Menu options

| Option | What it does |
| --- | --- |
| **Load data** | Choose which years to load (2009–2014). Required before training. |
| **Load an existing model** | Pick a saved model from `models/` with an interactive selector. |
| **Start a new training** | Select a loss function, train the model, name and save it. |
| **Predict from the model** | Enter a date (YYYY-MM-DD) or leave blank for a random one. Saves a prediction plot. |
| **Show the attention map** | Displays how the model weighs each hour of the input window. |
| **Quit** | Exit the program. |

> Options that require data or a model are greyed out until the dependency is satisfied.

### Typical workflow

```text
1. Load data        → pick years, e.g. 2009,2010,2011
2. Start training   → pick a loss, wait for training, name the model
3. Predict          → enter a date like 2015-06-14, or leave blank
4. Attention map    → visualize what the model focuses on
```

### Available loss functions

| Loss | Description |
| --- | --- |
| `RMSELoss` | Standard root mean squared error |
| `NRMSELoss` | Normalized RMSE |
| `SDTW` | Soft-DTW (shape-aware) |
| `SDTWDivergence` | Soft-DTW divergence |
| `MAE + SDTW` | Combines MAE and Soft-DTW |
| `TemporallyWeightedLoss` | RMSE with linear temporal decay (penalizes near-future more) |
| `CurriculumLoss` | Adaptive curriculum: starts on easy samples, progressively harder |
| `DILATE` | Penalizes both shape and temporal shift errors |

---

## Outputs

- **Model weights**: `models/model_<name>/model.pt`
- **Preprocessor**: `models/preprocessor.pkl` (reused automatically on next launch)
- **Loss curves**: `models/model_<name>/loss_<timestamp>.png`
- **Prediction plots**: `models/model_<name>/prediction_<date>.png`
