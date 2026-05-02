import os
import pickle
import logging
from datetime import datetime

import matplotlib
matplotlib.use("Agg")

import torch
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import WeatherPreprocessor, get_data
from model import TimeSeriesModel
from loss import *
from utils import compute_metrics, predict_temperature, plot_prediction_results

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ── Hyperparamètres ──────────────────────────────────────────────────────
BATCH_SIZE       = 512
NB_EPOCH         = 36
LSTM_HIDDEN_SIZE = 128
LOSS_CLASS       = CurriculumLoss

TRAIN_YEARS   = list(range(2010, 2015))
PREDICT_YEARS = [2015, 2016]
N_PRED_DAYS   = 4

TIMESTAMP  = datetime.now().strftime("%d-%m-%Y_%H-%M")
OUTPUT_DIR = os.path.join("models", f"model_pipeline_{TIMESTAMP}")


# ── 1. Chargement des données ────────────────────────────────────────────
logger.info("Chargement des données %s", TRAIN_YEARS)
data = get_data("data/jena_climate_2009_2016.csv", TRAIN_YEARS)
logger.info("%d lignes chargées.", len(data))


# ── 2. Préprocesseur ─────────────────────────────────────────────────────
logger.info("Création et ajustement du préprocesseur")
preprocessor = WeatherPreprocessor()
train_loader, test_loader, shape = preprocessor.fit_train(data, split=0.8)
logger.info("Features sélectionnées (%d) : %s", shape[1], preprocessor.selected_features)


# ── 3. Entraînement ──────────────────────────────────────────────────────
logger.info("Entraînement — loss=%s, epochs=%d", LOSS_CLASS.__name__, NB_EPOCH)
model = TimeSeriesModel(
    loss=LOSS_CLASS(),
    cnn_input_size=shape[1],
    lstm_hidden_size=LSTM_HIDDEN_SIZE,
)
losses = model.train_model(train_loader, test_loader, nb_epoch=NB_EPOCH)


# ── 4. Validation ────────────────────────────────────────────────────────
logger.info("Métriques de validation")
metrics = compute_metrics(model, test_loader, preprocessor.scaler_y)
for name, val in metrics.items():
    logger.info("  %s : %.4f", name, float(val))


# ── Sauvegarde ───────────────────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)
model.set_path(OUTPUT_DIR)

torch.save({
    "model_state_dict": model.state_dict(),
    "model_config": {
        "loss":             model.loss,
        "cnn_input_size":   model.cnn.spatial_cnn[0].in_channels,
        "lstm_input_size":  model.lstm.input_size,
        "lstm_hidden_size": model.lstm.hidden_size,
    }
}, os.path.join(OUTPUT_DIR, "model.pt"))
logger.info("Modèle sauvegardé : %s/model.pt", OUTPUT_DIR)

with open("models/preprocessor.pkl", "wb") as f:
    pickle.dump(preprocessor, f)
logger.info("Préprocesseur sauvegardé : models/preprocessor.pkl")

fig = plt.figure()
plt.plot(losses["train"], label="train")
plt.plot(losses["test"], label="test")
plt.legend()
fig.savefig(os.path.join(OUTPUT_DIR, f"loss_{TIMESTAMP}.png"))
plt.close()


# ── 5. Prédictions sur 2015-2016 ─────────────────────────────────────────
logger.info("Prédictions sur %s (%d jours)", PREDICT_YEARS, N_PRED_DAYS)
data_predict = get_data("data/jena_climate_2009_2016.csv", PREDICT_YEARS)
logger.info("%d lignes chargées.", len(data_predict))

timestamps = pd.to_datetime(data_predict["Date Time"], dayfirst=True)
selected_dates = pd.date_range(
    timestamps.min().normalize() + pd.Timedelta(days=2),
    timestamps.max().normalize() - pd.Timedelta(days=2),
    periods=N_PRED_DAYS,
)

n_saved = 0
for target_date in selected_dates:
    date_str = target_date.strftime("%Y-%m-%d")
    try:
        history, preds, y_real, predicted_date = predict_temperature(
            model, data_predict, preprocessor, date_str
        )
        save_path = os.path.join(OUTPUT_DIR, f"prediction_{predicted_date}.png")
        plot_prediction_results(history, preds, y_real, predicted_date=str(predicted_date), save_path=save_path, interactive=False)
        n_saved += 1
        logger.info("  Sauvegardé : %s", save_path)
    except Exception as e:
        logger.warning("  Échec pour %s : %s", date_str, e)

logger.info("%d prédictions sauvegardées dans : %s", n_saved, OUTPUT_DIR)
