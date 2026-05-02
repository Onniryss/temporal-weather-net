from preprocessing import *
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import logging
import settings
from model import TimeSeriesModel
from loss import *

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def get_attention_map(model, loader):
    """
    Récupère les poids d'attention du modèle pour l'ensemble des données d'un loader.

    Args:
        model (TimeSeriesModel): Le modèle entraîné contenant le mécanisme d'attention.
        loader (DataLoader): Le DataLoader contenant les données à traiter.

    Returns:
        np.ndarray: Matrice des poids d'attention de forme (Total_Samples, Sequence_Length).
    """
    model.eval()
    all_weights = []
    
    with torch.no_grad():
        for X, _ in loader:
            _, weights = model(X)
            all_weights.append(weights.numpy())
            
    return np.vstack(all_weights).squeeze(-1)


def plot_attention(weights, n_samples=10):
    """
    Génère et affiche une heatmap des poids d'attention pour un sous-ensemble d'échantillons.

    Args:
        weights (np.ndarray): Matrice des poids d'attention.
        n_samples (int, optional): Nombre d'échantillons à afficher sur l'axe Y. Defaults to 10.

    Returns:
        None: Affiche la figure matplotlib.
    """
    plt.figure(figsize=(12, 6))
    # Taking a subset of samples to keep the plot readable
    sns.heatmap(weights[:n_samples], annot=False, cmap='viridis')
    plt.title("Attention Weights per Hour (Last 24h)")
    plt.xlabel("Hour Index in Sequence (0 = Oldest, 23 = Most Recent)")
    plt.ylabel("Sample Index")
    plt.show()


def compute_metrics(model, loader, scaler_y):
    model.eval()
    all_preds, all_actuals = [], []
    
    with torch.no_grad():
        for X, Y in loader:
            y_pred, _ = model(X)
            p = y_pred.cpu().numpy()
            a = Y.cpu().numpy()
            
            all_preds.append(scaler_y.inverse_transform(p.reshape(-1, 1)).reshape(p.shape[0], p.shape[1], 1))
            all_actuals.append(scaler_y.inverse_transform(a.reshape(-1, 1)).reshape(a.shape[0], a.shape[1], 1))

    preds_np = np.concatenate(all_preds, axis=0)
    actuals_np = np.concatenate(all_actuals, axis=0)
    
    preds_pt = torch.from_numpy(preds_np).float()
    actuals_pt = torch.from_numpy(actuals_np).float()
    
    metrics = {}
    
    loss_classes = [TrendLearningLoss, RMSELoss, DILATE]
    for loss_fn in loss_classes:
        loss = loss_fn()
        metrics.update({loss_fn.__name__ : loss(preds_pt, actuals_pt).mean().item()})
    
    return metrics


def run_training(df_raw, preprocessor, loss_class):
    """
    Exécute le pipeline complet : prétraitement, entraînement du modèle et évaluation.

    Args:
        X (pd.DataFrame): Dataframe des variables explicatives.
        Y (pd.Series): Série temporelle cible.

    Returns:
        TimeSeriesModel: Le modèle entraîné.
    """
    train_loader, test_loader, shape = preprocessor.fit_train(df_raw, split=0.8)
    n_features = shape[1]
    
    instance_loss = loss_class()
        
    model = TimeSeriesModel(
        loss=instance_loss,
        cnn_input_size=n_features, 
        lstm_hidden_size=settings.LSTM_HIDDEN_SIZE
    )
    logger.info(f"Modèle initialisé avec {n_features} features.")
    
    logger.info("Entrainement du modèle")
    losses = model.train_model(train_loader, test_loader, nb_epoch=settings.NB_EPOCH)
    
    logger.info("Calcul des métriques")
    results = compute_metrics(model, test_loader, preprocessor.scaler_y)
    
    logger.info(f"Entraînement terminé")
    for metric, value in results.items():
        logger.info(f"{metric} : {value:.4f}")
    return model, losses


def plot_prediction_results(history, predictions, y_real, predicted_date=None, save_path=None, interactive=True):
    plt.figure(figsize=(12, 6))

    time_hist = np.arange(-len(history) + 1, 1)
    time_preds = np.arange(1, len(predictions) + 1)

    plt.plot(time_hist, history, label="Historique (Réel)", color="#2ecc71", linewidth=2)
    plt.plot(np.insert(time_preds, 0, 0), np.insert(predictions, 0, history[-1]),
             color="#e74c3c", linestyle="--", label="Prédictions (Cumulées)")

    plt.plot(np.insert(time_preds, 0, 0), np.insert(y_real, 0, history[-1]),
             color="#2e92cc", linewidth=2, label="Réel (Cumulé)")

    plt.axvline(x=0, color='black', linestyle='-', alpha=0.2)
    plt.fill_between(time_hist, history, color="#2ecc71", alpha=0.1)
    plt.fill_between(time_preds, y_real, color="#2e92cc", alpha=0.1)

    title = "Visualisation : Historique vs Prévisions"
    if predicted_date is not None:
        title += f" — {predicted_date}"
    plt.title(title)
    plt.xlabel("Temps relatif (Heures)")
    plt.ylabel("Température (°C)")
    plt.legend()
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path)
        logger.info(f"Graphique sauvegardé : {save_path}")

    if interactive:
        plt.show()


def predict_temperature(model, df_raw, preprocessor, target_date=None):
    model.eval()
    X_seq, Y_seq = preprocessor.transform_predict(df_raw)

    df_clean = preprocessor.clean_data(df_raw)
    seq_len = preprocessor.sequence_length

    if target_date is not None:
        target = pd.Timestamp(target_date)
        # window i prédit les heures démarrant à df_clean.index[i + seq_len]
        pred_starts = df_clean.index[seq_len: seq_len + len(X_seq)]
        matches = np.where(pred_starts.date == target.date())[0]
        if len(matches) == 0:
            logger.warning(f"Aucune séquence trouvée pour le {target_date}, sélection aléatoire.")
            i = np.random.randint(0, len(X_seq))
        else:
            i = int(matches[0])
    else:
        i = np.random.randint(0, len(X_seq))

    predicted_date = df_clean.index[i + seq_len].date()

    start_temp_abs = df_clean['T'].iloc[i]

    last_sequence_norm = X_seq[i:i+1].clone()
    with torch.no_grad():
        y_pred_deltas_norm, _ = model(last_sequence_norm)
        y_pred_deltas_norm = y_pred_deltas_norm.cpu().numpy().reshape(-1, 1)

    preds_deltas = preprocessor.scaler_y.inverse_transform(y_pred_deltas_norm).ravel()
    y_real_deltas = preprocessor.scaler_y.inverse_transform(Y_seq[i].reshape(-1, 1)).ravel()

    history_seq_norm = X_seq[i].cpu().numpy()
    history_seq_real = preprocessor.scaler_x.inverse_transform(history_seq_norm)
    idx_delta = preprocessor.selected_features.index('delta_T')
    history_deltas = history_seq_real[:, idx_delta]

    history_real_abs = start_temp_abs + np.cumsum(history_deltas)

    last_absolute_T = history_real_abs[-1]
    preds_abs = last_absolute_T + np.cumsum(preds_deltas)
    y_real_abs = last_absolute_T + np.cumsum(y_real_deltas)

    return history_real_abs, preds_abs, y_real_abs, predicted_date