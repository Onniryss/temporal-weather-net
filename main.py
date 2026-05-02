from preprocessing import *
from utils import *
import questionary
import os
import logging
from datetime import datetime
import pickle
from torch.utils.data import DataLoader, TensorDataset
import torch
from loss import *

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


custom_style = questionary.Style([
    ('disabled', 'fg:#666666 italic')
])


def save_preprocessor(preprocessor):
    with open("models/preprocessor.pkl", "wb+") as file:
        pickle.dump(preprocessor, file)


def load_preprocessor():
    if os.path.exists("models/preprocessor.pkl"):
        with open("models/preprocessor.pkl", "rb") as file:
            return pickle.load(file)
    else:
        return WeatherPreprocessor()


def save_model(model, name = "unnamed"):
    """
    Sauvegarde les poids du modèle sur le disque.

    Args:
        model (TimeSeriesModel): Le modèle à sauvegarder.

    Returns:
        None
    """
    save_dir = f"models/model_{name}"
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "model.pt")
    
    model.set_path(save_dir)
    
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": {
            "loss":             model.loss,
            "cnn_input_size":   model.cnn.spatial_cnn[0].in_channels,
            "lstm_input_size":  model.lstm.input_size,
            "lstm_hidden_size": model.lstm.hidden_size,
        }
    }, path)
    
    logger.info(f"Modèle sauvegardé : {path}")


def load_model(path : str = None):
    """
    Charge un modèle pré-entraîné à partir d'un chemin spécifié.

    Args:
        path (str): Chemin vers le fichier du modèle sauvegardé.

    Returns:
        TimeSeriesModel: Le modèle chargé et prêt pour l'inférence.
    """
    if path is None:
        saved = sorted([
            os.path.join(dirpath, filename)
            for dirpath, _, filenames in os.walk('models')
            for filename in filenames
            if filename.endswith('.pt')
        ])
        
        if len(saved)==0:
            logger.error("Aucun modèle trouvé dans models/.")
            return None
            
        filename = questionary.select(
            "Choisir un modèle à charger :",
            choices=[
                path.split("/")[-2] 
                for path in saved
            ]
        ).ask()
        
        if filename is None:
            return None
    
    path = os.path.join("models", filename, "model.pt")
    
    checkpoint = torch.load(path, weights_only=False)
    cfg = checkpoint["model_config"]
    
    model = TimeSeriesModel(
        loss=cfg["loss"],
        cnn_input_size=cfg["cnn_input_size"],
        lstm_input_size=cfg["lstm_input_size"],
        lstm_hidden_size=cfg["lstm_hidden_size"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.set_path(path)
    model.eval()
    
    logger.info(f"Modèle chargé : {path}")
    return model


def query_data():
    data_temp = None
    years_str = questionary.text(
        "Quelles années charger ? (entre 2009 et 2014, séparées par des virgules)", 
        default="2009,2010", 
        style=custom_style
    ).ask()
    years_list = []
    for year in years_str.split(','):
        year_int = int(year.strip())
        if year_int <= 2014 and year_int >= 2009:
            years_list.append(year_int)
    
    if len(years_list) > 0:
        data_temp = get_data("data/jena_climate_2009_2016.csv", years_list)
        logger.info(f"{len(data_temp)} lignes chargées.")
    return data_temp


def query_attention(model, data):
    if data is None:
        data = get_data("data/jena_climate_2009_2016.csv", [2015, 2016])
    
    X_tensor, Y_tensor = preprocessor.transform_predict(data)
    
    loader = DataLoader(TensorDataset(X_tensor, Y_tensor), batch_size=32, shuffle=False)
    
    weights = get_attention_map(model, loader)
    
    plot_attention(weights, n_samples=15)


def query_train():
    loss_class = questionary.select(
        "Choix de la loss",
        choices=[
            questionary.Choice("RMSELoss", value=RMSELoss),
            questionary.Choice("NRMSELoss", value=NRMSELoss),
            questionary.Choice("SDTWDivergence", value=SDTWDivergence),
            questionary.Choice("SDTW", value=SDTW),
            questionary.Choice("MAE + SDTW", value=DTWMAE),
            questionary.Choice("RMSE pondérée temporellement (↓ linéaire)", value=TemporallyWeightedLoss),
            questionary.Choice("Curriculum adaptatif (seuil + fallback)", value=CurriculumLoss),
            questionary.Choice("DILATE (forme + temporel)", value=DILATE)
        ],
        style=custom_style,
    ).ask()
    
    model, losses = run_training(data, preprocessor, loss_class)
    timestamp = datetime.now().strftime("%d-%m-%Y_%H:%M")
    name = questionary.text(
        "Nom du modèle", 
        default=timestamp, 
        style=custom_style
    ).ask()
    
    if name:
        save_model(model, name)
    else:
        save_model(model)
        
    fig = plt.figure()
    plt.plot(losses["train"], label="train")
    plt.plot(losses["test"], label="test")
    plt.legend()
    fig.savefig(os.path.join(model.path, f"loss_{timestamp}.png"))
    
    save_preprocessor(preprocessor)
    return model


if __name__ == "__main__":
    preprocessor = load_preprocessor()
    data = None
    model = None
    
    while True:
        os.system('cls' if os.name == 'nt' else 'clear')
                
        action = questionary.select(
            "--- MENU PRINCIPAL ---",
            choices=[
                questionary.Choice("Charger les données", value="data"),
                questionary.Choice("Charger un modèle existant", value="load"),
                questionary.Choice("Lancer un nouvel apprentissage", value="train", disabled=data is None),
                questionary.Choice("Prédire des données à partir du modèle", value="predict", disabled=model is None),
                questionary.Choice("Afficher la carte d'attention", value="attention", disabled=model is None),
                questionary.Separator(),
                questionary.Choice("Quitter", value="quit"),         
            ],
            style=custom_style
        ).ask()

        if action == "data":
            data = query_data()
                
        elif action == "train":
            model = query_train()
        
        elif action == "load":
            model = load_model()
            if model:
                logger.info("Modèle prêt à l'emploi.")
        
        elif action == "predict":

            # utilisation des données de 2015-2016 qui ne sont pas dans les dataset d'entrainement/test (pour validation)
            logger.info("Chargement des données (2015,2016)")
            data = get_data("data/jena_climate_2009_2016.csv", [2015, 2016])
            logger.info(f"{len(data)} lignes chargées.")

            date_str = questionary.text(
                "Jour à prédire (YYYY-MM-DD, laisser vide pour aléatoire) :",
                default="",
                style=custom_style,
            ).ask()
            target_date = date_str.strip() if date_str and date_str.strip() else None

            history, preds, y_real, predicted_date = predict_temperature(model, data, preprocessor, target_date)

            save_dir = model.get_path() or "predictions"
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"prediction_{predicted_date}.png")

            plot_prediction_results(history, preds, y_real, predicted_date=predicted_date, save_path=save_path)
        
        elif action == "attention":
            query_attention(model, data)
                    
        elif action == "quit":
            break
        
        questionary.text("Appuyez sur entrée pour revenir au menu", style=custom_style).ask()
