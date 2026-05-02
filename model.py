import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm
from loss import *


class SpatialExtractor(nn.Module):
    """
    Extracteur de features spatiales via un CNN 1D.
    Capture les corrélations entre variables à chaque pas de temps.
    """
    def __init__(
        self, 
        input_size : int, 
        output_size : int, 
        kernel_size : int,
        dropout : float,
        ):
        """
        Initialise le CNN 1D.
        Args:
            input_size (int): Nombre de features en entrée (ex: 9 variables météo/charge).
            output_size (int): Nombre de filtres de sortie (ex: 64).
        """
        super().__init__()
        self.spatial_cnn = nn.Sequential(
            nn.Conv1d(
                in_channels=input_size, 
                out_channels=output_size, 
                kernel_size=kernel_size, 
                padding=kernel_size//2,
                stride=1
            ),
            nn.ReLU(),
            nn.MaxPool1d(
                kernel_size=kernel_size,
                padding=kernel_size//2,
                stride=1,
            ),
            nn.Dropout(p=dropout, inplace=False)
        )


    def forward(self, x : torch.Tensor) -> torch.Tensor:
        """
        Passe avant du CNN spatial.
        Args:
            x (torch.Tensor): Tenseur d'entrée de forme (Batch, T, input_size).
        Returns:
            torch.Tensor: Features extraites de forme (Batch, T, output_size).
        """
        # x: (Batch, 24, 9) -> permute -> (Batch, 9, 24)
        x = x.permute(0, 2, 1)
        features = self.spatial_cnn(x)
        # On remet dans l'ordre pour le LSTM: (Batch, 24, 64)
        return features.permute(0, 2, 1)


class AttentionModel(nn.Module):
    """
    Module d'attention temporelle.
    Pondère chaque pas de temps selon son importance pour la prédiction.
    """
    def __init__(self, hidden_size : int):
        """
        Initialise les couches de projection de l'attention.
        Args:
            hidden_size (int): Dimension des vecteurs cachés du LSTM.
        """
        super().__init__()
        self.w_omega = nn.Linear(hidden_size, hidden_size)
        self.u_omega = nn.Linear(hidden_size, 1, bias=False)
    
    def forward(self, x : torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calcule le vecteur de contexte par attention pondérée sur la séquence.
        Args:
            x (torch.Tensor): Sorties du LSTM de forme (Batch, T, hidden_size).
        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - context_vector (Batch, hidden_size): résumé pondéré de la séquence.
                - alpha_t (Batch, T, 1): poids d'attention par pas de temps.
        """
        # lstm_out shape: (Batch, 24, 128)
        
        # 1. Calcul de et = u * tanh(w * ht + b)
        v = torch.tanh(self.w_omega(x)) 
        e_t = self.u_omega(v) # Shape: (Batch, 24, 1)

        # 2. Calcul de alpha_t via Softmax
        alpha_t = F.softmax(e_t, dim=1) # Shape: (Batch, 24, 1)

        weighted_sequence = x * alpha_t  # Shape: (Batch, 24, 256)
    
        return weighted_sequence, alpha_t


class TimeSeriesModel(nn.Module):
    """
    Modèle de prédiction de séries temporelles : CNN → Attention → LSTM → Linear.
    """
    def __init__(
            self, 
            loss : CustomLoss,
            cnn_input_size : int, 
            lstm_input_size : int = 64, 
            lstm_hidden_size : int = 128,
            bidirectional : bool = False,
            kernel_size : int = 5,
            dropout : float = 0.2,
        ):
        """
        Initialise les trois blocs du modèle.
        Args:
            cnn_input_size (int): Nombre de features brutes en entrée (ex: 9).
            lstm_input_size (int, optional): Taille de sortie du CNN, entrée du LSTM. Defaults to 64.
            lstm_hidden_size (int, optional): Taille de l'état caché du LSTM. Defaults to 128.
            bidirectional (bool, optional): LSTM bidirectionel ou pas. Defaults to False.
        """
        super(TimeSeriesModel, self).__init__()
        self.path = None
        attention_size = 2*lstm_hidden_size if bidirectional else lstm_hidden_size
        
        self.cnn = SpatialExtractor(cnn_input_size, lstm_input_size, kernel_size, dropout)
        self.lstm = nn.LSTM(
            input_size = lstm_input_size,
            hidden_size = lstm_hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=bidirectional
        )
        self.attention = AttentionModel(hidden_size=attention_size)
        self.flatten = nn.Flatten()
        flatten_dim = 24 * attention_size 
        self.prediction = nn.Linear(flatten_dim, 24, bias=True) 
        self.optimizer = AdamW(self.parameters(), lr=1e-3, weight_decay=1e-4)
        self.loss = loss


    def set_path(self, path):
        self.path = path


    def get_path(self):
        return self.path


    def forward(self, x : torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Passe avant du modèle complet.
        Args:
            x (torch.Tensor): Tenseur d'entrée de forme (Batch, T, cnn_input_size).
        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - prédiction (Batch, 24): valeurs prédites pour les 24 prochains pas de temps.
                - attention_weights (Batch, T, 24): poids d'attention pour visualisation.
        """
        x = self.cnn(x)
        
        lstm_out, _ = self.lstm(x)
        
        weighted_sequence, weights = self.attention(lstm_out) 
        
        x_flat = self.flatten(weighted_sequence)        
        out = self.prediction(x_flat)
        
        return out, weights


    def step(self, X, Y) -> float:
        """
        Effectue une itération d'entraînement sur un mini-batch.
        Args:
            loss (nn.Module): Fonction de perte (ex: nn.MSELoss()).
            optimizer (torch.optim.Optimizer): Optimiseur (ex: Adam).
            X (torch.Tensor): Features du batch de forme (Batch, T, n_features).
            Y (torch.Tensor): Cibles du batch de forme (Batch, 24).
        Returns:
            float: Valeur de la perte sur ce batch.
        """
        self.optimizer.zero_grad()
        Y_pred, _ = self.forward(X)
        
        y_pred_seq = Y_pred.unsqueeze(-1)
        y_true_seq = Y.unsqueeze(-1)
        
        l = self.loss(y_pred_seq, y_true_seq).mean()
        l.backward()
        self.optimizer.step()
        
        return l.item()


    def train_model(self, train_loader, test_loader, nb_epoch=50) -> dict[str, list[float]]:
        """
        Entraîne le modèle et évalue à chaque époque.
        Args:
            train_loader (DataLoader): Loader du jeu d'entraînement.
            test_loader (DataLoader): Loader du jeu de test.
            nb_epoch (int, optional): Nombre d'époques. Defaults to 50.
        Returns:
            dict[str, list[float]]: Historique des pertes avec les clés "train" et "test",
                chaque valeur étant une liste de longueur nb_epoch.
        """
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=nb_epoch*2, eta_min=1e-5)

        losses = {
            "train" : [],
            "test" : [],
        }
        
        for epoch in tqdm(range(nb_epoch)):
            self.train()
            losses_train = [self.step(X, Y) for X, Y in train_loader]
            self.scheduler.step()

            with torch.no_grad():
                self.eval()

                losses_test = []
                zone_mses   = []

                for X, Y in test_loader:
                    Y_pred, _ = self.forward(X)
                    y_pred_seq = Y_pred.unsqueeze(-1)
                    y_true_seq = Y.unsqueeze(-1)

                    l = self.loss(y_pred_seq, y_true_seq).mean()
                    losses_test.append(l.item())

                    if isinstance(self.loss, CurriculumLoss):
                        T = y_pred_seq.shape[1]
                        s = self.loss.get_zone_slice(T)
                        zone_mse = ((y_pred_seq[:, s] - y_true_seq[:, s]) ** 2).mean()
                        zone_mses.append(zone_mse.item())

            if isinstance(self.loss, CurriculumLoss) and zone_mses:
                zone_rmse = float(np.sqrt(np.mean(zone_mses)))
                advanced  = self.loss.maybe_advance(zone_rmse)
                if advanced:
                    tqdm.write(
                        f"[Curriculum] époque {epoch+1} — stage {self.loss.stage-1} → {self.loss.stage} "
                        f"(zone RMSE={zone_rmse:.4f})"
                    )

            losses["train"].append(np.mean(losses_train))
            losses["test"].append(np.mean(losses_test))
        
        return losses
