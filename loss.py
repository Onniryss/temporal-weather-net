import torch
import torch.nn as nn
import numpy as np
from pysdtw import SoftDTW


class CustomLoss(nn.Module):
    def set_progress(self, epoch: int, total_epochs: int):
        pass


class RMSELoss(CustomLoss):
    def __init__(self, eps=1e-6):
        super(RMSELoss, self).__init__()
        self.eps = eps
        self.mse = nn.MSELoss()

    def forward(self, prediction, target):
        return torch.sqrt(self.mse(prediction, target) + self.eps)


class NRMSELoss(CustomLoss):
    def __init__(self, eps=1e-6):
        super(NRMSELoss, self).__init__()
        self.eps = eps
        self.rmse = RMSELoss(eps)

    def forward(self, prediction, target):
        if isinstance(target, np.ndarray):
            target_tensor = torch.from_numpy(target)
        else:
            target_tensor = target
            
        std = torch.std(target_tensor) + self.eps
        return self.rmse(prediction, target) / std


def _soft_min(a, b, c, gamma):
    stacked = torch.stack([-a / gamma, -b / gamma, -c / gamma], dim=-1)
    return -gamma * torch.logsumexp(stacked, dim=-1)


def _soft_dtw_on_D(D, gamma):
    """Soft-DTW forward pass on pre-computed (batch, T, T) cost matrix.
    Uses a list-of-tensors DP table so autograd can track gradients through D.
    """
    batch, T, _ = D.shape
    INF = D.new_full((batch,), 1e9)

    R = [[INF.clone() for _ in range(T + 1)] for _ in range(T + 1)]
    R[0][0] = D.new_zeros(batch)

    for i in range(1, T + 1):
        for j in range(1, T + 1):
            R[i][j] = D[:, i - 1, j - 1] + _soft_min(
                R[i - 1][j - 1], R[i - 1][j], R[i][j - 1], gamma
            )
    return R[T][T]


class DILATE(CustomLoss):
    """DILATE loss (Guen & Thome, NeurIPS 2019).

    L = alpha * L_shape + (1 - alpha) * L_temporal
    where L_shape = soft-DTW(pred, target)
    and   L_temporal = <A, Omega>, A being the soft alignment path and
    Omega_ij = (i - j)^2 the temporal distortion penalty.
    """
    def __init__(self, gamma=0.5, alpha=0.5):
        super(DILATE, self).__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, prediction, target):
        # prediction, target: (batch, T, features)
        T = prediction.shape[1]
        device = prediction.device

        # Pairwise squared L2 distances: (batch, T, T)
        pred_e = prediction.unsqueeze(2)   # (batch, T, 1, F)
        tgt_e  = target.unsqueeze(1)       # (batch, 1, T, F)
        D = ((pred_e - tgt_e) ** 2).sum(-1)

        # Shape loss
        sdtw_vals = _soft_dtw_on_D(D, self.gamma)   # (batch,)
        loss_shape = sdtw_vals.mean()

        # Soft alignment matrix A = d(sum SDTW) / dD
        if D.requires_grad:
            # Training: keep grad graph so loss_temporal backprops to prediction
            A, = torch.autograd.grad(
                sdtw_vals.sum(), D,
                create_graph=True,
                retain_graph=True,
            )
        else:
            # Evaluation: no grad needed, recompute on a detached leaf
            with torch.enable_grad():
                D_leaf = D.detach().requires_grad_(True)
                sdtw_tmp = _soft_dtw_on_D(D_leaf, self.gamma)
                A, = torch.autograd.grad(sdtw_tmp.sum(), D_leaf)

        # Temporal penalty matrix Omega_ij = (i - j)^2
        idx = torch.arange(T, dtype=prediction.dtype, device=device)
        Omega = (idx.unsqueeze(0) - idx.unsqueeze(1)) ** 2

        loss_temporal = (A * Omega.unsqueeze(0)).sum(dim=(1, 2)).mean()

        return self.alpha * loss_shape + (1 - self.alpha) * loss_temporal


class SDTWDivergence(CustomLoss):
    def __init__(self, gamma=0.5):
        super(SDTWDivergence, self).__init__()
        self.gamma = gamma
        self.sdtw = SoftDTW(gamma=self.gamma, use_cuda=False)
    
    def forward(self, prediction, target):
        # prediction and target are (batch, 24, 1)
        # SoftDTW expects (batch, seq_len, features)
        dtw_xx = self.sdtw(target, target)
        dtw_xy = self.sdtw(target, prediction)
        dtw_yy = self.sdtw(prediction, prediction)
        
        return dtw_xy - 0.5 * (dtw_xx + dtw_yy)


class SDTW(CustomLoss):
    def __init__(self, gamma=0.5):
        super(SDTW, self).__init__()
        self.gamma = gamma
        self.sdtw = SoftDTW(gamma=self.gamma, use_cuda=False)
    
    def forward(self, prediction, target):
        # prediction and target are (batch, 24, 1)
        # SoftDTW expects (batch, seq_len, features)
        return self.sdtw(prediction, target)


class DTWMAE(CustomLoss):
    def __init__(self, alpha=0.1, gamma=0.5):
        super(DTWMAE, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.sdtw = SDTW(gamma=self.gamma)
        self.mae = nn.L1Loss(reduction='mean')
    
    def forward(self, prediction, target):
        # prediction and target are (batch, 24, 1)
        # SoftDTW expects (batch, seq_len, features), MAE can handle it
        return self.sdtw(prediction, target) + self.alpha * self.mae(prediction, target)


class TrendLearningLoss(nn.Module):
    def __init__(self, alpha=0.5):
        super(TrendLearningLoss, self).__init__()
        self.mse = nn.MSELoss()
        self.alpha = alpha

    def forward(self, pred, target):
        mse_loss = self.mse(pred, target)
        
        pred_grad = torch.diff(pred, dim=1)
        target_grad = torch.diff(target, dim=1)
        
        trend_loss = self.mse(pred_grad, target_grad)
        
        return (1 - self.alpha) * mse_loss + self.alpha * trend_loss


class CurriculumLoss(CustomLoss):
    """Loss à curriculum adaptatif avec fallback mécanique.

    Divise la séquence en n_stages zones. Le focus (gaussienne) avance
    vers la zone suivante dès que la RMSE sur la zone courante passe sous
    `threshold`, ou après `patience` époques sans progression.
    """
    def __init__(self, n_stages=4, threshold=0.25, patience=5, sigma_ratio=0.25, eps=1e-6):
        super(CurriculumLoss, self).__init__()
        self.n_stages    = n_stages
        self.threshold   = threshold
        self.patience    = patience
        self.sigma_ratio = sigma_ratio
        self.eps         = eps
        self._stage        = 0
        self._stuck_epochs = 0

    @property
    def stage(self):
        return self._stage

    def get_zone_slice(self, T: int) -> slice:
        """Retourne le slice de la zone courante."""
        zone_size = T // self.n_stages
        start = self._stage * zone_size
        end   = start + zone_size if self._stage < self.n_stages - 1 else T
        return slice(start, end)

    def maybe_advance(self, zone_rmse: float) -> bool:
        """Avance au stage suivant si le seuil est atteint ou patience dépassée.

        Returns:
            bool: True si le stage a avancé.
        """
        if self._stage >= self.n_stages - 1:
            return False

        if zone_rmse < self.threshold or self._stuck_epochs >= self.patience:
            self._stage += 1
            self._stuck_epochs = 0
            return True

        self._stuck_epochs += 1
        return False

    def forward(self, prediction, target):
        # prediction, target : (batch, T, features)
        T = prediction.shape[1]
        center = (self._stage / max(self.n_stages - 1, 1)) * (T - 1)
        sigma  = self.sigma_ratio * T

        t = torch.arange(T, dtype=prediction.dtype, device=prediction.device)
        weights = torch.exp(-0.5 * ((t - center) / sigma) ** 2)
        weights = weights / weights.sum()

        mse_per_step = ((prediction - target) ** 2).mean(dim=(0, 2))
        return torch.sqrt((weights * mse_per_step).sum() + self.eps)


class TemporallyWeightedLoss(CustomLoss):
    """RMSE avec décroissance linéaire des poids sur la séquence.

    Le premier pas de temps reçoit le poids maximal (T), le dernier le poids
    minimal (1), normalisés pour sommer à 1. Le modèle est ainsi fortement
    incité à être précis en début de séquence.
    """
    def __init__(self, eps=1e-6):
        super(TemporallyWeightedLoss, self).__init__()
        self.eps = eps

    def forward(self, prediction, target):
        # prediction, target : (batch, T, features)
        T = prediction.shape[1]
        weights = torch.arange(T, 0, -1, dtype=prediction.dtype, device=prediction.device)
        weights = weights / weights.sum()  # (T,), somme = 1

        # MSE moyenne sur batch et features pour chaque pas de temps -> (T,)
        mse_per_step = ((prediction - target) ** 2).mean(dim=(0, 2))

        return torch.sqrt((weights * mse_per_step).sum() + self.eps)