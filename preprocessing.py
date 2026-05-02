import torch
import pandas as pd
from scipy.stats import pearsonr
import numpy as np
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
import logging
import settings

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class WeatherPreprocessor:
    def __init__(self, sequence_length=24, step=1):
        self.sequence_length = sequence_length
        self.step = step
        self.scaler_x = StandardScaler(with_mean=True)
        self.scaler_y = StandardScaler(with_mean=True)
        self.selected_features = None

    def clean_data(self, df_raw):
        """Nettoyage identique pour train et predict"""
        new_columns = {
            'Date Time':'timestamp', 'p (mbar)':'P', 'T (degC)':'T', 
            'Tpot (K)':'Tpot', 'Tdew (degC)':'Tdew', 'rh (%)':'rh', 
            'VPmax (mbar)':'VPmax', 'VPact (mbar)':'VPact', 'VPdef (mbar)':'VPdef', 
            'sh (g/kg)':'sh', 'H2OC (mmol/mol)':'H2OC', 'rho (g/m**3)':'rho', 
            'wv (m/s)':'wv', 'max_ wv (m/s)':'max_ vw', 'wd (deg)':'wd', 
        }
        df = df_raw.copy()
        df.rename(columns=new_columns, inplace=True)
        df['timestamp'] = pd.to_datetime(df['timestamp'], format="%d.%m.%Y %H:%M:%S")
        df = df.set_index('timestamp').resample(f'{self.step}h').mean()
        df['hour_cos'] = np.cos(2*np.pi*df.index.hour/24)
        df['hour_sin'] = np.sin(2*np.pi*df.index.hour/24)
        df['date_cos'] = np.cos(2*np.pi*df.index.dayofyear/365)
        df['date_sin'] = np.sin(2*np.pi*df.index.dayofyear/365)
        df['delta_T'] = df['T'].diff()
        return df.ffill().dropna()

    def fit_train(self, df_raw, split=0.8):
        """Phase d'entraînement : Apprend les paramètres et prépare les loaders"""
        df = self.clean_data(df_raw)
        
        # Screening (logique pearsonr)
        Y_tmp = df['T']
        variables = []
        for col_name, col_data in df.items():
            corr_val, p_value = pearsonr(col_data, Y_tmp)
            if abs(corr_val) >= 0.8 and p_value <= 0.05:
                variables.append(col_name)
        
        for forced_variable in ['delta_T', 'hour_cos', 'hour_sin', 'date_cos', 'date_sin']:
            if forced_variable in variables:
                variables.remove(forced_variable)
        if 'T' in variables:
            variables.remove('T')
        self.selected_features = ['hour_cos', 'hour_sin', 'date_cos', 'date_sin'] + variables + ['delta_T']
        df_screened = df[self.selected_features].copy()
        
        # Split
        split_id = int(len(df_screened) * split)
        train_df = df_screened.iloc[:split_id]
        test_df = df_screened.iloc[split_id:]
        
        train_norm = self.scaler_x.fit_transform(train_df)
        self.scaler_y.fit(train_df[['delta_T']])
        test_norm = self.scaler_x.transform(test_df)
        
        X_train, y_train = self._create_sequences(train_norm)
        X_test, y_test = self._create_sequences(test_norm)
        
        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=settings.BATCH_SIZE, shuffle=True)
        test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=settings.BATCH_SIZE, shuffle=False)
        
        return train_loader, test_loader, df_screened.shape

    def fit_train_custom(self, train_df_raw, test_df_raw):
        """Phase d'entraînement avec données train/test personnalisées"""
        train_df = self.clean_data(train_df_raw)
        test_df = self.clean_data(test_df_raw)
        
        # Utiliser les features déjà sélectionnées ou faire le screening sur train
        if self.selected_features is None:
            # Screening sur train seulement
            Y_tmp = train_df['T']
            variables = []
            for col_name, col_data in train_df.items():
                if col_name == 'T':
                    continue
                corr_val, p_value = pearsonr(col_data, Y_tmp)
                if abs(corr_val) >= 0.8 and p_value <= 0.05:
                    variables.append(col_name)
            
            for forced_variable in ['delta_T', 'hour_cos', 'hour_sin', 'date_cos', 'date_sin']:
                if forced_variable in variables:
                    variables.remove(forced_variable)
            self.selected_features = ['hour_cos', 'hour_sin', 'date_cos', 'date_sin'] + variables + ['delta_T']
        
        train_screened = train_df[self.selected_features].copy()
        test_screened = test_df[self.selected_features].copy()
        
        # Fit scalers sur train
        train_norm = self.scaler_x.fit_transform(train_screened)
        self.scaler_y.fit(train_screened[['delta_T']])
        
        # Transform test
        test_norm = self.scaler_x.transform(test_screened)
        
        X_train, y_train = self._create_sequences(train_norm)
        X_test, y_test = self._create_sequences(test_norm)
        
        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=settings.BATCH_SIZE, shuffle=True)
        test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=settings.BATCH_SIZE, shuffle=False)
        
        return train_loader, test_loader, train_screened.shape

    def transform_predict(self, df_raw):
        """Phase de prédiction : Utilise les scalers entraînés"""
        if self.selected_features is None:
            raise ValueError("Le preprocessor n'est pas entraîné !")
            
        df = self.clean_data(df_raw)
        df_filtered = df[self.selected_features]
        
        data_norm = self.scaler_x.transform(df_filtered)
        X_seq, Y_seq = self._create_sequences(data_norm)
        return X_seq, Y_seq

    def _create_sequences(self, data_norm):
        X_seq, Y_seq = [], []
        target_idx = self.get_target_index()
        for i in range(len(data_norm) - 2 * self.sequence_length + 1):
            X_seq.append(data_norm[i : i + self.sequence_length])
            Y_seq.append(data_norm[i + self.sequence_length : i + 2 * self.sequence_length, target_idx])
            
        return torch.tensor(np.array(X_seq)).float(), torch.tensor(np.array(Y_seq)).float()

    def get_target_index(self):
        return self.selected_features.index('delta_T')


def get_data(path: str, years: list[int]) -> pd.DataFrame:
    """Charge simplement le CSV filtré par année"""
    df = pd.read_csv(path)

    timestamps = pd.to_datetime(df['Date Time'], dayfirst=True)
    return df[timestamps.dt.year.isin(years)].copy()
