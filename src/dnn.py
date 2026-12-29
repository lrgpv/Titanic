"""Нейросети"""

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import RANDOM_STATE # type: ignore

torch.set_num_threads(1)

ACTIVATIONS = {
    'relu': nn.ReLU,
    'leaky_relu': nn.LeakyReLU,
    'tanh': nn.Tanh,
    'elu': nn.ELU,
    'gelu': nn.GELU
}

DNN_BASE = {
    'hidden_sizes': (32,), 'activation': 'relu', 'batchnorm': False, 'dropout': 0.0,
    'optimizer': 'adam', 'lr': 1e-3, 'weight_decay': 0.0, 'momentum': 0.9,
    'batch_size': 32, 'n_epochs': 100, 'scheduler': None, 'loss': 'bce',
}


class MLP(nn.Module):
    
    def __init__(self, n_features, hidden_sizes, activation, batchnorm, dropout):
        super().__init__()
        layers = []
        in_size = n_features
        for out_size in hidden_sizes:
            layers.append(nn.Linear(in_size, out_size))
            if batchnorm:
                layers.append(nn.BatchNorm1d(out_size))
            layers.append(ACTIVATIONS[activation]())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_size = out_size
        layers.append(nn.Linear(in_size, 1))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x).squeeze(1)


def make_optimizer(name, parameters, lr, weight_decay, momentum):
    """Создает оптимизатор по названию"""
    if name == 'adam':
        return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    if name == 'adamw':
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    if name == 'sgd':
        return torch.optim.SGD(parameters, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if name == 'rmsprop':
        return torch.optim.RMSprop(parameters, lr=lr, weight_decay=weight_decay)
    raise ValueError(f'Неизвестный оптимизатор: {name}')    


def make_loss(name, y):
    """Создает функцию потерь по названию"""
    if name == 'bce':
        return nn.BCEWithLogitsLoss()
    if name == 'bce_weighted':
        pos_weight = (y == 0).sum() / (y == 1).sum()
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if name == 'mse':
        return lambda logits, target: nn.functional.mse_loss(torch.sigmoid(logits), target)
    raise ValueError(f'Неизветсная функция потерь: {name}')


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    
    def __init__(self, hidden_sizes=(32,), activation='relu', batchnorm=False,
                 dropout=0.0, optimizer='adam', lr=1e-3, weight_decay=0.0,
                 momentum=0.9, batch_size=32, n_epochs=100, scheduler=None, 
                 loss='bce', random_state=RANDOM_STATE):
        self.hidden_sizes = hidden_sizes
        self.activation = activation
        self.batchnorm = batchnorm
        self.dropout = dropout
        self.optimizer = optimizer
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.scheduler = scheduler
        self.loss = loss
        self.random_state = random_state
        
    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        
        X_tensor = torch.tensor(np.asarray(X, dtype=np.float32))
        y_tensor = torch.tensor(np.asarray(y, dtype=np.float32))
        loader = DataLoader(TensorDataset(X_tensor, y_tensor),
                            batch_size=self.batch_size, shuffle=True, drop_last=True)
        
        self.model_ = MLP(X_tensor.shape[1], self.hidden_sizes, self.activation,
                          self.batchnorm, self.dropout)
        optimizer = make_optimizer(self.optimizer, self.model_.parameters(),
                                   self.lr, self.weight_decay, self.momentum)
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.n_epochs,)
                     if self.scheduler == 'cosine' else None)
        loss_fn = make_loss(self.loss, y_tensor)
        
        self.loss_history_ = [] 
        self.model_.train()
        for epoch in range(self.n_epochs):
            epoch_loss = 0.0
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                logits = self.model_(X_batch)
                loss = loss_fn(logits, y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                
            if scheduler is not None:
                scheduler.step()
            self.loss_history_.append(epoch_loss / len(loader))
                
        self.classes_ = np.array([0, 1])
        return self
    
    def predict_proba(self, X):
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.tensor(np.asarray(X, dtype=np.float32)))
            proba = torch.sigmoid(logits).numpy()
        return np.column_stack([1 - proba, proba])
    
    def predict(self, X):
        return (self.predict_proba(X) [:, 1] >= 0.5).astype(int)


def build_dnn(**params):
    """Нейросеть с масщтабированием признаков"""
    return make_pipeline(StandardScaler(), TorchMLPClassifier(**params))