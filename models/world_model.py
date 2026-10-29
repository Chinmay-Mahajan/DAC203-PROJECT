import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple, Optional
from ..env.grid_world import FEATURE_DIM, COST_DIM


class GaussianMLPWorldModel(nn.Module):
    """
    MLP World Model with dual heads:
    - Mean cost prediction mu(x)
    - Aleatoric log-variance log_sigma^2(x)
    """
    def __init__(self, in_dim: int = FEATURE_DIM, out_dim: int = COST_DIM, hidden_dim: int = 48):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.mean_head = nn.Linear(hidden_dim, out_dim)
        self.logvar_head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        # Positive costs
        mean = torch.nn.functional.softplus(self.mean_head(h)) + 0.1 #adding 0.1 or any small number here ensures the mean cost after the softplus fn remain lower bounded. 
        # as if the raw output of the mean by the model is very negative then we would have mean cost rounded over to 0 . which breaks shortest path algorithms. 

        logvar = torch.clamp(self.logvar_head(h), min=-4.0, max=2.0)
        return mean, logvar


class EnsembleWorldModel:
    """
    Deep Ensemble of Gaussian MLPs.
    Predicts mean cost vector and calibrated uncertainty (epistemic + aleatoric).
    Includes checkpoint persistence (save/load).
    """
    def __init__(
        self,
        num_models: int = 5,
        in_dim: int = FEATURE_DIM,
        out_dim: int = COST_DIM,
        hidden_dim: int = 48,
        lr: float = 2e-3
    ):
        self.num_models = num_models
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        self.models = [GaussianMLPWorldModel(in_dim, out_dim, hidden_dim) for _ in range(num_models)]
        self.optimizers = [optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5) for m in self.models]
        
        self.memory_features: List[np.ndarray] = []
        self.memory_costs: List[np.ndarray] = []

    def _gaussian_nll_loss(self, mean: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor) -> torch.Tensor:

        # We here are ASSUMING that p(C|X(features)) are independent of one another . (While not very apt for real worl problems)
        # we do capture the cov between different components of C vector conditioned on X via the trunk layers. We model the mean the  vector
        # but assume that the noise around that mean cost is independent of the noise around some other cost components mean.


        inv_var = torch.exp(-logvar)
        loss = 0.5 * (inv_var * (target - mean)**2 + logvar)
        return torch.mean(loss)

    def fit(
        self,
        features: np.ndarray,
        costs: np.ndarray,
        val_features: Optional[np.ndarray] = None,
        val_costs: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 64,
        verbose: bool = False,
        callback: Optional[callable] = None
    ) -> Dict[str, List[float]]:
        """
        Trains the Deep Ensemble on features -> costs.
        Tracks and returns training and validation loss/MSE curves per epoch.
        """
        X = torch.tensor(features, dtype=torch.float32)
        Y = torch.tensor(costs, dtype=torch.float32)
        n = len(X)

        has_val = val_features is not None and val_costs is not None
        if has_val:
            X_val = torch.tensor(val_features, dtype=torch.float32)
            Y_val = torch.tensor(val_costs, dtype=torch.float32)

        history = {
            'train_loss': [],
            'val_loss': [],
            'train_mse': [],
            'val_mse': []
        }

        for ep in range(epochs):
            ep_train_losses = []
            ep_train_mses = []

            for model, opt in zip(self.models, self.optimizers):
                model.train()
                idx = np.random.choice(n, size=n, replace=True)
                X_b, Y_b = X[idx], Y[idx]

                batch_losses = []
                for i in range(0, n, batch_size):
                    bx = X_b[i:i + batch_size]
                    by = Y_b[i:i + batch_size]

                    opt.zero_grad()
                    mean, logvar = model(bx)
                    loss = self._gaussian_nll_loss(mean, logvar, by)
                    loss.backward()
                    opt.step()
                    batch_losses.append(loss.item())

                ep_train_losses.append(np.mean(batch_losses))

            # Evaluate training metrics after epoch
            mean_train_loss = float(np.mean(ep_train_losses))
            history['train_loss'].append(mean_train_loss)

            # Evaluate Train MSE using ensemble mean
            preds_train, _ = self.predict_batch(features[:min(2000, n)])
            train_mse = float(np.mean((preds_train - costs[:min(2000, n)])**2))
            history['train_mse'].append(train_mse)

            if has_val:
                val_losses = []
                for model in self.models:
                    model.eval()
                    with torch.no_grad():
                        v_mean, v_logvar = model(X_val)
                        v_loss = self._gaussian_nll_loss(v_mean, v_logvar, Y_val)
                        val_losses.append(v_loss.item())
                mean_val_loss = float(np.mean(val_losses))
                history['val_loss'].append(mean_val_loss)

                preds_val, _ = self.predict_batch(val_features[:min(2000, len(val_features))])
                val_mse = float(np.mean((preds_val - val_costs[:min(2000, len(val_features))])**2))
                history['val_mse'].append(val_mse)
            else:
                mean_val_loss = mean_train_loss
                val_mse = train_mse

            if verbose and (ep % 5 == 0 or ep == epochs - 1):
                val_str = f" | Val NLL: {mean_val_loss:.4f} | Val MSE: {val_mse:.4f}" if has_val else ""
                print(f"Epoch {ep+1:2d}/{epochs:2d} -> Train NLL: {mean_train_loss:.4f} | Train MSE: {train_mse:.4f}{val_str}")

            if callback is not None:
                callback(ep, history)

        return history

    def predict(self, feat: np.ndarray) -> Tuple[np.ndarray, float]:
        x = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)
        means = []
        vars_aleatoric = []
        with torch.no_grad():
            for m in self.models:
                m.eval()
                mu, lv = m(x)
                means.append(mu.squeeze(0).numpy())
                vars_aleatoric.append(torch.exp(lv).squeeze(0).numpy())
                
        means = np.array(means)  # (num_models, 3)
        mean_cost = np.mean(means, axis=0)
        epistemic_var = np.var(means, axis=0) # uncertainity in our ensembles decision (purely due to the models)
        aleatoric_var = np.mean(np.array(vars_aleatoric), axis=0) # uncertaininty due to the natural uncertainity in the data itself
        
        total_std = np.sqrt(epistemic_var + aleatoric_var)
        uncertainty = float(np.mean(total_std))
        return mean_cost, uncertainty

    def predict_batch(self, feats: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = torch.tensor(feats, dtype=torch.float32)
        means = []
        vars_aleatoric = []
        with torch.no_grad():
            for m in self.models:
                m.eval()
                mu, lv = m(x)
                means.append(mu.numpy())
                vars_aleatoric.append(torch.exp(lv).numpy())
                
        means = np.array(means)  # (num_models, N, 3)
        mean_costs = np.mean(means, axis=0)
        epistemic_var = np.var(means, axis=0)
        aleatoric_var = np.mean(np.array(vars_aleatoric), axis=0)
        
        total_std = np.sqrt(epistemic_var + aleatoric_var)
        uncertainties = np.mean(total_std, axis=-1)
        return mean_costs, uncertainties

    def record_observation(self, feat: np.ndarray, true_cost: np.ndarray):
        self.memory_features.append(feat)
        self.memory_costs.append(true_cost)

    def online_update(self, steps: int = 5, batch_size: int = 32):
        if len(self.memory_features) < 10:
            return
        X = torch.tensor(np.array(self.memory_features[-100:]), dtype=torch.float32)
        Y = torch.tensor(np.array(self.memory_costs[-100:]), dtype=torch.float32)
        n = len(X)
        
        for model, opt in zip(self.models, self.optimizers):
            model.train()
            for _ in range(steps):
                idx = np.random.choice(n, size=min(batch_size, n), replace=False)
                opt.zero_grad()
                mean, logvar = model(X[idx])
                loss = self._gaussian_nll_loss(mean, logvar, Y[idx])
                loss.backward()
                opt.step()

    def save(self, filepath: str):
        """Saves all ensemble model weights to disk."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        checkpoint = {
            'num_models': self.num_models,
            'in_dim': self.in_dim,
            'out_dim': self.out_dim,
            'hidden_dim': self.hidden_dim,
            'state_dicts': [m.state_dict() for m in self.models]
        }
        torch.save(checkpoint, filepath)

    def load(self, filepath: str):
        """Loads ensemble model weights from disk."""
        checkpoint = torch.load(filepath, map_location='cpu')
        for m, s_dict in zip(self.models, checkpoint['state_dicts']):
            m.load_state_dict(s_dict)
            m.eval()
