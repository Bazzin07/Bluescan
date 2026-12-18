"""
BlueScan AI – Drift Prediction Model (ConvLSTM)
Phase 3: Drift Prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class ConvLSTMCell(nn.Module):
    """Single ConvLSTM cell preserving spatial structure."""

    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3, bias: bool = True):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels + hidden_channels, 4 * hidden_channels,
            kernel_size=kernel_size, padding=self.padding, bias=bias
        )

    def forward(self, x, h, c):
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, g, o = gates.chunk(4, dim=1)
        c_new = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h_new = torch.sigmoid(o) * torch.tanh(c_new)
        return h_new, c_new

    def init_hidden(self, B, H, W):
        dev = next(self.parameters()).device
        return (torch.zeros(B, self.hidden_channels, H, W, device=dev),
                torch.zeros(B, self.hidden_channels, H, W, device=dev))


class ConvLSTMDriftModel(nn.Module):
    """
    Multi-layer ConvLSTM encoder-decoder for debris drift forecasting.
    Predicts 24h, 72h, and 7-day debris concentration maps.
    """

    def __init__(self, in_channels=8, hidden_channels=None, kernel_size=3,
                 n_forecast_horizons=3, dropout=0.2):
        super().__init__()
        hidden_channels = hidden_channels or [64, 128, 64]
        self.hidden_channels = hidden_channels
        self.n_layers = len(hidden_channels)
        self.n_horizons = n_forecast_horizons
        self.dropout = nn.Dropout2d(p=dropout)

        layers, bns = [], []
        c_in = in_channels
        for c_out in hidden_channels:
            layers.append(ConvLSTMCell(c_in, c_out, kernel_size))
            bns.append(nn.BatchNorm2d(c_out))
            c_in = c_out
        self.lstm_layers = nn.ModuleList(layers)
        self.bn_layers = nn.ModuleList(bns)

        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_channels[-1], 32, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(32, 1, 1), nn.Sigmoid()
            ) for _ in range(n_forecast_horizons)
        ])

        self.uncertainty_head = nn.Sequential(
            nn.Conv2d(hidden_channels[-1], 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, n_forecast_horizons, 1), nn.Softplus()
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """x: (B, T, C, H, W) → forecasts (B, N, H, W), uncertainty (B, N, H, W)"""
        B, T, C, H, W = x.shape
        states = [layer.init_hidden(B, H, W) for layer in self.lstm_layers]

        for t in range(T):
            x_t = x[:, t]
            for i, (layer, bn) in enumerate(zip(self.lstm_layers, self.bn_layers)):
                h, c = states[i]
                h, c = layer(x_t, h, c)
                h = bn(h)
                if i < self.n_layers - 1:
                    h = self.dropout(h)
                states[i] = (h, c)
                x_t = h

        final_h = states[-1][0]
        forecasts = torch.stack([head(final_h).squeeze(1) for head in self.heads], dim=1)
        uncertainty = self.uncertainty_head(final_h)
        return {'forecasts': forecasts, 'uncertainty': uncertainty}


class DriftDataset(Dataset):
    """Dataset for drift model: X (T,C,H,W) → Y (N_horizons,H,W)."""

    def __init__(self, merged_dir: str, split: str = 'train'):
        files = sorted(Path(merged_dir).glob("sequence_*.npz"))
        n = len(files)
        cuts = (int(0.70 * n), int(0.85 * n))
        self.files = {'train': files[:cuts[0]], 'val': files[cuts[0]:cuts[1]], 'test': files[cuts[1]:]}[split]
        logger.info(f"[DriftDataset:{split}] {len(self.files)} sequences")

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        d = np.load(self.files[idx])
        return (torch.from_numpy(d['X'].astype(np.float32)),
                torch.from_numpy(d['Y'].astype(np.float32)))

    @staticmethod
    def generate_synthetic(output_dir: str, n=200, T=8, C=8, H=64, W=64):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            X = np.random.randn(T, C, H, W).astype(np.float32) * 0.3
            cx, cy = H // 2, W // 2
            for t in range(T):
                X[t, 0, max(0, cx-5):cx+5, max(0, cy-5):cy+5] += 1.0
                cx = min(H-1, cx + np.random.randint(-2, 3))
                cy = min(W-1, cy + np.random.randint(-2, 3))
            Y = np.zeros((3, H, W), dtype=np.float32)
            for n_h in range(3):
                cf = min(H-1, max(0, cx + (n_h+1) * 2))
                cg = min(W-1, max(0, cy + (n_h+1) * 2))
                Y[n_h, max(0, cf-4):cf+4, max(0, cg-4):cg+4] = 1.0
            np.savez_compressed(f"{output_dir}/sequence_{i:05d}.npz", X=X, Y=Y)
        logger.info(f"[DriftDataset] {n} synthetic sequences → {output_dir}")


class DriftTrainer:
    """Training loop for ConvLSTM drift model."""

    def __init__(self, config: Dict, device: Optional[str] = None):
        self.config = config
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        m = config['model']
        self.model = ConvLSTMDriftModel(
            in_channels=m['input_channels'],
            hidden_channels=m['hidden_channels'],
            kernel_size=m['kernel_size'][0],
            n_forecast_horizons=len(config['data']['forecast_horizons']),
            dropout=m['dropout']
        ).to(self.device)
        self.criterion = nn.HuberLoss()
        t = config['training']
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=t['learning_rate'], weight_decay=t['weight_decay'])
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=t['scheduler_patience'], factor=t['scheduler_factor'])
        self.ckpt_dir = Path(config['output']['checkpoint_dir'])
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_loss = float('inf')

    def train_epoch(self, loader):
        self.model.train()
        loss_sum = 0.0
        for X, Y in loader:
            X, Y = X.to(self.device), Y.to(self.device)
            self.optimizer.zero_grad()
            out = self.model(X)
            loss = self.criterion(out['forecasts'], Y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            loss_sum += loss.item()
        return loss_sum / len(loader)

    @torch.no_grad()
    def validate(self, loader):
        self.model.eval()
        loss_sum, preds, trues = 0.0, [], []
        for X, Y in loader:
            X, Y = X.to(self.device), Y.to(self.device)
            out = self.model(X)
            loss_sum += self.criterion(out['forecasts'], Y).item()
            preds.append(out['forecasts'].cpu())
            trues.append(Y.cpu())
        P, T = torch.cat(preds), torch.cat(trues)
        return {
            'val_loss': loss_sum / len(loader),
            'RMSE': torch.sqrt(F.mse_loss(P, T)).item(),
            'MAE': F.l1_loss(P, T).item()
        }

    def train(self, train_loader, val_loader):
        epochs = self.config['training']['epochs']
        patience = self.config['training']['early_stopping_patience']
        pc = 0
        for epoch in range(epochs):
            tl = self.train_epoch(train_loader)
            vm = self.validate(val_loader)
            self.scheduler.step(vm['val_loss'])
            logger.info(f"Epoch [{epoch+1}/{epochs}] Train:{tl:.4f} Val:{vm['val_loss']:.4f} RMSE:{vm['RMSE']:.4f} MAE:{vm['MAE']:.4f}")
            if vm['val_loss'] < self.best_loss:
                self.best_loss = vm['val_loss']
                torch.save({'model': self.model.state_dict(), 'epoch': epoch}, self.ckpt_dir / 'best_drift_model.pt')
                pc = 0
                logger.info(f"  ✅ Best val_loss: {self.best_loss:.4f}")
            else:
                pc += 1
            if pc >= patience:
                logger.info("[Drift] Early stopping")
                break


class LagrangianTracker:
    """Physics-based Lagrangian particle tracking for drift fallback."""

    def __init__(self, dt_hours=3.0, stokes_coeff=0.015):
        self.dt = dt_hours * 3600.0
        self.stokes = stokes_coeff

    def step(self, lats, lons, u_oc, v_oc, u_wnd, v_wnd):
        u = u_oc + self.stokes * u_wnd
        v = v_oc + self.stokes * v_wnd
        new_lons = lons + (u / (111000.0 * np.cos(np.radians(lats)) + 1e-8)) * self.dt
        new_lats = lats + (v / 111000.0) * self.dt
        return new_lats, new_lons

    def simulate(self, init_lats, init_lons, forcing):
        lats, lons = init_lats.copy(), init_lons.copy()
        traj = [(lats.copy(), lons.copy())]
        for f in forcing:
            lats, lons = self.step(lats, lons, f['u_ocean'], f['v_ocean'], f['u_wind'], f['v_wind'])
            traj.append((lats.copy(), lons.copy()))
        return traj
