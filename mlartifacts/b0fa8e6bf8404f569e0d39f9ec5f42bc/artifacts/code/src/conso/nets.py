"""Réseaux de prévision (PyTorch) : MLP sur fenêtre, GRU/LSTM, CNN-1D, et leur entraînement.

Trois familles, une même tête : un encodeur résume les W heures passées, la tête combine ce résumé
avec les covariables connues des 24 heures à prévoir et produit les 24 valeurs d'un coup.

Option ``residuel`` : le réseau prévoit l'écart à la consommation de la veille à la même heure
(la meilleure baseline). La sortie vaut alors ``y(veille) + correction`` ; le réseau n'a plus à
réapprendre le niveau et la forme de la courbe, seulement ce qui change d'un jour à l'autre
(température, calendrier).
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn

from .features import TARGET, H
from .protocol import Forecaster
from .windows import FEATURE_SETS, InputSpec, Scaler, build_day_inputs, unscale_target


@dataclass
class NetConfig:
    """Hyperparamètres d'un réseau, tous explicites (enregistrés dans MLflow)."""

    kind: str = "gru"  # mlp | gru | lstm | cnn
    window: int = 168
    features: str = "complet"
    use_future: bool = True
    residuel: bool = True
    hidden: int = 128
    layers: int = 1
    dropout: float = 0.1
    channels: int = 64  # CNN
    kernel: int = 3  # CNN
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch: int = 256
    epochs: int = 40
    patience: int = 6
    clip: float = 1.0
    years: float = 3.0  # années d'historique d'entraînement avant le pli
    dev_days: int = 14  # derniers jours du train réservés à l'early stopping
    seed: int = 0
    extra: dict = field(default_factory=dict)

    def spec(self) -> InputSpec:
        return InputSpec(
            window=self.window, covariates=list(FEATURE_SETS[self.features]), use_future=self.use_future
        )

    def to_params(self) -> dict:
        d = asdict(self)
        d.pop("extra")
        return d


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - graine globale des bibliothèques tierces
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Forecast24(nn.Module):
    """Encodeur (MLP, GRU, LSTM ou CNN-1D) + tête commune ; entrées (B, W, Fp) et (B, 24, Ff)."""

    def __init__(self, cfg: NetConfig, n_past: int, n_fut: int):
        super().__init__()
        self.kind, self.window, self.residuel = cfg.kind, cfg.window, cfg.residuel
        if cfg.kind == "mlp":
            self.encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(cfg.window * n_past, cfg.hidden),
                nn.ReLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.hidden, cfg.hidden),
                nn.ReLU(),
            )
            ctx = cfg.hidden
        elif cfg.kind in ("gru", "lstm"):
            rnn = nn.GRU if cfg.kind == "gru" else nn.LSTM
            self.encoder = rnn(
                n_past,
                cfg.hidden,
                num_layers=cfg.layers,
                batch_first=True,
                dropout=cfg.dropout if cfg.layers > 1 else 0.0,
            )
            ctx = cfg.hidden
        elif cfg.kind == "cnn":
            convs, c_in, dil, rf = [], n_past, 1, 1
            while rf < cfg.window:  # dilatations 1, 2, 4... jusqu'à couvrir toute la fenêtre
                convs.append(CausalConv(c_in, cfg.channels, cfg.kernel, dil, cfg.dropout))
                rf += (cfg.kernel - 1) * dil
                c_in, dil = cfg.channels, dil * 2
            self.encoder = nn.Sequential(*convs)
            self.receptive_field = rf
            ctx = 2 * cfg.channels
        else:
            raise ValueError(f"famille inconnue : {cfg.kind}")
        self.head = nn.Sequential(
            nn.Linear(ctx + H * n_fut, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, H),
        )

    def encode(self, past: torch.Tensor) -> torch.Tensor:
        if self.kind == "mlp":
            return self.encoder(past)
        if self.kind in ("gru", "lstm"):
            out, _ = self.encoder(past)
            return out[:, -1]
        z = self.encoder(past.transpose(1, 2))  # Conv1d attend (B, canaux, temps)
        return torch.cat([z[:, :, -1], z.mean(dim=2)], dim=1)

    def forward(self, past: torch.Tensor, fut: torch.Tensor) -> torch.Tensor:
        out = self.head(torch.cat([self.encode(past), fut.flatten(1)], dim=1))
        if self.residuel:
            out = out + past[:, -H:, 0]  # consommation (normalisée) de la veille, même heure
        return out


class CausalConv(nn.Module):
    """Convolution 1D causale dilatée + ReLU + dropout, avec connexion résiduelle si possible."""

    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)
        self.act = nn.Sequential(nn.ReLU(), nn.Dropout(dropout))
        self.skip = c_in == c_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.conv(nn.functional.pad(x, (self.pad, 0))))
        return x + y if self.skip else y


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_net(train: pd.DataFrame, cfg: NetConfig, verbose: bool = False):
    """Entraîne un réseau sur ``train`` (toutes les lignes sont antérieures au pli).

    Renvoie ``(modèle, scaler, historique)``. Le scaler est calculé sur les lignes d'entraînement du
    réseau seulement ; les ``dev_days`` derniers jours servent à l'early stopping.
    """
    seed_everything(cfg.seed)
    dev = device()
    spec = cfg.spec()
    n = len(train)
    begin = max(0, n - int(cfg.years * 365.25 * 24) - spec.window)
    dev_start = n - cfg.dev_days * 24
    data = train.iloc[begin:]
    scaler = Scaler.fit(train.iloc[begin:dev_start], spec.past_cols)
    Xp = torch.tensor(scaler.transform(data, spec.past_cols), device=dev)
    Xf = torch.tensor(scaler.transform(data, spec.future_cols), device=dev)
    if not spec.use_future:
        Xf = torch.zeros_like(Xf)
    y = Xp[:, 0]
    _, y_std = scaler.target_stats()
    W = spec.window
    ds = dev_start - begin
    # Fenêtres d'entraînement : la cible se termine avant le début du dev ; dev : cibles dans le dev.
    tr_starts = torch.arange(W, ds - H + 1, device=dev)
    dv_starts = torch.arange(ds, len(data) - H + 1, device=dev)
    ar_w = torch.arange(-W, 0, device=dev)
    ar_h = torch.arange(H, device=dev)

    def batch(starts: torch.Tensor):
        return Xp[starts[:, None] + ar_w], Xf[starts[:, None] + ar_h], y[starts[:, None] + ar_h]

    model = Forecast24(cfg, len(spec.past_cols), len(spec.future_cols)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    loss_fn = nn.L1Loss()
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    best, best_state, wait, rows = np.inf, None, 0, []
    t0 = time.perf_counter()
    for epoch in range(cfg.epochs):
        model.train()
        perm = tr_starts[torch.randperm(len(tr_starts), generator=gen).to(dev)]
        tot, cnt = 0.0, 0
        for i in range(0, len(perm), cfg.batch):
            xp, xf, yt = batch(perm[i : i + cfg.batch])
            loss = loss_fn(model(xp, xf), yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            tot += loss.item() * len(yt)
            cnt += len(yt)
        model.eval()
        with torch.no_grad():
            xp, xf, yt = batch(dv_starts)
            dev_mae = float((model(xp, xf) - yt).abs().mean()) * y_std
        sched.step(dev_mae)
        rows.append(
            {"train_loss_mw": tot / cnt * y_std, "dev_mae_mw": dev_mae, "lr": opt.param_groups[0]["lr"]}
        )
        if verbose:
            print(f"    epoch {epoch:2d} train {rows[-1]['train_loss_mw']:6.0f} dev {dev_mae:6.0f} MW")
        if dev_mae < best - 1.0:
            best, best_state, wait = dev_mae, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    hist = pd.DataFrame(rows)
    hist.attrs.update(
        best_dev_mae=best,
        seconds=time.perf_counter() - t0,
        n_train=len(tr_starts),
        n_params=count_params(model),
        best_epoch=int(hist["dev_mae_mw"].idxmin()),
    )
    return model, scaler, hist


class NetForecaster(Forecaster):
    """Adaptateur du protocole : un entraînement par pli, une prévision par jour à minuit."""

    LABELS = {"mlp": "MLP fenêtré", "gru": "GRU", "lstm": "LSTM", "cnn": "CNN-1D"}

    def __init__(self, cfg: NetConfig, name: str | None = None, verbose: bool = False):
        self.cfg, self.verbose = cfg, verbose
        self.name = name or self.LABELS[cfg.kind]
        self.histories: list[pd.DataFrame] = []

    def fit(self, train: pd.DataFrame) -> None:
        self.model, self.scaler, hist = train_net(train, self.cfg, self.verbose)
        self.histories.append(hist)
        self.spec = self.cfg.spec()

    @torch.no_grad()
    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        past, fut = build_day_inputs(frame, start, self.spec, self.scaler)
        dev = next(self.model.parameters()).device
        out = self.model(torch.from_numpy(past).to(dev), torch.from_numpy(fut).to(dev)).cpu().numpy()[0]
        return unscale_target(out.astype(np.float64), self.scaler)


__all__ = ["NetConfig", "Forecast24", "NetForecaster", "train_net", "count_params", "TARGET"]
