"""Figures communes (évaluation, courbes d'apprentissage)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def close(fig) -> None:
    plt.close(fig)


def forecast_vs_actual(ev, fold: str | None = None):
    """Prévision contre réel sur un pli (par défaut celui de mai, avec le 1er et le 8 mai fériés)."""
    names = np.array(ev.fold_names)
    fold = fold or ("2024-05" if "2024-05" in names else names[len(names) // 2])
    rows = np.where(names == fold)[0]
    idx = ev.index.to_numpy().reshape(-1, 24)[rows].ravel()
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(idx, ev.y_true[rows].ravel(), color="black", lw=1.5, label="réel")
    ax.plot(idx, ev.y_pred[rows].ravel(), color="tab:blue", lw=1.2, label=ev.name)
    ax.set_title(f"{ev.name} — pli {fold}")
    ax.set_ylabel("MW")
    ax.legend()
    fig.autofmt_xdate()
    return fig


def error_by_hour(ev):
    err = np.abs(ev.y_pred - ev.y_true).mean(axis=0)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(range(24), err, color="tab:orange")
    ax.set_xlabel("heure de la journée")
    ax.set_ylabel("MAE (MW)")
    ax.set_title(f"{ev.name} — erreur par heure")
    return fig


def error_by_day(ev):
    err = np.abs(ev.y_pred - ev.y_true).mean(axis=1)
    days = pd.DatetimeIndex(ev.index[::24]).strftime("%m-%d")
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.bar(range(len(err)), err, color="tab:red")
    ax.set_xticks(range(len(err)))
    ax.set_xticklabels(days, rotation=90, fontsize=7)
    ax.set_ylabel("MAE (MW)")
    ax.set_title(f"{ev.name} — erreur par jour")
    return fig


def evaluation_figures(ev) -> dict:
    return {
        "prevision_vs_reel": forecast_vs_actual(ev),
        "mae_par_heure": error_by_hour(ev),
        "mae_par_jour": error_by_day(ev),
    }


def learning_curves(history: pd.DataFrame, title: str = ""):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(history.index, history["train_loss_mw"], label="train (MAE, MW)")
    ax.plot(history.index, history["dev_mae_mw"], label="dev (MAE, MW)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MAE (MW)")
    ax.set_title(title)
    ax.legend()
    return fig
