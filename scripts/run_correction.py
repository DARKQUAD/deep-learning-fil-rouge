"""Correction par l'erreur de la veille, réglée sur le dev 2023, mesurée une fois sur le test 2024.

Pour chaque méthode présente dans ``results/dev`` et ``results/test`` : (a, b) choisis sur le dev, puis
``<méthode> + correction veille`` enregistrée dans ``results/test`` (et ``results/test_meteo_prevue``
pour les méthodes évaluées avec la météo prévue, réglées sur leur dev à météo observée).

    python scripts/run_correction.py [--methodes GRU "Ensemble …"]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from conso import correction
from conso.protocol import load_all, metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SKIP = ("Naïve", "SARIMA")
SUFFIX = " (météo prévue)"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methodes", nargs="+", help="débuts de noms (par défaut : toutes)")
    args = parser.parse_args()
    dev = {e.name: e for e in load_all(OUT / "dev")}
    rows = []
    for folder in ("test", "test_meteo_prevue"):
        if not (OUT / folder).exists():
            continue
        for ev in load_all(OUT / folder):
            base = ev.name.removesuffix(SUFFIX)
            if "correction veille" in ev.name or base.startswith(SKIP) or base not in dev:
                continue
            if args.methodes and not any(ev.name.startswith(m) for m in args.methodes):
                continue
            corr, _ = correction.fit(dev[base])
            tail = SUFFIX if folder != "test" else ""
            out = corr.corrected(ev, name=f"{base} + correction veille{tail}")
            dev_after = metrics(dev[base].y_true, corr.apply(dev[base]))["MAE"]
            out.extra = {**out.extra, "dev_MAE_avant": dev[base].scores["MAE"], "dev_MAE_apres": dev_after}
            out.save(OUT / folder)
            rows.append(
                {
                    "méthode": ev.name,
                    "a": corr.a,
                    "b": corr.b,
                    "dev avant": dev[base].scores["MAE"],
                    "dev après": dev_after,
                    "test avant": ev.scores["MAE"],
                    "test après": out.scores["MAE"],
                }
            )
    table = pd.DataFrame(rows).set_index("méthode").sort_values("test après")
    table.to_csv(OUT / "correction_veille.csv")
    print(table.round(1).to_string())


if __name__ == "__main__":
    main()
