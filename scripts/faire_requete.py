"""Construit un fichier de requête /predict depuis les données (jamais tapé à la main).

    python scripts/faire_requete.py --jour 2024-12-31        # -> examples/requete_2024-12-31.json
    python scripts/faire_requete.py --jour 2024-12-31 --lignes 100   # requête tronquée (doit donner 422)

``history`` : les 168 heures qui précèdent le jour (contrat : consommation, température, sin/cos de
l'heure, sin/cos du jour de la semaine, férié) ; ``future`` : les 24 heures du jour sans la consommation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from conso.features import TARGET, load_frame
from conso.windows import FEATURE_SETS

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jour", default="2024-12-31")
    parser.add_argument("--lignes", type=int, default=168, help="lignes d'historique (168 attendues)")
    args = parser.parse_args()
    frame = load_frame()
    cov = FEATURE_SETS["contrat"]
    s = frame.index.get_loc(pd.Timestamp(args.jour, tz=frame.index.tz))
    req = {
        "history": frame[[TARGET, *cov]].iloc[s - args.lignes : s].round(4).values.tolist(),
        "future": frame[cov].iloc[s : s + 24].round(4).values.tolist(),
    }
    suffix = "" if args.lignes == 168 else f"_{args.lignes}_lignes"
    out = ROOT / "examples" / f"requete_{args.jour}{suffix}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(req), encoding="utf-8")
    print(f"{out.relative_to(ROOT)} : history {len(req['history'])} x 7, future {len(req['future'])} x 6")


if __name__ == "__main__":
    main()
