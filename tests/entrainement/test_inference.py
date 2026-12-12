"""Le service déduit lui-même les variables de température : mêmes valeurs qu'à l'entraînement."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from inference import colonnes  # noqa: E402

from conso.features import TARGET, TEMP_COLS  # noqa: E402
from conso.windows import FEATURE_SETS  # noqa: E402


def test_variables_deduites_identiques_a_l_entrainement(frame):
    contrat = FEATURE_SETS["contrat"]
    s = frame.index.get_loc(pd.Timestamp("2024-02-01", tz=frame.index.tz))
    history = frame[[TARGET, *contrat]].iloc[s - 168 : s].to_numpy()
    future = frame[contrat].iloc[s : s + 24].to_numpy()
    cols = colonnes(history, future)
    ref = frame.iloc[s - 168 : s + 24]
    for c in TEMP_COLS:
        # dès la 72e heure, la moyenne sur 72 h dispose de tout son passé : égalité exacte
        np.testing.assert_allclose(cols[c][71:], ref[c].to_numpy()[71:], atol=1e-4, err_msg=c)
    for c in contrat:
        np.testing.assert_allclose(cols[c], ref[c].to_numpy(), atol=1e-5)
