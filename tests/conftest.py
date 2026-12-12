"""Les tests du service (``test_api.py``) tournent avec ``requirements.txt`` seul, comme dans le workflow.

Les tests de l'entraînement (``entrainement/``) demandent en plus pandas, PyTorch et le paquet ``conso``
(``requirements-dev.txt``) : sans eux, ils ne sont pas collectés.
"""

from __future__ import annotations

import importlib.util

collect_ignore = (
    [] if all(importlib.util.find_spec(m) for m in ("torch", "pandas", "conso")) else ["entrainement"]
)
