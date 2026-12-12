from __future__ import annotations

import pandas as pd
import pytest

from conso.features import build_frame, load_raw


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return load_raw()


@pytest.fixture(scope="session")
def frame(raw) -> pd.DataFrame:
    return build_frame(raw)
