"""sms_preprocessing feature engineering primitives."""

from __future__ import annotations

import pandas as pd

from src.sms_preprocessing import IQRCapper, NUMERIC_FEATURE_COLS, RANDOM_STATE


def test_numeric_feature_cols_non_empty() -> None:
    assert len(NUMERIC_FEATURE_COLS) >= 5


def test_random_state_constant() -> None:
    assert isinstance(RANDOM_STATE, int)


def test_iqr_capper_fit_transform() -> None:
    df = pd.DataFrame(
        {
            "char_len": [10, 12, 11, 1000],
            "word_count": [2, 3, 2, 50],
        }
    )
    cap = IQRCapper(columns=["char_len"], k=1.5)
    cap.fit(df)
    out = cap.transform(df)
    assert out["char_len"].max() <= 1000
