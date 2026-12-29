import pandas as pd

from ledgerlens.service import _statement_dates


def test_mixed_statement_dates_keep_the_source_calendar_day():
    source = pd.Series([
        "2026-03-31T23:55:00-07:00",  # UTC is Apr 1, posted in March.
        "2026-04-01",
        "2026-04-01T00:10:00+08:00",  # UTC is March 31, posted in April.
        "03/12/2026",
        "2026-03-31T23:55:00-07:00",
        "not a date",
        "",
    ])
    got = _statement_dates(source)
    assert got.iloc[:5].tolist() == [
        "2026-03-31", "2026-04-01", "2026-04-01", "2026-03-12", "2026-03-31",
    ]
    assert got.iloc[5:].isna().all()
