"""The monthly forecast must not discard a one-off expense at a recurring merchant."""

import pandas as pd
import pytest

from ledgerlens.finance import Ledger


@pytest.fixture
def statement():
    rows = []
    for month in range(1, 4):
        rows += [
            (f"2026-{month:02d}-01", "NETFLIX.COM", -15.49, "Netflix", "SUBSCRIPTIONS", True),
            (f"2026-{month:02d}-15", "ACME PAYROLL", 1000.00, "Acme Payroll", "INCOME", False),
        ]
    rows.append(("2026-03-31", "NETFLIX GIFT CARD", -120.0, "Netflix", "SUBSCRIPTIONS", False))
    return Ledger(pd.DataFrame(rows, columns=[
        "date", "description", "amount", "merchant", "category", "is_recurring",
    ]))


def test_one_off_charge_at_recurring_merchant_remains_in_forecast(statement):
    dashboard = statement.dashboard()
    assert dashboard["overview"]["total_spending"] == 166.47
    forecast = dashboard["forecast"]
    assert forecast["based_on_months"] == ["2026-01", "2026-02", "2026-03"]
    assert forecast["recurring_monthly"] == 15.49
    assert forecast["typical_other_spending_monthly"] == 40
    assert forecast["expected_monthly_net"] == 944.51


def test_removing_single_unconfirmed_recurring_row_would_lose_spending(statement):
    # A recurring-flagged row cannot produce a monthly recurring estimate
    # alone; it still needs to count in historical outflows.
    extra = statement.df.iloc[[0]].copy()
    extra["date"] = "2026-02-08"
    extra["merchant"] = "One hit"
    extra["description"] = "ONE HIT"
    extra["amount"] = -30.0
    extra["is_recurring"] = True
    amended = Ledger(pd.concat([statement.df, extra], ignore_index=True))
    f = amended.cashflow_forecast(2)
    assert f["recurring_monthly"] == 15.49
    assert f["typical_other_spending_monthly"] == 50
    assert f["expected_net_over_period"] == 2 * 934.51


def test_forecast_rounding_matches_monthly_display(statement):
    # A $1 extra one-off across three full months is 33.333 cents/month.
    statement.df.loc[statement.df["description"] == "NETFLIX GIFT CARD", "amount"] = -121.0
    f = statement.cashflow_forecast(12)
    assert f["typical_other_spending_monthly"] == 40.33
    assert f["expected_monthly_net"] == 944.18
    assert f["expected_net_over_period"] == 11330.16
