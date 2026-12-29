import pytest

from ledgerlens.statements import money, parse_csv


@pytest.mark.parametrize("text", ["(12.30", "12.30)", "((12.30))", "(-12.30)", "(+$12)", "($-12)"])
def test_malformed_accounting_amount_is_unknown(text):
    assert money(text) is None


@pytest.mark.parametrize("text", ["1,2", "1,,234", "12,34.50", "12$34", "$$42", "2.4,00"])
def test_misplaced_separators_are_not_silently_deleted(text):
    assert money(text) is None


@pytest.mark.parametrize("text, expected", [
    (" ($1,234.50) ", -1234.50), ("$-12.50", -12.50), ("-$12.50", -12.50),
    ("+1,000,000", 1000000), (".75", 0.75), ("$ 0", 0), ("1e2", 100),
])
def test_valid_amounts(text, expected):
    assert money(text) == expected


def test_invalid_amount_preserves_row_without_inventing_credit():
    rows = parse_csv('Payee,Amount\nFee,(12.30\nRefund,"$1,200.00"\n')
    assert [r["amount"] for r in rows] == ["", "1200.00"]
    rows = parse_csv('Payee,Debit,Credit\nShop,"1,2",20\n')
    assert rows[0]["amount"] == ""
