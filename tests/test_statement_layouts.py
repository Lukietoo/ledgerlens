"""Real bank and card export layouts parse to the same convention: negative = money out.

Apple Card, American Express and Discover exports list purchases as positive
numbers and payments as negative. Before, those files came through with the
signs flipped, so purchases counted as inflows and spending read as $0."""
import pytest

from ledgerlens.statements import charges_positive_issuer, parse_csv

LAYOUTS = {
    "chase_checking": (
        "Details,Posting Date,Description,Amount,Type,Balance,Check or Slip #\n"
        "DEBIT,03/14/2026,STARBUCKS STORE 1234 BERKELEY CA,-5.75,DEBIT_CARD,994.25,\n"
        "CREDIT,03/15/2026,ACME CORP PAYROLL PPD ID: 123,\"1,500.00\",ACH_CREDIT,\"2,494.25\",\n"
    ),
    "chase_card": (
        "Transaction Date,Post Date,Description,Category,Type,Amount,Memo\n"
        "03/14/2026,03/15/2026,STARBUCKS STORE 1234,Food & Drink,Sale,-5.75,\n"
        "03/15/2026,03/15/2026,ACME CORP PAYROLL REFUND,,Return,1500.00,\n"
    ),
    "capital_one": (
        "Transaction Date,Posted Date,Card No.,Description,Category,Debit,Credit\n"
        "2026-03-14,2026-03-15,1234,STARBUCKS STORE 1234,Dining,5.75,\n"
        "2026-03-15,2026-03-15,1234,ACME CORP PAYROLL REFUND,Payment/Credit,,1500.00\n"
    ),
    "apple_card": (
        "Transaction Date,Clearing Date,Description,Merchant,Category,Type,Amount (USD),Purchased By\n"
        "03/14/2026,03/15/2026,STARBUCKS STORE 1234 BERKELEY CA,Starbucks,Restaurants,Purchase,5.75,Pat\n"
        "03/15/2026,03/15/2026,ACME CORP PAYROLL REFUND,Acme,Credit,Credit,-1500.00,Pat\n"
    ),
    "amex": (
        "Date,Description,Card Member,Account #,Amount\n"
        "03/14/2026,STARBUCKS STORE 1234 BERKELEY CA,PAT LEE,-41001,5.75\n"
        "03/15/2026,ACME CORP PAYROLL REFUND,PAT LEE,-41001,-1500.00\n"
    ),
    "amex_extended": (
        "Date,Description,Amount,Extended Details,Appears On Your Statement As,Address,City/State,Zip Code,Country,Reference,Category\n"
        "03/14/2026,STARBUCKS,5.75,,STARBUCKS STORE 1234,,,,,'320',Restaurant\n"
        "03/15/2026,ACME CORP PAYROLL REFUND,-1500.00,,ACME,,,,,'321',Credit\n"
    ),
    "discover": (
        "Trans. Date,Post Date,Description,Amount,Category\n"
        "03/14/2026,03/15/2026,STARBUCKS STORE 1234 BERKELEY CA,5.75,Restaurants\n"
        "03/15/2026,03/15/2026,ACME CORP PAYROLL REFUND,-1500.00,Payments and Credits\n"
    ),
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_purchases_are_negative_and_credits_positive(layout):
    rows = parse_csv(LAYOUTS[layout])
    assert [r["amount"] for r in rows] == ["-5.75", "1500.00"], layout
    assert all(r["date"].startswith(("03/1", "2026-03-1")) for r in rows), layout


@pytest.mark.parametrize("layout,issuer", [
    ("apple_card", "Apple Card"), ("amex", "American Express"),
    ("amex_extended", "American Express"), ("discover", "Discover"),
    ("chase_checking", None), ("chase_card", None), ("capital_one", None),
])
def test_issuer_detection(layout, issuer):
    header = LAYOUTS[layout].splitlines()[0].split(",")
    assert charges_positive_issuer(header) == issuer


def test_plain_layout_is_taken_as_signed():
    rows = parse_csv("Date,Description,Amount\n2026-03-14,STARBUCKS,-5.75\n2026-03-15,PAYROLL,100\n")
    assert [r["amount"] for r in rows] == ["-5.75", "100.00"]


def test_caller_can_override_detection():
    text = "Date,Description,Amount\n2026-03-14,STARBUCKS,5.75\n2026-03-15,ZERO,0\n"
    assert [r["amount"] for r in parse_csv(text, charges_positive=True)] == ["-5.75", "0.00"]
    assert [r["amount"] for r in parse_csv(LAYOUTS["apple_card"], charges_positive=False)] == ["5.75", "-1500.00"]


def test_unparseable_amount_stays_unknown_when_flipping():
    rows = parse_csv(LAYOUTS["discover"].replace(",5.75,", ",5.7.5,"))
    assert [r["amount"] for r in rows] == ["", "1500.00"]
