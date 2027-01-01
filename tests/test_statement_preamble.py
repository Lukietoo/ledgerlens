"""Exports with summary lines above the header (Bank of America checking)."""
from ledgerlens.statements import parse_csv

BOFA = (
    "Description,,Summary Amt.\n"
    "Beginning balance as of 01/01/2026,,\"1,000.00\"\n"
    "Total credits,,\"1,500.00\"\n"
    "Total debits,,\"-5.75\"\n"
    "Ending balance as of 01/31/2026,,\"2,494.25\"\n"
    "\n"
    "Date,Description,Amount,Running Bal.\n"
    "01/02/2026,Beginning balance as of 01/02/2026,,\"1,000.00\"\n"
    "01/03/2026,\"STARBUCKS STORE 1234 BERKELEY CA\",\"-5.75\",\"994.25\"\n"
    "01/05/2026,\"ACME CORP DES:PAYROLL ID:123\",\"1,500.00\",\"2,494.25\"\n"
)


def test_bofa_summary_block_is_skipped():
    rows = parse_csv(BOFA)
    assert [(r["date"], r["raw_description"], r["amount"]) for r in rows] == [
        ("01/02/2026", "Beginning balance as of 01/02/2026", ""),  # no amount: dropped on upload
        ("01/03/2026", "STARBUCKS STORE 1234 BERKELEY CA", "-5.75"),
        ("01/05/2026", "ACME CORP DES:PAYROLL ID:123", "1500.00"),
    ]


def test_quoted_newline_in_preamble_keeps_line_alignment():
    text = 'Account,"Checking\nending 1234"\nDate,Description,Amount\n2026-01-03,COFFEE,-4.00\n'
    assert [(r["date"], r["amount"]) for r in parse_csv(text)] == [("2026-01-03", "-4.00")]


def test_header_on_first_line_is_unchanged():
    text = "Date,Description,Amount\n2026-01-03,COFFEE,-4.00\n"
    assert [r["amount"] for r in parse_csv(text)] == ["-4.00"]


def test_description_only_file_still_parses_without_amounts():
    # No amount column anywhere: keep the old behaviour (rows, unknown amounts).
    assert [r["amount"] for r in parse_csv("Description\nCOFFEE\n")] == [""]


def test_unusual_line_separators_in_preamble():
    # str.splitlines() would also split on \x0c / \u2028; csv only counts \n.
    text = "Report\x0cpage 1,\u2028x\nDate,Description,Amount\n2026-01-03,COFFEE,-4.00\n"
    assert [(r["date"], r["amount"]) for r in parse_csv(text)] == [("2026-01-03", "-4.00")]
