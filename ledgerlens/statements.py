"""Parse bank CSV exports (Chase, BofA, SoFi, Amex, Apple Card...) into a common shape.

Column names vary by bank, so they are matched case-insensitively against known
aliases. Amounts are signed (negative = money out). Banks that split debits and
credits into two columns are merged into one signed amount.
"""

from __future__ import annotations

import csv
import io
import math
import re
from pathlib import Path

DESC_COLS = ["description", "transaction description", "original description", "payee", "name",
             "merchant", "details", "memo", "transaction"]
AMOUNT_COLS = ["amount", "transaction amount", "amount (usd)"]
DEBIT_COLS = ["debit", "withdrawals", "withdrawal"]
CREDIT_COLS = ["credit", "deposits", "deposit"]
DATE_COLS = ["date", "transaction date", "posting date", "posted date", "trans. date"]


# Card issuers whose exports list purchases as positive numbers and payments as
# negative, the opposite of the convention here. Recognized by columns only those
# exports have; a plain "Date,Description,Amount" file is taken as already signed.
CHARGES_POSITIVE_HEADERS: list[tuple[str, frozenset[str]]] = [
    ("Apple Card", frozenset({"clearing date", "amount (usd)"})),
    ("American Express", frozenset({"card member"})),
    ("American Express", frozenset({"appears on your statement as"})),
    ("Discover", frozenset({"trans. date", "post date"})),
]


class StatementError(ValueError):
    pass


def charges_positive_issuer(header: list[str]) -> str | None:
    """The card issuer whose export this header matches, if its charges are positive."""
    cols = {h.strip().lower() for h in header if h}
    return next((issuer for issuer, sig in CHARGES_POSITIVE_HEADERS if sig <= cols), None)


def _find(header: list[str], candidates: list[str]) -> str | None:
    low = {h.strip().lower(): h for h in header}
    for c in candidates:
        if c in low:
            return low[c]
    return None


_AMOUNT = re.compile(
    r"(?P<prefix>[+-]\s*\$|\$\s*[+-]|[+$-]?)\s*"
    r"(?P<number>(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)


def money(s: str) -> float | None:
    s = (s or "").strip()
    accounting = s.startswith("(") and s.endswith(")")
    if accounting:
        s = s[1:-1].strip()
    # Validate punctuation before removing it. A stray parenthesis or comma
    # can otherwise change the sign or magnitude of a transaction.
    match = _AMOUNT.fullmatch(s)
    if not match:
        return None
    sign = match["prefix"].replace("$", "").strip()
    if accounting and sign:
        return None
    v = float(match["number"].replace(",", ""))
    if not math.isfinite(v):
        return None
    return -v if accounting or sign == "-" else v


HEADER_SCAN_ROWS = 25


def _skip_preamble(text: str) -> str:
    """Drop summary lines above the real header. Bank of America checking exports,
    for one, open with a "Description,,Summary Amt." block of balances and a blank
    line before "Date,Description,Amount,Running Bal.". The header is the first row
    naming both a description column and an amount (or debit/credit) column; with
    none in the first rows the text is left as it is."""
    reader = csv.reader(io.StringIO(text))
    start = 0
    for _ in range(HEADER_SCAN_ROWS):
        try:
            row = next(reader)
        except StopIteration:
            break
        if _find(row, DESC_COLS) and (_find(row, AMOUNT_COLS) or _find(row, DEBIT_COLS) or _find(row, CREDIT_COLS)):
            return "".join(io.StringIO(text).readlines()[start:]) if start else text  # same lines csv counted
        start = reader.line_num
    return text


def parse_csv(text: str, source: str = "upload", charges_positive: bool | None = None) -> list[dict]:
    """Rows of {raw_description, amount (str, signed), date, source_file}.

    charges_positive: the file's single amount column lists money out as positive
    (Apple Card, Amex, Discover exports). None = decide from the header.
    """
    reader = csv.DictReader(io.StringIO(_skip_preamble(text.lstrip("﻿"))))
    header = reader.fieldnames or []
    dcol = _find(header, DESC_COLS)
    if not dcol:
        raise StatementError(f"{source}: couldn't find a description column in {header}")
    acol, debit, credit = _find(header, AMOUNT_COLS), _find(header, DEBIT_COLS), _find(header, CREDIT_COLS)
    if charges_positive is None:
        charges_positive = charges_positive_issuer(header) is not None
    datecol = _find(header, DATE_COLS)
    rows = []
    for r in reader:
        desc = (r.get(dcol) or "").strip()
        if not desc:
            continue
        if acol:
            amt = money(r.get(acol, ""))
            if amt is not None and charges_positive:
                amt = -amt or 0.0  # "or 0.0": never write "-0.00"
        else:
            debit_text = (r.get(debit) or "").strip() if debit else ""
            credit_text = (r.get(credit) or "").strip() if credit else ""
            d, c = money(debit_text), money(credit_text)
            # An empty side of a split amount is zero. An unparseable but
            # nonempty side is unknown, so the entire amount is unknown.
            if (debit_text and d is None) or (credit_text and c is None):
                amt = None
            else:
                amt = (c or 0.0) - abs(d or 0.0) if (d is not None or c is not None) else None
        if amt is not None and not math.isfinite(amt):
            amt = None
        rows.append({"raw_description": desc, "amount": "" if amt is None else f"{amt:.2f}",
                     "date": (r.get(datecol) or "").strip() if datecol else "", "source_file": source})
    return rows


def read_export(path: Path) -> list[dict]:
    return parse_csv(path.read_text(encoding="utf-8-sig"), source=path.name)
