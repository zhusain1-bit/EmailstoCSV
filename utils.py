"""
Shared utilities: number normalization and CSV export.
"""

import csv
import io
import re
from typing import Optional
from datetime import datetime

from models import CompsTable, AnnualFinancials, CompanyComps


# ── Number Normalization ──────────────────────────────────────────────────────

# Multipliers for unit suffixes
_UNIT_MULTIPLIERS = {
    "b": 1_000.0,   # billions → millions
    "bn": 1_000.0,
    "bil": 1_000.0,
    "billion": 1_000.0,
    "m": 1.0,       # millions → millions (no-op)
    "mm": 1.0,
    "mil": 1.0,
    "million": 1.0,
    "k": 0.001,     # thousands → millions
    "th": 0.001,
    "thousand": 0.001,
}

# Strings treated as missing data
_NULL_STRINGS = {"n/a", "na", "nm", "not meaningful", "--", "—", "-", "", "none", "null"}


def normalize_financial_value(raw: str) -> Optional[float]:
    """
    Convert a raw financial string to millions of USD (float).

    Handles:
      "(1,234)"      → -1234.0  (parenthetical negative)
      "$45.2B"       → 45200.0  (billions)
      "1,234.5M"     → 1234.5
      "45,200K"      → 45.2
      "1,234,567"    → 1234.567  (assumes thousands if no suffix)
      "N/A", "--"    → None

    Args:
        raw: The raw string from a filing or API response.

    Returns:
        Value in millions USD, or None if absent/unparseable.
    """
    if raw is None:
        return None

    text = str(raw).strip()

    # Quick null check
    if text.lower() in _NULL_STRINGS:
        return None

    # Detect parenthetical negatives: (1,234) → negative
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()
    elif text.startswith("-"):
        negative = True
        text = text[1:].strip()

    # Strip currency symbols
    text = text.replace("$", "").replace("€", "").replace("£", "").strip()

    # Extract numeric part and optional unit suffix
    match = re.match(
        r"^([\d,]+\.?\d*)\s*([a-zA-Z]*)$",
        text.replace(",", "").replace(" ", ""),
    )
    if not match:
        # Try stripping footnote superscripts like "1234(1)" or "1234*"
        cleaned = re.sub(r"[\(\d+\)\*†‡§¶]+$", "", text)
        cleaned = cleaned.replace(",", "").strip()
        match = re.match(r"^([\d]+\.?\d*)\s*([a-zA-Z]*)$", cleaned)
        if not match:
            return None

    number_str, suffix = match.group(1), match.group(2).lower()

    try:
        value = float(number_str)
    except ValueError:
        return None

    multiplier = _UNIT_MULTIPLIERS.get(suffix, None)
    if multiplier is not None:
        value *= multiplier
    # If no recognizable suffix, assume already in millions
    # (Claude is instructed to return millions; EDGAR values are normalized separately)

    if negative:
        value = -value

    return round(value, 4)


def clean_number_text(text: str) -> str:
    """
    Pre-clean raw PDF text before sending to Claude.
    - Strip footnote superscripts embedded in numbers
    - Normalize parenthetical negatives
    - Remove thousands separators in numbers
    """
    # Strip footnote superscripts: "1,234(2)" → "1,234" or "1,234 (2)" → "1,234"
    text = re.sub(r"(\d)\([\d,]+\)", r"\1", text)
    # Remove stray asterisks next to numbers
    text = re.sub(r"(\d)\*+", r"\1", text)
    return text


# ── CSV Export ────────────────────────────────────────────────────────────────

# Ordered columns for the spread section of the CSV
_SPREAD_COLUMNS = [
    ("period_label", "Period"),
    ("fiscal_year_end", "Fiscal Year End"),
    ("revenue", "Revenue ($M)"),
    ("cost_of_revenue", "Cost of Revenue ($M)"),
    ("gross_profit", "Gross Profit ($M)"),
    ("gross_margin_pct", "Gross Margin (%)"),
    ("ebitda", "EBITDA ($M)"),
    ("ebitda_margin_pct", "EBITDA Margin (%)"),
    ("ebit", "EBIT ($M)"),
    ("interest_expense", "Interest Expense ($M)"),
    ("net_income", "Net Income ($M)"),
    ("net_margin_pct", "Net Margin (%)"),
    ("diluted_eps", "Diluted EPS"),
    ("diluted_shares_outstanding", "Diluted Shares Out. (M)"),
    ("cash_and_equivalents", "Cash ($M)"),
    ("total_assets", "Total Assets ($M)"),
    ("total_debt", "Total Debt ($M)"),
    ("total_equity", "Total Equity ($M)"),
    ("operating_cash_flow", "Operating Cash Flow ($M)"),
    ("capex", "Capex ($M)"),
    ("free_cash_flow", "Free Cash Flow ($M)"),
    ("source_confidence", "Data Confidence"),
]

# Ordered columns for the comps section
_COMPS_COLUMNS = [
    ("company_name", "Company"),
    ("ticker", "Ticker"),
    ("fiscal_year_end", "FY End"),
    ("enterprise_value", "EV ($M)"),
    ("market_cap", "Market Cap ($M)"),
    ("net_debt", "Net Debt ($M)"),
    ("revenue_ltm", "Revenue LTM ($M)"),
    ("ebitda_ltm", "EBITDA LTM ($M)"),
    ("ebit_ltm", "EBIT LTM ($M)"),
    ("net_income_ltm", "Net Income LTM ($M)"),
    ("ev_revenue", "EV / Revenue"),
    ("ev_ebitda", "EV / EBITDA"),
    ("ev_ebit", "EV / EBIT"),
    ("price_earnings", "P / E"),
    ("data_source", "Source"),
]


def _fmt(value) -> str:
    """Format a value for CSV output."""
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def export_comps_table_to_csv(comps_table: CompsTable) -> str:
    """
    Export a CompsTable to a CSV string.

    Structure:
      Section 1: Subject company spread (rows = metrics, cols = periods)
      [blank row]
      Section 2: Comps table (rows = companies, cols = metrics)

    Returns CSV as a string (UTF-8).
    """
    output = io.StringIO()
    writer = csv.writer(output)

    subject = comps_table.subject
    periods = subject.periods  # list[AnnualFinancials], most recent first

    # ── Section 1: Spread header ──────────────────────────────────────────────
    writer.writerow(
        [f"SPREAD — {subject.company_name}"]
        + [""] * len(periods)
    )
    writer.writerow(
        ["Metric"] + [p.period_label for p in periods]
    )

    for field_key, label in _SPREAD_COLUMNS:
        row = [label]
        for period in periods:
            row.append(_fmt(getattr(period, field_key, None)))
        writer.writerow(row)

    # ── Blank separator ───────────────────────────────────────────────────────
    writer.writerow([])
    writer.writerow([])

    # ── Section 2: Comps table ────────────────────────────────────────────────
    writer.writerow([f"COMPS TABLE — SIC {comps_table.sic_code_used or 'N/A'}"])
    writer.writerow([col_label for _, col_label in _COMPS_COLUMNS])

    # Subject company first row (populated from latest period)
    latest = subject.latest_period()
    subject_row_data = CompanyComps(
        company_name=f"{subject.company_name} (Subject)",
        ticker=subject.ticker or "",
        cik="",
        sic_code=subject.sic_code or "",
        revenue_ltm=latest.revenue if latest else None,
        ebitda_ltm=latest.ebitda if latest else None,
        ebit_ltm=latest.ebit if latest else None,
        net_income_ltm=latest.net_income if latest else None,
    )
    writer.writerow(
        [_fmt(getattr(subject_row_data, fk, None)) for fk, _ in _COMPS_COLUMNS]
    )

    for comp in comps_table.comparables:
        writer.writerow(
            [_fmt(getattr(comp, fk, None)) for fk, _ in _COMPS_COLUMNS]
        )

    # ── Summary stats row ─────────────────────────────────────────────────────
    writer.writerow([])
    median_ev_ebitda = comps_table.median_ev_ebitda()
    median_ev_revenue = comps_table.median_ev_revenue()
    writer.writerow(
        ["Median (comps)"]
        + [""] * (_COMPS_COLUMNS.index(("ev_revenue", "EV / Revenue")))
        + [_fmt(median_ev_revenue), _fmt(median_ev_ebitda)]
    )

    # ── Metadata footer ───────────────────────────────────────────────────────
    writer.writerow([])
    writer.writerow([f"Generated: {comps_table.generated_at}"])
    if comps_table.warnings:
        for w in comps_table.warnings:
            writer.writerow([f"Warning: {w}"])

    return output.getvalue()


def current_timestamp() -> str:
    """Return ISO-8601 UTC timestamp string."""
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
