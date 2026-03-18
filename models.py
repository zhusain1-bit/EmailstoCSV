"""
Data models for the Financial Spreading + Comps Agent.
All dollar values stored in millions of USD.
All fields Optional to handle real-world 10-K gaps and variations.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, List


@dataclass
class AnnualFinancials:
    """One fiscal year of financials for the subject company."""

    fiscal_year_end: str  # e.g. "2024-12-31"
    period_label: str  # e.g. "FY2024", "FY2023", "LTM"

    # ── Income Statement ──────────────────────────────────────────────────────
    revenue: Optional[float] = None
    cost_of_revenue: Optional[float] = None
    gross_profit: Optional[float] = None
    gross_margin_pct: Optional[float] = None
    operating_expenses: Optional[float] = None
    ebitda: Optional[float] = None
    ebitda_margin_pct: Optional[float] = None
    ebit: Optional[float] = None
    interest_expense: Optional[float] = None
    pretax_income: Optional[float] = None
    tax_expense: Optional[float] = None
    net_income: Optional[float] = None
    net_margin_pct: Optional[float] = None
    diluted_eps: Optional[float] = None
    diluted_shares_outstanding: Optional[float] = None  # millions

    # ── Balance Sheet ─────────────────────────────────────────────────────────
    cash_and_equivalents: Optional[float] = None
    total_current_assets: Optional[float] = None
    total_assets: Optional[float] = None
    total_current_liabilities: Optional[float] = None
    total_debt: Optional[float] = None
    total_liabilities: Optional[float] = None
    total_equity: Optional[float] = None

    # ── Cash Flow Statement ───────────────────────────────────────────────────
    operating_cash_flow: Optional[float] = None
    capex: Optional[float] = None
    free_cash_flow: Optional[float] = None

    # ── Metadata ──────────────────────────────────────────────────────────────
    currency: str = "USD"
    units: str = "millions"
    # "high" = stated directly; "medium" = calculated/estimated; "low" = uncertain
    source_confidence: str = "high"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SpreadFinancials:
    """Full financial spread for the subject company — LTM + up to 3 prior FY."""

    company_name: str
    ticker: Optional[str] = None
    sic_code: Optional[str] = None
    sic_description: Optional[str] = None
    filing_type: str = "10-K"  # "10-K", "10-K/A", "proxy"
    filing_date: Optional[str] = None
    periods: List[AnnualFinancials] = field(default_factory=list)
    extraction_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def latest_period(self) -> Optional[AnnualFinancials]:
        return self.periods[0] if self.periods else None


@dataclass
class CompanyComps:
    """One comparable public company row in the comps table."""

    company_name: str
    ticker: str
    cik: str
    sic_code: str

    # ── Size ──────────────────────────────────────────────────────────────────
    enterprise_value: Optional[float] = None  # millions
    market_cap: Optional[float] = None  # millions
    net_debt: Optional[float] = None  # millions

    # ── LTM Financials ────────────────────────────────────────────────────────
    revenue_ltm: Optional[float] = None
    ebitda_ltm: Optional[float] = None
    ebitda_estimated: bool = False  # True when EBITDA = EBIT + D&A proxy
    ebit_ltm: Optional[float] = None
    net_income_ltm: Optional[float] = None

    # ── Trading Multiples ─────────────────────────────────────────────────────
    ev_revenue: Optional[float] = None
    ev_ebitda: Optional[float] = None
    ev_ebit: Optional[float] = None
    price_earnings: Optional[float] = None

    # ── Context ───────────────────────────────────────────────────────────────
    fiscal_year_end: Optional[str] = None
    data_as_of: Optional[str] = None
    data_source: str = "SEC EDGAR + yfinance"

    def to_dict(self) -> dict:
        return asdict(self)

    def calculate_multiples(self) -> None:
        """Recalculate trading multiples from current EV + financials."""
        if self.enterprise_value and self.revenue_ltm and self.revenue_ltm > 0:
            self.ev_revenue = round(self.enterprise_value / self.revenue_ltm, 2)
        if self.enterprise_value and self.ebitda_ltm and self.ebitda_ltm > 0:
            self.ev_ebitda = round(self.enterprise_value / self.ebitda_ltm, 2)
        if self.enterprise_value and self.ebit_ltm and self.ebit_ltm > 0:
            self.ev_ebit = round(self.enterprise_value / self.ebit_ltm, 2)
        if self.market_cap and self.net_income_ltm and self.net_income_ltm > 0:
            self.price_earnings = round(self.market_cap / self.net_income_ltm, 2)


@dataclass
class CompsTable:
    """Complete output: subject company spread + comparable companies set."""

    subject: SpreadFinancials
    comparables: List[CompanyComps] = field(default_factory=list)
    sic_code_used: Optional[str] = None
    comps_search_query: Optional[str] = None
    generated_at: str = ""
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "subject": self.subject.to_dict(),
            "comparables": [c.to_dict() for c in self.comparables],
            "sic_code_used": self.sic_code_used,
            "comps_search_query": self.comps_search_query,
            "generated_at": self.generated_at,
            "warnings": self.warnings,
        }

    def comps_count(self) -> int:
        return len(self.comparables)

    def median_ev_ebitda(self) -> Optional[float]:
        vals = [c.ev_ebitda for c in self.comparables if c.ev_ebitda is not None]
        if not vals:
            return None
        vals.sort()
        mid = len(vals) // 2
        return vals[mid] if len(vals) % 2 else round((vals[mid - 1] + vals[mid]) / 2, 2)

    def median_ev_revenue(self) -> Optional[float]:
        vals = [c.ev_revenue for c in self.comparables if c.ev_revenue is not None]
        if not vals:
            return None
        vals.sort()
        mid = len(vals) // 2
        return vals[mid] if len(vals) % 2 else round((vals[mid - 1] + vals[mid]) / 2, 2)


# ── Exceptions ────────────────────────────────────────────────────────────────

class ExtractionError(Exception):
    """Raised when PDF text extraction fails or finds no financial sections."""
    pass


class SpreadingError(Exception):
    """Raised when Claude cannot produce valid structured financials JSON."""
    pass


class CompsError(Exception):
    """Raised when EDGAR comps fetch fails unrecoverably."""
    pass
