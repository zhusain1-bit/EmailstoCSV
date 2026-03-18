"""
Comparable companies module: SEC EDGAR + yfinance.

Pipeline:
  1. Resolve SIC code for the subject company.
  2. Find peer companies filing 10-Ks in the same SIC.
  3. Pull LTM financials from EDGAR XBRL API (company-concept endpoint).
  4. Pull market data (price, shares, EV) from yfinance.
  5. Filter by size (10%–1000% of subject revenue).
  6. Calculate trading multiples.
"""

import asyncio
import logging
import os
import re
import time
from datetime import datetime, timedelta
from typing import Optional

import httpx

from models import CompanyComps, CompsTable, SpreadFinancials, CompsError
from utils import current_timestamp

logger = logging.getLogger(__name__)

# ── EDGAR configuration ───────────────────────────────────────────────────────
EDGAR_BASE = "https://data.sec.gov"
EDGAR_SUBMISSIONS_URL = EDGAR_BASE + "/submissions/CIK{cik}.json"
EDGAR_COMPANY_CONCEPT_URL = (
    EDGAR_BASE + "/api/xbrl/companyconcept/CIK{cik}/us-gaap/{concept}.json"
)
EDGAR_COMPANY_SEARCH_URL = (
    "https://efts.sec.gov/LATEST/search-index?q=%22%22"
    "&forms=10-K&dateRange=custom&startdt={start_date}"
    "&hits.hits._source.period_of_report=*"
)
EDGAR_SIC_SEARCH_URL = (
    "https://www.sec.gov/cgi-bin/browse-edgar"
    "?action=getcompany&SIC={sic}&type=10-K"
    "&dateb=&owner=include&count=40&search_text=&output=atom"
)

# SEC requires a User-Agent header with contact email
_USER_AGENT = os.getenv(
    "EDGAR_USER_AGENT",
    "FinancialSpreadingAgent contact@example.com",
)
_EDGAR_HEADERS = {
    "User-Agent": _USER_AGENT,
    "Accept": "application/json",
}

# Minimum gap between EDGAR requests (SEC rate limit guidance: 10 req/sec)
EDGAR_REQUEST_DELAY_S = 0.12

# XBRL concepts to try for each metric (aliases for different reporting conventions)
XBRL_REVENUE_CONCEPTS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueGoodsNet",
]
XBRL_NET_INCOME_CONCEPTS = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
XBRL_EBIT_CONCEPTS = ["OperatingIncomeLoss"]
XBRL_DA_CONCEPTS = ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization", "Depreciation"]
XBRL_ASSETS_CONCEPTS = ["Assets"]
XBRL_DEBT_CONCEPTS = ["LongTermDebt", "LongTermDebtAndCapitalLeaseObligations", "DebtLongtermAndShorttermCombinedAmount"]
XBRL_CASH_CONCEPTS = ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsAndShortTermInvestments"]

# ── Public API ────────────────────────────────────────────────────────────────

async def build_comps_table(
    subject: SpreadFinancials,
    max_comps: int = 10,
    min_revenue_pct: float = 0.10,
    max_revenue_pct: float = 10.0,
) -> CompsTable:
    """
    Build a CompsTable for the subject company.

    Args:
        subject: Spread financials for the subject (output of spreader).
        max_comps: Maximum number of comparable companies to include.
        min_revenue_pct: Minimum comp revenue as fraction of subject revenue.
        max_revenue_pct: Maximum comp revenue as multiple of subject revenue.

    Returns:
        CompsTable with comparable companies populated.
    """
    warnings: list[str] = []
    sic_code = subject.sic_code

    async with httpx.AsyncClient(
        headers=_EDGAR_HEADERS,
        timeout=httpx.Timeout(10.0, connect=5.0),
        follow_redirects=True,
    ) as http:
        # Step 1: resolve SIC if not already known
        if not sic_code and subject.ticker:
            sic_code = await _resolve_sic_from_ticker(subject.ticker, http)

        if not sic_code:
            warnings.append(
                "SIC code not found — comps search skipped. "
                "Try providing the company's ticker or CIK."
            )
            return CompsTable(
                subject=subject,
                generated_at=current_timestamp(),
                warnings=warnings,
            )

        logger.info("Using SIC code %s for comps search", sic_code)

        # Step 2: find peer CIKs in same SIC
        peer_ciks = await _find_peers_by_sic(sic_code, http)
        if not peer_ciks:
            warnings.append(f"No peer companies found for SIC {sic_code}")
            return CompsTable(
                subject=subject,
                sic_code_used=sic_code,
                generated_at=current_timestamp(),
                warnings=warnings,
            )

        logger.info("Found %d peer CIKs for SIC %s", len(peer_ciks), sic_code)

        # Step 3: fetch financials for all peers concurrently
        tasks = [
            _fetch_comp_financials(cik, sic_code, http)
            for cik in peer_ciks[:max_comps * 3]  # over-fetch; filter by size next
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        comparables: list[CompanyComps] = []
        for result in results:
            if isinstance(result, Exception):
                logger.debug("Comp fetch failed: %s", result)
                continue
            if result is not None:
                comparables.append(result)

        # Step 4: size filter
        subject_revenue = _subject_revenue(subject)
        if subject_revenue:
            comparables = _filter_by_size(
                comparables, subject_revenue, min_revenue_pct, max_revenue_pct
            )

        # Step 5: enrich with market data (yfinance) — concurrent
        enriched = await _enrich_with_market_data(comparables[:max_comps])

        logger.info(
            "Comps table built: %d companies for SIC %s", len(enriched), sic_code
        )

    return CompsTable(
        subject=subject,
        comparables=enriched,
        sic_code_used=sic_code,
        generated_at=current_timestamp(),
        warnings=warnings,
    )


# ── EDGAR helpers ─────────────────────────────────────────────────────────────

async def _resolve_sic_from_ticker(ticker: str, http: httpx.AsyncClient) -> Optional[str]:
    """Look up SIC code from EDGAR using a ticker symbol."""
    try:
        # EDGAR ticker-to-CIK map
        r = await http.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=_EDGAR_HEADERS,
        )
        if r.status_code != 200:
            return None
        data = r.json()
        ticker_upper = ticker.upper()
        for entry in data.values():
            if entry.get("ticker", "").upper() == ticker_upper:
                cik = str(entry["cik_str"]).zfill(10)
                return await _get_sic_from_cik(cik, http)
    except Exception as e:
        logger.warning("SIC resolution from ticker failed: %s", e)
    return None


async def _get_sic_from_cik(cik: str, http: httpx.AsyncClient) -> Optional[str]:
    """Get SIC code from EDGAR submissions endpoint."""
    try:
        await asyncio.sleep(EDGAR_REQUEST_DELAY_S)
        r = await http.get(
            EDGAR_SUBMISSIONS_URL.format(cik=cik),
            headers=_EDGAR_HEADERS,
        )
        if r.status_code == 200:
            return str(r.json().get("sic", ""))
    except Exception as e:
        logger.debug("SIC fetch from CIK %s failed: %s", cik, e)
    return None


async def _find_peers_by_sic(sic_code: str, http: httpx.AsyncClient) -> list[str]:
    """
    Return a list of CIKs for companies in the same SIC with recent 10-K filings.
    Uses EDGAR's ATOM feed for company search by SIC.
    """
    try:
        await asyncio.sleep(EDGAR_REQUEST_DELAY_S)
        url = EDGAR_SIC_SEARCH_URL.format(sic=sic_code)
        r = await http.get(url, headers={**_EDGAR_HEADERS, "Accept": "application/atom+xml"})
        if r.status_code != 200:
            logger.warning("EDGAR SIC search returned %d", r.status_code)
            return []

        # Parse CIKs from the ATOM feed
        ciks = re.findall(r"CIK=(\d+)", r.text)
        unique_ciks = list(dict.fromkeys(ciks))  # dedupe preserving order
        return [c.zfill(10) for c in unique_ciks[:60]]

    except Exception as e:
        logger.warning("EDGAR peer search failed for SIC %s: %s", sic_code, e)
        return []


async def _fetch_comp_financials(
    cik: str, sic_code: str, http: httpx.AsyncClient
) -> Optional[CompanyComps]:
    """
    Fetch LTM financials for a single company from EDGAR XBRL API.
    Returns None if data is insufficient.
    """
    try:
        # Get company name and ticker from submissions
        await asyncio.sleep(EDGAR_REQUEST_DELAY_S)
        sub_r = await http.get(
            EDGAR_SUBMISSIONS_URL.format(cik=cik), headers=_EDGAR_HEADERS
        )
        if sub_r.status_code != 200:
            return None
        sub_data = sub_r.json()
        company_name = sub_data.get("name", "Unknown")
        ticker = (sub_data.get("tickers") or [""])[0]
        fiscal_year_end = sub_data.get("fiscalYearEnd", "")

        # Fetch financial concepts concurrently
        revenue, net_income, ebit, da, assets, debt, cash = await asyncio.gather(
            _fetch_latest_annual_value(cik, XBRL_REVENUE_CONCEPTS, http),
            _fetch_latest_annual_value(cik, XBRL_NET_INCOME_CONCEPTS, http),
            _fetch_latest_annual_value(cik, XBRL_EBIT_CONCEPTS, http),
            _fetch_latest_annual_value(cik, XBRL_DA_CONCEPTS, http),
            _fetch_latest_annual_value(cik, XBRL_ASSETS_CONCEPTS, http),
            _fetch_latest_annual_value(cik, XBRL_DEBT_CONCEPTS, http),
            _fetch_latest_annual_value(cik, XBRL_CASH_CONCEPTS, http),
            return_exceptions=True,
        )

        # Treat exceptions as None
        revenue = revenue if not isinstance(revenue, Exception) else None
        net_income = net_income if not isinstance(net_income, Exception) else None
        ebit = ebit if not isinstance(ebit, Exception) else None
        da = da if not isinstance(da, Exception) else None
        assets = assets if not isinstance(assets, Exception) else None
        debt = debt if not isinstance(debt, Exception) else None
        cash = cash if not isinstance(cash, Exception) else None

        # Skip company if no revenue data (means no usable financials)
        if revenue is None:
            return None

        # Estimate EBITDA = EBIT + D&A
        ebitda = None
        ebitda_estimated = False
        if ebit is not None and da is not None:
            ebitda = round(ebit + da, 2)
            ebitda_estimated = True

        # Net debt = debt - cash
        net_debt = None
        if debt is not None and cash is not None:
            net_debt = round(debt - cash, 2)

        comp = CompanyComps(
            company_name=company_name,
            ticker=ticker,
            cik=cik,
            sic_code=sic_code,
            net_debt=net_debt,
            revenue_ltm=revenue,
            ebitda_ltm=ebitda,
            ebitda_estimated=ebitda_estimated,
            ebit_ltm=ebit,
            net_income_ltm=net_income,
            fiscal_year_end=_format_fiscal_year_end(fiscal_year_end),
            data_as_of=current_timestamp()[:10],
        )
        return comp

    except Exception as e:
        logger.debug("Failed to fetch comp for CIK %s: %s", cik, e)
        return None


async def _fetch_latest_annual_value(
    cik: str,
    concept_aliases: list[str],
    http: httpx.AsyncClient,
) -> Optional[float]:
    """
    Try a list of XBRL concept aliases for a CIK and return the most recent
    annual value in millions of USD.
    """
    for concept in concept_aliases:
        try:
            await asyncio.sleep(EDGAR_REQUEST_DELAY_S)
            r = await http.get(
                EDGAR_COMPANY_CONCEPT_URL.format(cik=cik, concept=concept),
                headers=_EDGAR_HEADERS,
            )
            if r.status_code != 200:
                continue

            data = r.json()
            units_data = data.get("units", {})

            # Prefer USD; fall back to shares for share counts
            usd_data = units_data.get("USD") or units_data.get("shares")
            if not usd_data:
                continue

            # Filter to annual (form 10-K) entries only
            annual_entries = [
                e for e in usd_data
                if e.get("form") in ("10-K", "10-K/A") and e.get("val") is not None
            ]
            if not annual_entries:
                continue

            # Sort by end date descending, take most recent
            annual_entries.sort(key=lambda e: e.get("end", ""), reverse=True)
            recent = annual_entries[0]

            raw_val = recent["val"]
            # EDGAR values are in raw dollars (or raw units); convert to millions
            value_in_millions = raw_val / 1_000_000.0
            return round(value_in_millions, 3)

        except Exception:
            continue

    return None


def _format_fiscal_year_end(raw: str) -> Optional[str]:
    """Convert EDGAR fiscalYearEnd (e.g., '1231') to 'MM-DD'."""
    if not raw or len(raw) != 4:
        return None
    return f"{raw[:2]}-{raw[2:]}"


# ── Market data (yfinance) ────────────────────────────────────────────────────

async def _enrich_with_market_data(comps: list[CompanyComps]) -> list[CompanyComps]:
    """
    Enrich comparables with market cap and EV using yfinance.
    Runs yfinance calls in a thread pool (yfinance is synchronous).
    """
    loop = asyncio.get_event_loop()
    tasks = [
        loop.run_in_executor(None, _fetch_market_data_sync, comp)
        for comp in comps
        if comp.ticker
    ]
    enriched_results = await asyncio.gather(*tasks, return_exceptions=True)

    enriched: list[CompanyComps] = []
    for i, result in enumerate(enriched_results):
        if isinstance(result, Exception):
            logger.debug("yfinance enrichment failed for comp %d: %s", i, result)
            if i < len(comps):
                enriched.append(comps[i])
        elif result is not None:
            enriched.append(result)

    # Add any comps without tickers back unchanged
    enriched_ciks = {c.cik for c in enriched}
    for comp in comps:
        if comp.cik not in enriched_ciks:
            enriched.append(comp)

    return enriched


def _fetch_market_data_sync(comp: CompanyComps) -> CompanyComps:
    """
    Synchronous yfinance call to get market data.
    Run this in a thread pool via run_in_executor.
    """
    try:
        import yfinance as yf

        ticker_obj = yf.Ticker(comp.ticker)
        info = ticker_obj.info

        # Market cap
        market_cap_raw = info.get("marketCap")
        if market_cap_raw:
            comp.market_cap = round(market_cap_raw / 1_000_000.0, 2)

        # EV = market cap + total debt - cash
        # yfinance also provides enterpriseValue directly
        ev_raw = info.get("enterpriseValue")
        if ev_raw:
            comp.enterprise_value = round(ev_raw / 1_000_000.0, 2)
        elif comp.market_cap and comp.net_debt is not None:
            comp.enterprise_value = round(comp.market_cap + comp.net_debt, 2)

        # Recalculate multiples with updated EV
        comp.calculate_multiples()

    except Exception as e:
        logger.debug("yfinance fetch failed for %s: %s", comp.ticker, e)

    return comp


# ── Size filtering ────────────────────────────────────────────────────────────

def _subject_revenue(subject: SpreadFinancials) -> Optional[float]:
    """Get subject company's most recent revenue."""
    latest = subject.latest_period()
    if latest and latest.revenue:
        return latest.revenue
    return None


def _filter_by_size(
    comps: list[CompanyComps],
    subject_revenue: float,
    min_pct: float,
    max_pct: float,
) -> list[CompanyComps]:
    """
    Keep only comparables with revenue between min_pct and max_pct of subject revenue.
    Comps with no revenue data are kept (can't filter what we don't know).
    """
    filtered = []
    for comp in comps:
        if comp.revenue_ltm is None:
            filtered.append(comp)
            continue
        ratio = comp.revenue_ltm / subject_revenue
        if min_pct <= ratio <= max_pct:
            filtered.append(comp)
        else:
            logger.debug(
                "Filtered out %s: revenue ratio %.2fx (allowed %.1fx–%.1fx)",
                comp.company_name,
                ratio,
                min_pct,
                max_pct,
            )
    return filtered
