"""
Claude-powered financial spreading module.

Sends extracted financial statement text to Claude claude-sonnet-4-6 and returns
a structured SpreadFinancials object with normalized line items.
"""

import json
import logging
import os
import re
from typing import Optional

from models import AnnualFinancials, SpreadFinancials, SpreadingError

logger = logging.getLogger(__name__)

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
MAX_TOKENS = 4096
TEMPERATURE = 0.0
MAX_RETRIES = 2

# ── Prompt templates ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a financial analyst specializing in spreading financial statements from SEC filings.
Your task is to extract and normalize financial data from 10-K filings into clean, structured JSON.

RULES:
1. Return ALL dollar values in MILLIONS of USD.
   - If the filing reports in thousands, divide by 1,000.
   - If the filing reports in billions, multiply by 1,000.
2. Use negative numbers for expenses and cash outflows where contextually appropriate.
3. Derive margins: gross_margin_pct = gross_profit / revenue * 100 (round to 2 decimal places).
4. EBITDA:
   - Use the explicitly stated EBITDA ONLY if labeled as such in the financial statements.
   - If EBITDA is not stated, calculate: EBIT (Operating Income) + Depreciation & Amortization.
   - D&A is typically in the Cash Flow Statement under "Adjustments to reconcile net income".
   - Do NOT use "Adjusted EBITDA" from MD&A — that is a non-GAAP figure.
   - If you calculate EBITDA rather than finding it stated, set source_confidence to "medium".
5. If a line item is genuinely absent, use null — NEVER use 0 as a placeholder for missing data.
6. Extract up to 4 periods: the most recent fiscal year first, then prior years in descending order.
   - Label periods as "FY2024", "FY2023", etc. based on fiscal year end.
   - Only create an "LTM" period if you see quarterly data clearly distinct from the annual totals.
7. source_confidence values:
   - "high"   = value is explicitly stated in the financial statements
   - "medium" = value was calculated or derived (e.g., EBITDA from EBIT+D&A)
   - "low"    = value is uncertain or could not be reconciled
8. Return ONLY valid JSON — no markdown, no explanation, no code fences.
9. All numbers must be plain floats or null (no string numbers, no commas, no currency symbols)."""


USER_PROMPT_TEMPLATE = """COMPANY: {company_name}
FILING TYPE: {filing_type}
FISCAL YEAR END: {fiscal_year_end}

--- INCOME STATEMENT ---
{income_statement}

--- BALANCE SHEET ---
{balance_sheet}

--- CASH FLOW STATEMENT ---
{cash_flow}

Extract the financial data and return JSON in EXACTLY this structure:
{json_schema}

Critical reminders:
- "periods" array: most recent period first.
- For fiscal years not ending December 31, use the actual end date in fiscal_year_end.
- In extraction_warnings, note any line items you had to estimate, could not find, or are unsure about.
- capex is typically negative (cash outflow); if stated as a positive in the CF statement, make it negative.
- free_cash_flow = operating_cash_flow + capex (capex is negative)."""


# JSON schema injected into the prompt — mirrors SpreadFinancials + AnnualFinancials dataclasses
_JSON_SCHEMA = """{
  "company_name": "string",
  "ticker": "string or null",
  "sic_code": "string or null",
  "sic_description": "string or null",
  "filing_type": "string",
  "filing_date": "string or null",
  "extraction_warnings": ["string"],
  "periods": [
    {
      "fiscal_year_end": "YYYY-MM-DD",
      "period_label": "FY2024",
      "revenue": float_or_null,
      "cost_of_revenue": float_or_null,
      "gross_profit": float_or_null,
      "gross_margin_pct": float_or_null,
      "operating_expenses": float_or_null,
      "ebitda": float_or_null,
      "ebitda_margin_pct": float_or_null,
      "ebit": float_or_null,
      "interest_expense": float_or_null,
      "pretax_income": float_or_null,
      "tax_expense": float_or_null,
      "net_income": float_or_null,
      "net_margin_pct": float_or_null,
      "diluted_eps": float_or_null,
      "diluted_shares_outstanding": float_or_null,
      "cash_and_equivalents": float_or_null,
      "total_current_assets": float_or_null,
      "total_assets": float_or_null,
      "total_current_liabilities": float_or_null,
      "total_debt": float_or_null,
      "total_liabilities": float_or_null,
      "total_equity": float_or_null,
      "operating_cash_flow": float_or_null,
      "capex": float_or_null,
      "free_cash_flow": float_or_null,
      "currency": "USD",
      "units": "millions",
      "source_confidence": "high"
    }
  ]
}"""


# ── Public API ────────────────────────────────────────────────────────────────

async def spread_financials(
    extracted_sections: dict[str, str],
    client,  # anthropic.AsyncAnthropic
) -> SpreadFinancials:
    """
    Call Claude to structure financial data from extracted PDF sections.

    Args:
        extracted_sections: Output from extractor.extract_financial_sections()
        client: An instantiated anthropic.AsyncAnthropic client

    Returns:
        SpreadFinancials with populated periods.

    Raises:
        SpreadingError: after MAX_RETRIES failed attempts.
    """
    company_name = extracted_sections.get("company_name") or "Unknown Company"
    fiscal_year_end = extracted_sections.get("fiscal_year_end") or "Unknown"

    user_prompt = USER_PROMPT_TEMPLATE.format(
        company_name=company_name,
        filing_type="10-K",
        fiscal_year_end=fiscal_year_end,
        income_statement=extracted_sections.get("income_statement") or "(not found)",
        balance_sheet=extracted_sections.get("balance_sheet") or "(not found)",
        cash_flow=extracted_sections.get("cash_flow") or "(not found)",
        json_schema=_JSON_SCHEMA,
    )

    last_error: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 2):  # attempts: 1, 2, 3
        try:
            logger.info("Claude spreading attempt %d/%d", attempt, MAX_RETRIES + 1)
            response = await client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            )

            raw_text = response.content[0].text
            logger.debug("Claude raw response length: %d chars", len(raw_text))

            data = _parse_claude_response(raw_text)
            spread = _build_spread_financials(data)

            logger.info(
                "Spreading success: %s — %d periods extracted",
                spread.company_name,
                len(spread.periods),
            )
            return spread

        except (SpreadingError, json.JSONDecodeError, KeyError, ValueError) as e:
            last_error = e
            logger.warning("Spreading attempt %d failed: %s", attempt, e)
            if attempt <= MAX_RETRIES:
                # Append schema reminder to force valid JSON on retry
                user_prompt += (
                    "\n\nIMPORTANT: Your previous response was not valid JSON. "
                    "Return ONLY the raw JSON object. No markdown, no backticks, no text before or after."
                )
        except Exception as e:
            last_error = e
            logger.error("Unexpected error in spreading attempt %d: %s", attempt, e)
            if attempt > MAX_RETRIES:
                break

    raise SpreadingError(
        f"Claude could not produce valid financial JSON after {MAX_RETRIES + 1} attempts. "
        f"Last error: {last_error}"
    )


# ── Internal helpers ──────────────────────────────────────────────────────────

def _parse_claude_response(raw: str) -> dict:
    """
    Parse Claude's response text into a Python dict.
    Handles markdown fences that Claude may include despite instructions.
    """
    text = raw.strip()

    # Strip markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first line (```json or ```) and last line (```)
        inner = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
        text = "\n".join(inner).strip()

    # Find the outermost JSON object
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start == -1 or brace_end == -1:
        raise SpreadingError(f"No JSON object found in response: {text[:200]}")

    text = text[brace_start : brace_end + 1]

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise SpreadingError(f"JSON parse error: {e}. Snippet: {text[:300]}")

    return data


def _build_spread_financials(data: dict) -> SpreadFinancials:
    """
    Convert parsed JSON dict into a SpreadFinancials dataclass.
    Validates required fields and normalizes types.
    """
    if not isinstance(data, dict):
        raise SpreadingError("Expected a JSON object at the top level")

    company_name = data.get("company_name")
    if not company_name:
        raise SpreadingError("Missing required field: company_name")

    periods_raw = data.get("periods")
    if not periods_raw or not isinstance(periods_raw, list):
        raise SpreadingError("Missing or empty 'periods' array in Claude response")

    periods: list[AnnualFinancials] = []
    for i, p in enumerate(periods_raw):
        if not isinstance(p, dict):
            continue
        try:
            period = _build_annual_financials(p, index=i)
            periods.append(period)
        except Exception as e:
            logger.warning("Skipping period %d due to parse error: %s", i, e)

    if not periods:
        raise SpreadingError("Could not parse any valid periods from Claude response")

    spread = SpreadFinancials(
        company_name=str(company_name),
        ticker=_opt_str(data.get("ticker")),
        sic_code=_opt_str(data.get("sic_code")),
        sic_description=_opt_str(data.get("sic_description")),
        filing_type=str(data.get("filing_type", "10-K")),
        filing_date=_opt_str(data.get("filing_date")),
        periods=periods,
        extraction_warnings=_ensure_list(data.get("extraction_warnings")),
    )

    return spread


def _build_annual_financials(p: dict, index: int) -> AnnualFinancials:
    """Build an AnnualFinancials from a parsed period dict."""
    fiscal_year_end = p.get("fiscal_year_end") or f"period_{index}"
    period_label = p.get("period_label") or f"Period {index + 1}"

    # Float fields — coerce carefully
    float_fields = [
        "revenue", "cost_of_revenue", "gross_profit", "gross_margin_pct",
        "operating_expenses", "ebitda", "ebitda_margin_pct", "ebit",
        "interest_expense", "pretax_income", "tax_expense", "net_income",
        "net_margin_pct", "diluted_eps", "diluted_shares_outstanding",
        "cash_and_equivalents", "total_current_assets", "total_assets",
        "total_current_liabilities", "total_debt", "total_liabilities",
        "total_equity", "operating_cash_flow", "capex", "free_cash_flow",
    ]

    kwargs = {
        "fiscal_year_end": str(fiscal_year_end),
        "period_label": str(period_label),
        "currency": str(p.get("currency", "USD")),
        "units": str(p.get("units", "millions")),
        "source_confidence": str(p.get("source_confidence", "high")),
    }

    for field in float_fields:
        raw = p.get(field)
        kwargs[field] = _opt_float(raw)

    return AnnualFinancials(**kwargs)


def _opt_str(v) -> Optional[str]:
    if v is None or str(v).lower() in ("null", "none", ""):
        return None
    return str(v)


def _opt_float(v) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
        return f if not (f != f) else None  # NaN check
    except (ValueError, TypeError):
        return None


def _ensure_list(v) -> list:
    if isinstance(v, list):
        return [str(item) for item in v]
    return []
