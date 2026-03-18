# Financial Spreading + Comps Agent

Upload a 10-K PDF and receive structured financial statements + a comparable companies table in under 60 seconds.

**Powered by:** Claude claude-sonnet-4-6 (Anthropic) + SEC EDGAR REST APIs + yfinance

---

## What it does

| Before | After |
|--------|-------|
| 2–4 hours manually spreading 10-K into Excel | ~45 seconds |
| 3–4 hours populating comps table from CapIQ | ~45 seconds |
| Error-prone transcription | Directly from SEC filing + AI validation |

### Output
- **Spread Financials** — IS, BS, CF normalized to millions USD across LTM + 3 prior fiscal years
- **Comps Table** — 5–10 comparable public companies (same SIC) with EV, LTM financials, and trading multiples (EV/Revenue, EV/EBITDA, EV/EBIT, P/E)
- **CSV Export** — Two-section spreadsheet ready for Excel

---

## Quick Start

```bash
# 1. Clone and navigate
git clone <repo> && cd EmailstoCSV

# 2. Create virtual environment
python3.11 -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure
cp .env.example .env
# Edit .env — set ANTHROPIC_API_KEY and EDGAR_USER_AGENT

# 5. Run
uvicorn main:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000) and upload a 10-K PDF.

---

## Architecture

```
EmailstoCSV/
├── main.py          # FastAPI app: POST /api/spread, GET /api/export/csv
├── extractor.py     # PDF → cleaned text sections (pdfplumber + section isolation)
├── spreader.py      # Claude API: text → structured JSON financials
├── comps.py         # SEC EDGAR XBRL + yfinance → CompsTable
├── models.py        # Dataclasses: AnnualFinancials, SpreadFinancials, CompsTable
├── utils.py         # Number normalization, CSV export
├── static/
│   └── index.html   # Single-file UI (Tailwind CDN, no build step)
├── requirements.txt
└── .env.example
```

### Processing pipeline

```
PDF upload
  → extractor.py  (pdfplumber section isolation, pre-cleaning)
  → spreader.py   (Claude claude-sonnet-4-6, temperature=0, structured JSON)
  → comps.py      (EDGAR SIC lookup → peer list → XBRL financials → yfinance EV)
  → JSON response + CSV export
```

**Timing budget:** PDF 2–5s · Claude 10–20s · EDGAR concurrent 8–15s · yfinance 3–5s → **total 25–47s**

---

## API

### `POST /api/spread`
Upload a PDF and run the full pipeline.

**Form fields:**
| Field | Type | Default | Description |
|---|---|---|---|
| `file` | File | required | 10-K PDF (max 50 MB) |
| `include_comps` | bool | `true` | Whether to fetch comparable companies |
| `max_comps` | int | `10` | Max comparable companies to return |

**Response:** `CompsTable` JSON with `_meta.session_id` for CSV export.

### `GET /api/export/csv?session_id=<id>`
Download the spread + comps as a two-section CSV.

### `GET /health`
Returns `{"status": "ok", "api_key_set": true/false}`.

---

## Data confidence

Each period in the spread carries a `source_confidence` field:

| Value | Meaning | UI color |
|---|---|---|
| `high` | Value explicitly stated in financial statements | White |
| `medium` | Calculated or derived (e.g., EBITDA = EBIT + D&A) | Yellow |
| `low` | Uncertain or could not be reconciled | Red |

Always verify `medium` and `low` confidence cells against the source filing.

---

## Key design decisions

- **pdfplumber over naive text extraction** — preserves table column alignment; critical for financial statements
- **Section isolation** — only sends the 3 financial statement sections to Claude (~10% of full document), reducing tokens and latency by ~90%
- **`temperature=0` for Claude** — determinism over creativity; financial extraction is not creative work
- **`asyncio.gather` with `return_exceptions=True`** — one EDGAR timeout does not kill the entire response
- **Size filter (10%–1000% of subject revenue)** — prevents Fortune 500 contaminating small-cap comps
- **EDGAR as data source** — every number traces directly to an SEC filing, providing an audit-ready citation trail

---

## Requirements

- Python 3.11+
- `ANTHROPIC_API_KEY` — get one at [console.anthropic.com](https://console.anthropic.com)
- SEC EDGAR User-Agent (your real email — SEC requirement, not enforced but courteous)

---

## Limitations (MVP)

- **Scanned PDFs** — pdfplumber returns empty text; use OCR (Adobe Acrobat, PDF24) first
- **Non-GAAP EBITDA** — uses EBIT + D&A proxy when EBITDA is not stated on the face of the IS
- **Private company comps** — EDGAR only has public company data; SIC-based comps require the subject's SIC code
- **Market data lag** — yfinance prices are delayed ~15 minutes

---

## License

MIT © 2026 zhusain1-bit
