"""
Financial Spreading + Comps Agent — FastAPI application.

Routes:
  GET  /               → Serves the upload UI (static/index.html)
  GET  /health         → Health check
  POST /api/spread     → Main pipeline: PDF → CompsTable JSON
  GET  /api/export/csv → Download CompsTable as CSV
"""

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from comps import build_comps_table
from extractor import extract_financial_sections
from models import CompsError, ExtractionError, SpreadingError
from spreader import spread_financials
from utils import current_timestamp, export_comps_table_to_csv

# ── Configuration ──────────────────────────────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))
DEFAULT_MAX_COMPS = int(os.getenv("MAX_COMPS", "10"))

# In-memory session store for CSV export (keyed by job_id)
# In production: replace with Redis or DB-backed store
_session_store: dict[str, dict] = {}

# ── App lifecycle ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not ANTHROPIC_API_KEY:
        logger.warning(
            "ANTHROPIC_API_KEY not set — spreading will fail. "
            "Set it in .env or environment."
        )
    logger.info("Financial Spreading + Comps Agent starting up")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Financial Spreading + Comps Agent",
    description=(
        "Upload a 10-K PDF and get structured financials + "
        "comparable companies table in under 60 seconds."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# Serve static files (the UI)
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_ui():
    """Serve the single-page upload UI."""
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "api_key_set": bool(ANTHROPIC_API_KEY),
        "timestamp": current_timestamp(),
    }


@app.post("/api/spread")
async def spread_document(
    file: UploadFile = File(..., description="10-K or proxy PDF"),
    include_comps: bool = Form(default=True, description="Include comparable companies table"),
    max_comps: int = Form(default=DEFAULT_MAX_COMPS, description="Max comparable companies"),
):
    """
    Main endpoint: upload a PDF, receive structured financials + comps table.

    Processing pipeline:
      1. Validate and read PDF bytes
      2. Extract financial statement sections (thread pool — pdfplumber is sync)
      3. Call Claude to structure the financials
      4. (Optional) Fetch comparable companies from SEC EDGAR + yfinance
      5. Return CompsTable as JSON

    Returns:
        JSON with the full CompsTable, including subject spread and comps.
        A session ID is included for subsequent CSV export requests.
    """
    start_time = asyncio.get_event_loop().time()

    # ── Validate upload ────────────────────────────────────────────────────────
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    pdf_bytes = await file.read()
    size_mb = len(pdf_bytes) / (1024 * 1024)

    if size_mb > MAX_UPLOAD_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f} MB). Maximum allowed: {MAX_UPLOAD_SIZE_MB} MB.",
        )

    if len(pdf_bytes) < 1024:
        raise HTTPException(status_code=400, detail="Uploaded file appears to be empty or corrupt.")

    logger.info(
        "Processing upload: %s (%.1f MB, include_comps=%s)",
        file.filename,
        size_mb,
        include_comps,
    )

    # ── Step 1: PDF extraction (run in thread pool — pdfplumber is sync) ───────
    loop = asyncio.get_event_loop()
    try:
        extracted = await loop.run_in_executor(
            None,
            extract_financial_sections,
            pdf_bytes,
        )
    except ExtractionError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error("PDF extraction error: %s", e)
        raise HTTPException(status_code=500, detail=f"PDF extraction failed: {e}")

    t_extracted = asyncio.get_event_loop().time()
    logger.info("PDF extraction complete in %.1fs", t_extracted - start_time)

    # ── Step 2: Claude spreading ───────────────────────────────────────────────
    if not ANTHROPIC_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="ANTHROPIC_API_KEY is not configured. Please set it in the .env file.",
        )

    client = anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY)

    try:
        spread = await spread_financials(extracted, client)
    except SpreadingError as e:
        raise HTTPException(status_code=422, detail=f"Financial spreading failed: {e}")
    except anthropic.APIStatusError as e:
        logger.error("Anthropic API error: %s", e)
        raise HTTPException(
            status_code=502,
            detail=f"Claude API error: {e.message}",
        )
    except Exception as e:
        logger.error("Spreading error: %s", e)
        raise HTTPException(status_code=500, detail=f"Spreading failed unexpectedly: {e}")

    t_spread = asyncio.get_event_loop().time()
    logger.info("Spreading complete in %.1fs", t_spread - t_extracted)

    # ── Step 3: Comparable companies (optional) ────────────────────────────────
    comps_table = None
    if include_comps:
        try:
            comps_table = await build_comps_table(spread, max_comps=max_comps)
        except CompsError as e:
            logger.warning("Comps build failed (non-fatal): %s", e)
            # Degrade gracefully — return spread without comps
            from models import CompsTable
            comps_table = _make_comps_table_no_comps(spread, warning=str(e))
        except Exception as e:
            logger.warning("Comps build unexpected error (non-fatal): %s", e)
            from models import CompsTable
            comps_table = _make_comps_table_no_comps(spread, warning=str(e))
    else:
        from models import CompsTable
        comps_table = _make_comps_table_no_comps(spread, warning="Comps disabled by request.")

    t_comps = asyncio.get_event_loop().time()
    total_time = t_comps - start_time
    logger.info(
        "Pipeline complete in %.1fs — %d comps | %s",
        total_time,
        comps_table.comps_count(),
        spread.company_name,
    )

    # ── Step 4: Store result for CSV export ────────────────────────────────────
    import uuid
    session_id = str(uuid.uuid4())
    _session_store[session_id] = {
        "comps_table": comps_table,
        "filename": file.filename,
    }

    # Cap session store size
    if len(_session_store) > 200:
        oldest_key = next(iter(_session_store))
        del _session_store[oldest_key]

    # ── Return JSON response ───────────────────────────────────────────────────
    response_data = comps_table.to_dict()
    response_data["_meta"] = {
        "session_id": session_id,
        "processing_time_seconds": round(total_time, 1),
        "filename": file.filename,
        "comps_count": comps_table.comps_count(),
    }

    return JSONResponse(content=response_data)


@app.get("/api/export/csv")
async def export_csv(session_id: str):
    """
    Download the CompsTable as CSV for a previously processed document.

    Query param:
        session_id: returned by POST /api/spread
    """
    if session_id not in _session_store:
        raise HTTPException(
            status_code=404,
            detail="Session not found. Please upload and process a document first.",
        )

    session = _session_store[session_id]
    comps_table = session["comps_table"]
    original_filename = session.get("filename", "document.pdf")
    base_name = original_filename.rsplit(".", 1)[0]

    csv_content = export_comps_table_to_csv(comps_table)

    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{base_name}_spread_comps.csv"'
        },
    )


# ── Internal helpers ───────────────────────────────────────────────────────────

def _make_comps_table_no_comps(spread, warning: str = ""):
    from models import CompsTable
    return CompsTable(
        subject=spread,
        comparables=[],
        sic_code_used=spread.sic_code,
        generated_at=current_timestamp(),
        warnings=[warning] if warning else [],
    )


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
