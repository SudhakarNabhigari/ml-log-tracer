"""
FastAPI Backend for LOG TRACER — ML Intelligent Log Analysis System.

Provides endpoints for:
  - Health status
  - Model information & performance metrics (EDA, comparison, CV, tuning, ensemble, diversity, explainability, error analysis)
  - PDF text extraction (pypdf + Tesseract OCR fallback for scanned PDFs)
  - ML inference on extracted log records using persisted Joblib pipeline
  - Analysis history persistence in SQLite
  - Downloadable PDF & CSV reports
"""

import io
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
import pypdf
import pytesseract
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pdf2image import convert_from_bytes
from pydantic import BaseModel, Field

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.report_generator import (
    generate_csv_report,
    generate_pdf_report,
    generate_sample_log_pdf,
)
from ml.features import explain_record_signals, parse_raw_log_line

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
PIPELINE_PATH = os.path.join(MODELS_DIR, "log_tracer_pipeline.joblib")
ARTIFACTS_PATH = os.path.join(MODELS_DIR, "model_artifacts.json")
DB_PATH = os.path.join(PROJECT_ROOT, "data", "log_tracer.db")

MAX_PDF_BYTES = 15 * 1024 * 1024  # 15 MB upload limit
MAX_LOG_RECORDS = 5000

app = FastAPI(title="LOG TRACER API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            file_size_bytes INTEGER NOT NULL,
            extraction_method TEXT NOT NULL,
            page_count INTEGER NOT NULL,
            total_records INTEGER NOT NULL,
            normal_count INTEGER NOT NULL,
            anomaly_count INTEGER NOT NULL,
            anomaly_percentage REAL NOT NULL,
            model_name TEXT NOT NULL,
            model_version TEXT NOT NULL,
            created_at TEXT NOT NULL,
            records_json TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


# Load model pipeline and artifacts at startup (never retrained per upload)
if not os.path.exists(PIPELINE_PATH) or not os.path.exists(ARTIFACTS_PATH):
    raise RuntimeError(
        "Trained model pipeline not found. Run 'python3 ml/train.py' before starting the backend."
    )

MODEL_PIPELINE = joblib.load(PIPELINE_PATH)
with open(ARTIFACTS_PATH, "r", encoding="utf-8") as af:
    MODEL_ARTIFACTS = json.load(af)


def sanitize_filename(name: Optional[str]) -> str:
    base = os.path.basename(name or "uploaded_logs.pdf")
    cleaned = re.sub(r"[^a-zA-Z0-9._\- ]", "_", base).strip()
    return cleaned or "uploaded_logs.pdf"


def extract_text_from_pdf(pdf_bytes: bytes) -> Dict[str, Any]:
    if not pdf_bytes or len(pdf_bytes) < 8:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
    if not pdf_bytes.lstrip()[:5].startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Unsupported file format. Please upload a valid PDF document.")

    try:
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        if reader.is_encrypted:
            raise HTTPException(status_code=400, detail="Encrypted/password-protected PDFs are not supported.")
        page_count = len(reader.pages)
        if page_count == 0:
            raise HTTPException(status_code=400, detail="The uploaded PDF contains zero pages.")

        extracted_pages: List[str] = []
        for page in reader.pages:
            txt = page.extract_text() or ""
            extracted_pages.append(txt)
        combined_text = "\n".join(extracted_pages).strip()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Corrupted or unreadable PDF file: {exc}")

    extraction_method = "text"
    # OCR fallback for scanned / image-based PDFs
    if len(combined_text) < 20:
        try:
            images = convert_from_bytes(pdf_bytes, dpi=200, first_page=1, last_page=min(page_count, 10))
            ocr_texts = [pytesseract.image_to_string(img) for img in images]
            ocr_combined = "\n".join(ocr_texts).strip()
            if len(ocr_combined) >= 10:
                combined_text = ocr_combined
                extraction_method = "ocr"
        except Exception as ocr_exc:
            raise HTTPException(
                status_code=422,
                detail=f"No selectable text found and OCR extraction failed: {ocr_exc}",
            )

    if not combined_text:
        raise HTTPException(
            status_code=422,
            detail="No readable log text could be extracted from this PDF (even after OCR).",
        )

    # Identify individual log records cleanly and merge wrapped PDF continuation lines
    raw_lines = [ln.strip() for ln in combined_text.splitlines() if ln.strip()]
    filtered_lines: List[str] = []
    for ln in raw_lines:
        if re.match(r"^(page\s+\d+(\s+of\s+\d+)?|\d+/\d+)$", ln, re.IGNORECASE):
            continue
        if len(ln) < 4:
            continue
        filtered_lines.append(ln)

    record_start_re = re.compile(
        r"^(?:"
        r"(?:[-A-Z0-9_]+\s+)?\d{9,11}\s+\d{4}\.\d{2}\.\d{2}\b|"
        r"\d{4}[-./]\d{2}[-./]\d{2}[T\s-]\d{2}[:.]\d{2}[:.]\d{2}|"
        r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\b|"
        r"\d{6}\s+\d{6}\s+\d+\s+(?:INFO|WARN|WARNING|ERROR|FATAL)\b|"
        r"\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b|"
        r"\[?(?:INFO|WARN|WARNING|ERROR|ERR|FATAL|CRITICAL|SEVERE|DEBUG|TRACE|FAILURE)\]?(?:\s|:|\])"
        r")"
    )

    header_matches = sum(1 for ln in filtered_lines if record_start_re.match(ln))
    log_lines: List[str] = []
    if header_matches >= max(1, int(len(filtered_lines) * 0.25)):
        for ln in filtered_lines:
            if record_start_re.match(ln):
                log_lines.append(ln)
            elif log_lines:
                # Wrapped continuation of the active log record
                log_lines[-1] = f"{log_lines[-1]} {ln}"
    else:
        log_lines = [ln for ln in filtered_lines if len(ln) >= 6]

    if not log_lines:
        raise HTTPException(
            status_code=422,
            detail="Text was extracted, but no valid log records were identified.",
        )

    if len(log_lines) > MAX_LOG_RECORDS:
        log_lines = log_lines[:MAX_LOG_RECORDS]

    parsed_records = [parse_raw_log_line(ln) for ln in log_lines]
    return {
        "page_count": page_count,
        "extraction_method": extraction_method,
        "record_count": len(parsed_records),
        "records": parsed_records,
    }


def run_inference(parsed_records: List[Dict[str, str]]) -> Dict[str, Any]:
    df = pd.DataFrame(parsed_records)[["Level", "Component", "Time", "Content", "RawLine"]]
    preds = MODEL_PIPELINE.predict(df)
    probs = MODEL_PIPELINE.predict_proba(df)

    results: List[Dict[str, Any]] = []
    normal_count = 0
    anomaly_count = 0

    for idx, rec in enumerate(parsed_records):
        pred_int = int(preds[idx])
        anom_prob = float(probs[idx][1])
        norm_prob = float(probs[idx][0])
        label = "ANOMALY" if pred_int == 1 else "NORMAL"
        confidence = anom_prob if pred_int == 1 else norm_prob
        if pred_int == 1:
            anomaly_count += 1
        else:
            normal_count += 1

        results.append(
            {
                "record_index": idx + 1,
                "raw_line": rec["RawLine"],
                "level": rec["Level"],
                "component": rec["Component"],
                "time_str": rec["Time"],
                "content": rec["Content"],
                "predicted_label": label,
                "is_prediction": True,
                "ground_truth_verified": False,
                "anomaly_probability": round(anom_prob, 4),
                "confidence": round(confidence, 4),
                "evidence": explain_record_signals(rec),
            }
        )

    total = len(results)
    anomaly_pct = round((anomaly_count / total) * 100.0, 2) if total > 0 else 0.0
    return {
        "total_records": total,
        "normal_count": normal_count,
        "anomaly_count": anomaly_count,
        "anomaly_percentage": anomaly_pct,
        "records": results,
    }


class PredictPayload(BaseModel):
    lines: List[str] = Field(..., min_length=1, max_length=5000)


@app.get("/health")
@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": MODEL_PIPELINE is not None,
        "model_name": MODEL_ARTIFACTS["model_info"]["model_name"],
        "model_version": MODEL_ARTIFACTS["model_info"]["model_version"],
    }


@app.get("/model-info")
@app.get("/api/model-info")
def get_model_info():
    return {
        "model_info": MODEL_ARTIFACTS["model_info"],
        "dataset_inspection": MODEL_ARTIFACTS["dataset_inspection"],
    }


@app.get("/model-performance")
@app.get("/api/model-performance")
def get_model_performance():
    return MODEL_ARTIFACTS


@app.post("/extract-pdf")
@app.post("/api/extract-pdf")
async def extract_pdf_endpoint(file: UploadFile = File(...)):
    filename = sanitize_filename(file.filename)
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")
    pdf_bytes = await file.read()
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF file exceeds the 15 MB size limit.")
    extracted = extract_text_from_pdf(pdf_bytes)
    return {"filename": filename, **extracted}


@app.post("/predict")
@app.post("/api/predict")
def predict_records_endpoint(payload: PredictPayload):
    cleaned = [ln.strip() for ln in payload.lines if ln.strip()]
    if not cleaned:
        raise HTTPException(status_code=400, detail="No non-empty log lines provided.")
    parsed = [parse_raw_log_line(ln) for ln in cleaned]
    inference = run_inference(parsed)
    return {
        "model_name": MODEL_ARTIFACTS["model_info"]["model_name"],
        "model_version": MODEL_ARTIFACTS["model_info"]["model_version"],
        **inference,
    }


@app.post("/api/analyze-pdf")
async def analyze_pdf_endpoint(file: UploadFile = File(...)):
    filename = sanitize_filename(file.filename)
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")
    pdf_bytes = await file.read()
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF file exceeds the 15 MB size limit.")

    extracted = extract_text_from_pdf(pdf_bytes)
    inference = run_inference(extracted["records"])

    model_info = MODEL_ARTIFACTS["model_info"]
    created_at = datetime.now(timezone.utc).isoformat()

    conn = get_db()
    try:
        cur = conn.execute(
            """
            INSERT INTO analyses (
                filename, file_size_bytes, extraction_method, page_count,
                total_records, normal_count, anomaly_count, anomaly_percentage,
                model_name, model_version, created_at, records_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                len(pdf_bytes),
                extracted["extraction_method"],
                extracted["page_count"],
                inference["total_records"],
                inference["normal_count"],
                inference["anomaly_count"],
                inference["anomaly_percentage"],
                model_info["model_name"],
                model_info["model_version"],
                created_at,
                json.dumps(inference["records"]),
            ),
        )
        conn.commit()
        analysis_id = cur.lastrowid
    finally:
        conn.close()

    return {
        "analysis_id": analysis_id,
        "filename": filename,
        "file_size_bytes": len(pdf_bytes),
        "extraction_method": extracted["extraction_method"],
        "page_count": extracted["page_count"],
        "model_name": model_info["model_name"],
        "model_version": model_info["model_version"],
        "created_at": created_at,
        **inference,
    }


@app.get("/api/history")
def get_analysis_history():
    conn = get_db()
    try:
        rows = conn.execute(
            """
            SELECT id, filename, file_size_bytes, extraction_method, page_count,
                   total_records, normal_count, anomaly_count, anomaly_percentage,
                   model_name, model_version, created_at
            FROM analyses
            ORDER BY id DESC
            """
        ).fetchall()
    finally:
        conn.close()

    history = [dict(r) for r in rows]
    overview = {
        "total_uploaded_files": len(history),
        "total_processed_records": sum(h["total_records"] for h in history),
        "total_normal_count": sum(h["normal_count"] for h in history),
        "total_anomaly_count": sum(h["anomaly_count"] for h in history),
    }
    return {"overview": overview, "history": history}


@app.get("/api/history/{analysis_id}")
def get_analysis_detail(analysis_id: int):
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    finally:
        conn.close()

    if row is None:
        raise HTTPException(status_code=404, detail="Analysis record not found.")

    item = dict(row)
    records = json.loads(item.pop("records_json"))
    item["records"] = records
    return item


@app.get("/api/reports/{analysis_id}/csv")
def download_csv_report(analysis_id: int):
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    finally:
        conn.close()

    if row is None:
        raise HTTPException(status_code=404, detail="Analysis record not found.")

    item = dict(row)
    records = json.loads(item.pop("records_json"))
    csv_bytes = generate_csv_report(item, records)
    safe_base = os.path.splitext(sanitize_filename(item["filename"]))[0]
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_base}_log_tracer_results.csv"'},
    )


@app.get("/api/reports/{analysis_id}/pdf")
def download_pdf_report(analysis_id: int):
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    finally:
        conn.close()

    if row is None:
        raise HTTPException(status_code=404, detail="Analysis record not found.")

    item = dict(row)
    records = json.loads(item.pop("records_json"))
    pdf_bytes = generate_pdf_report(item, records, MODEL_ARTIFACTS)
    safe_base = os.path.splitext(sanitize_filename(item["filename"]))[0]
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_base}_log_tracer_report.pdf"'},
    )


@app.get("/api/sample-pdf")
def download_sample_pdf():
    pdf_bytes = generate_sample_log_pdf()
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="sample_server_logs.pdf"'},
    )
