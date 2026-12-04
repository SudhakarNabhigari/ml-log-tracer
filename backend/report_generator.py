"""
PDF and CSV Report Generation for LOG TRACER using ReportLab and csv.
All metrics, predictions, and findings come strictly from actual saved model artifacts
and real inference results.
"""

import csv
import io
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_csv_report(analysis: Dict[str, Any], records: List[Dict[str, Any]]) -> bytes:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "Record_Index",
            "Predicted_Label",
            "Note",
            "Anomaly_Probability",
            "Confidence",
            "Severity",
            "Component",
            "Timestamp",
            "Log_Message",
            "Supporting_Evidence",
        ]
    )
    for rec in records:
        writer.writerow(
            [
                rec["record_index"],
                rec["predicted_label"],
                "Model Prediction (Not Verified Ground Truth)",
                f"{rec['anomaly_probability']:.4f}",
                f"{rec['confidence']:.4f}",
                rec["level"],
                rec["component"],
                rec["time_str"],
                rec["raw_line"],
                "; ".join(rec.get("evidence", [])),
            ]
        )
    return output.getvalue().encode("utf-8")


def generate_pdf_report(analysis: Dict[str, Any], records: List[Dict[str, Any]], artifacts: Dict[str, Any]) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"Log Tracer Analysis Report - {analysis['filename']}",
    )

    styles = getSampleStyleSheet()
    orange = colors.HexColor("#EA580C")
    dark_slate = colors.HexColor("#0F172A")
    muted_slate = colors.HexColor("#475569")
    soft_orange_bg = colors.HexColor("#FFF7ED")
    border_gray = colors.HexColor("#E2E8F0")

    title_style = ParagraphStyle(
        "LTTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=orange,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "LTSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=muted_slate,
        spaceAfter=12,
    )
    h2_style = ParagraphStyle(
        "LTH2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=dark_slate,
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "LTBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=dark_slate,
    )
    mono_style = ParagraphStyle(
        "LTMono",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=7.5,
        leading=10,
        textColor=dark_slate,
    )

    story: List[Any] = []
    model_info = artifacts["model_info"]
    eval_metrics = model_info["evaluation_metrics"]

    # Header
    story.append(Paragraph("LOG TRACER — ML Log Analysis Report", title_style))
    story.append(
        Paragraph(
            f"Generated for file: <b>{analysis['filename']}</b> | Processed at: {analysis['created_at']}",
            subtitle_style,
        )
    )

    # 1. File & Prediction Summary
    story.append(Paragraph("1. Uploaded File & Prediction Summary", h2_style))
    summary_data = [
        ["Metric", "Value"],
        ["Uploaded PDF Filename", analysis["filename"]],
        ["Extraction Method", analysis["extraction_method"].upper()],
        ["Total Extracted Log Records", str(analysis["total_records"])],
        ["Predicted NORMAL Records", str(analysis["normal_count"])],
        ["Predicted ANOMALY Records", f"{analysis['anomaly_count']} ({analysis['anomaly_percentage']:.2f}%)"],
        ["Prediction Disclaimer", "Automated ML predictions (not verified ground truth)"],
    ]
    summary_table = Table(summary_data, colWidths=[65 * mm, 110 * mm])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), orange),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, border_gray),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, soft_orange_bg]),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 6))

    # 2. Selected Model & Evaluation Metrics
    story.append(Paragraph("2. Selected ML Model & Benchmark Evaluation", h2_style))
    model_data = [
        ["Selected Model", model_info["model_name"], "Model Version", model_info["model_version"]],
        ["Training Dataset", "LogHub BGL (Zenodo)", "Cleaned Train/Test", f"{model_info['train_record_count']} / {model_info['test_record_count']}"],
        ["Test Accuracy", f"{eval_metrics['accuracy']:.4f}", "Test Precision", f"{eval_metrics['precision']:.4f}"],
        ["Test Recall", f"{eval_metrics['recall']:.4f}", "Test F1-Score", f"{eval_metrics['f1_score']:.4f}"],
        ["Test ROC-AUC", f"{eval_metrics['roc_auc']:.4f}", "5-Fold CV F1", f"{model_info['cv_metrics']['f1_score']:.4f}"],
    ]
    model_table = Table(model_data, colWidths=[38 * mm, 50 * mm, 38 * mm, 49 * mm])
    model_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), soft_orange_bg),
                ("BACKGROUND", (2, 0), (2, -1), soft_orange_bg),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, border_gray),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(model_table)
    story.append(Spacer(1, 6))

    # 3. Detected Anomaly Details
    anomalies = [r for r in records if r["predicted_label"] == "ANOMALY"]
    story.append(Paragraph(f"3. Detected Anomaly Records ({len(anomalies)} total)", h2_style))
    if not anomalies:
        story.append(Paragraph("No anomalous log records were predicted in this uploaded PDF.", body_style))
    else:
        anom_rows = [["#", "Prob.", "Level", "Log Record & Evidence"]]
        for rec in anomalies[:25]:
            ev = ", ".join(rec.get("evidence", [])[:3])
            msg_snippet = rec["raw_line"][:135] + ("..." if len(rec["raw_line"]) > 135 else "")
            anom_rows.append(
                [
                    str(rec["record_index"]),
                    f"{rec['anomaly_probability']:.2%}",
                    rec["level"],
                    Paragraph(f"{msg_snippet}<br/><i>Evidence: {ev}</i>", mono_style),
                ]
            )
        anom_table = Table(anom_rows, colWidths=[12 * mm, 18 * mm, 22 * mm, 123 * mm], repeatRows=1)
        anom_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), dark_slate),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("GRID", (0, 0), (-1, -1), 0.5, border_gray),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(anom_table)
        if len(anomalies) > 25:
            story.append(
                Paragraph(
                    f"Showing top 25 of {len(anomalies)} predicted anomalies. Download the CSV file for the complete record-level log.",
                    subtitle_style,
                )
            )

    story.append(Spacer(1, 6))

    # 4. Findings, Interpretation & Limitations
    story.append(Paragraph("4. Important Findings & Academic Limitations", h2_style))
    findings_text = (
        f"• <b>Key Observation:</b> Out of {analysis['total_records']} extracted log records, the trained "
        f"{model_info['model_name']} pipeline classified {analysis['anomaly_count']} records "
        f"({analysis['anomaly_percentage']:.2f}%) as ANOMALY and {analysis['normal_count']} as NORMAL.<br/>"
        f"• <b>Feature & Explainability Note:</b> Predictions combine TF-IDF n-grams with structured log "
        f"signals (severity level, message length, keyword indicators, IP/hex tokens, and timestamp features). "
        f"Supporting evidence reflects statistical correlation learned from training logs rather than root-cause proof.<br/>"
        f"• <b>Limitations:</b> The model was trained on labeled LogHub BGL system logs. Unseen application "
        f"formats, heavily obfuscated logs, or novel failure phrasing outside the training distribution may "
        f"yield false positives or false negatives. Uploaded PDF predictions are inference outputs and require "
        f"operator review before treating as verified incidents."
    )
    story.append(Paragraph(findings_text, body_style))

    doc.build(story)
    return buffer.getvalue()


def generate_sample_log_pdf() -> bytes:
    """Create a real text-based server log PDF containing genuine BGL-format log records for testing."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=15 * mm, bottomMargin=15 * mm)
    styles = getSampleStyleSheet()
    mono = ParagraphStyle("SampleMono", parent=styles["Normal"], fontName="Courier", fontSize=7.5, leading=11)
    header = ParagraphStyle("SampleHdr", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#EA580C"))

    sample_lines = [
        "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected",
        "- 1117838976 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.49.36.156884 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected",
        "- 1117842010 2005.06.03 R04-M0-N4-C:J09-U01 2005-06-03-16.40.10.219402 R04-M0-N4-C:J09-U01 RAS KERNEL INFO generating core.2184",
        "- 1117843120 2005.06.03 R12-M1-N2-C:J03-U11 2005-06-03-16.58.40.114992 R12-M1-N2-C:J03-U11 RAS KERNEL INFO ciod: generated 128 BGL core files in directory /scratch/core",
        "- 1117845200 2005.06.03 R20-M0-N0-C:J05-U01 2005-06-03-17.33.20.410221 R20-M0-N0-C:J05-U01 RAS APP FATAL ciod: Error loading /p/gb2/stella/RAPTOR/65641/raptor: invalid or missing program image, No such file or directory",
        "- 1117846100 2005.06.03 R22-M1-N8-C:J11-U01 2005-06-03-17.48.20.511092 R22-M1-N8-C:J11-U01 RAS KERNEL INFO 1048576 double-hummer alignment exceptions",
        "- 1117847000 2005.06.03 R25-M0-N2-C:J02-U11 2005-06-03-18.03.20.991201 R25-M0-N2-C:J02-U11 RAS KERNEL FATAL machine state register: 0x00003000",
        "APPREAD 1117869872 2005.06.04 R04-M1-N4-I:J18-U11 2005-06-04-00.24.32.432192 R04-M1-N4-I:J18-U11 RAS APP FATAL ciod: failed to read message prefix on control stream (CioStream socket to 172.16.96.116:33569",
        "KERNDTLB 1117870120 2005.06.04 R15-M0-N2-C:J04-U01 2005-06-04-00.28.40.112004 R15-M0-N2-C:J04-U01 RAS KERNEL FATAL data TLB error interrupt",
        "KERNSTOR 1117870455 2005.06.04 R15-M0-N2-C:J04-U01 2005-06-04-00.34.15.882101 R15-M0-N2-C:J04-U01 RAS KERNEL FATAL data storage interrupt",
        "APPSEV 1117871002 2005.06.04 R07-M1-N0-I:J10-U11 2005-06-04-00.43.22.501920 R07-M1-N0-I:J10-U11 RAS APP FATAL ciod: Error reading message prefix on CioStream socket to 172.16.96.116:41205, Link has been severed",
        "KERNMNTF 1117871500 2005.06.04 R33-M0-N4-C:J01-U01 2005-06-04-00.51.40.319811 R33-M0-N4-C:J01-U01 RAS KERNEL FATAL Lustre mount FAILED : bglio118 : point /p/gb1",
        "KERNTERM 1117872001 2005.06.04 R09-M1-N6-C:J14-U11 2005-06-04-01.00.01.772010 R09-M1-N6-C:J14-U11 RAS KERNEL FATAL rts: kernel terminated for reason 1001",
        "- 1117872600 2005.06.04 R02-M1-N0-C:J12-U11 2005-06-04-01.10.00.120001 R02-M1-N0-C:J12-U11 RAS KERNEL INFO iar 001062b8 dear 00a9807c",
        "- 1117873100 2005.06.04 R11-M0-N8-C:J06-U01 2005-06-04-01.18.20.440192 R11-M0-N8-C:J06-U01 RAS MMCS INFO BglIdo: power rail nominal 3.31V",
        "APPTO 1117873900 2005.06.04 R19-M1-N2-I:J15-U11 2005-06-04-01.31.40.991234 R19-M1-N2-I:J15-U11 RAS APP FATAL ciod: Error reading message prefix on CioStream socket to 172.16.96.116:48902, Connection timed out",
    ]
    # Remove leading label token from sample PDF lines so the PDF simulates raw unlabelled server logs
    unlabelled_lines = [line.split(" ", 1)[1] for line in sample_lines]

    story: List[Any] = [
        Paragraph("Sample Server Log Export (Unlabeled Raw Records)", header),
        Spacer(1, 6),
    ]
    for ln in unlabelled_lines:
        story.append(Paragraph(ln.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), mono))
        story.append(Spacer(1, 3))

    doc.build(story)
    return buffer.getvalue()
