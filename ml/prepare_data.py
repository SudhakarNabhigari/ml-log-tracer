"""
Stage 2 & 3: Data Collection & Dataset Inspection for LOG TRACER.

Primary Check:
  - LogHub HDFS_2k.log_structured.csv (https://github.com/logpai/loghub/tree/master/HDFS)
    inspected: 2,000 rows, no per-record Label column (HDFS_v1 labels are per-BlockId
    trace in anomaly_label.csv, unsuitable for single-record PDF log classification).
Verified Alternative Used:
  - LogHub BGL (Blue Gene/L) Dataset from Zenodo / LogPAI LogHub
    Source: https://zenodo.org/records/8196385/files/BGL.zip (4,747,963 raw records)
    Citation: Oliner & Stearley (DSN 2007); Zhu et al. (ISSRE 2023, Loghub).
    Deterministic uniform stride (every 200th line) yields 23,740 genuine records
    spanning the entire collection window with real anomalies, severities, and
    malformed lines for authentic data cleaning.
"""

import csv
import json
import os
import urllib.request
import zipfile
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_CSV_PATH = os.path.join(DATA_DIR, "bgl_raw_sample.csv")
INSPECTION_JSON_PATH = os.path.join(DATA_DIR, "dataset_inspection.json")
BGL_ZIP_TMP = "/tmp/BGL.zip"
BGL_ZENODO_URL = "https://zenodo.org/records/8196385/files/BGL.zip?download=1"
STRIDE = 200


def ensure_bgl_zip() -> str:
    if os.path.exists(BGL_ZIP_TMP) and os.path.getsize(BGL_ZIP_TMP) > 10_000_000:
        return BGL_ZIP_TMP
    os.makedirs(os.path.dirname(BGL_ZIP_TMP), exist_ok=True)
    print(f"Downloading LogHub BGL dataset from {BGL_ZENODO_URL} ...")
    urllib.request.urlretrieve(BGL_ZENODO_URL, BGL_ZIP_TMP)
    return BGL_ZIP_TMP


def extract_bgl_sample() -> dict:
    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = ensure_bgl_zip()

    columns = [
        "LineId",
        "Label",
        "Timestamp",
        "Date",
        "Node",
        "Time",
        "NodeRepeat",
        "Type",
        "Component",
        "Level",
        "Content",
    ]

    total_source_lines = 0
    sampled_rows = []
    malformed_count = 0

    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("BGL.log") as f:
            for idx, raw_line in enumerate(f):
                total_source_lines += 1
                if idx % STRIDE != 0:
                    continue
                text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                parts = text.split(None, 9)
                if len(parts) < 10:
                    malformed_count += 1
                    # Preserve partial fields with empty strings so cleaning stage handles missing values explicitly
                    padded = parts + [""] * (10 - len(parts))
                    row = [idx + 1] + padded
                else:
                    row = [idx + 1] + parts
                sampled_rows.append(row)

    with open(RAW_CSV_PATH, "w", newline="", encoding="utf-8") as out_f:
        writer = csv.writer(out_f)
        writer.writerow(columns)
        writer.writerows(sampled_rows)

    # Inspect raw dataset statistics
    missing_per_col = {col: 0 for col in columns}
    label_counter = Counter()
    binary_counter = Counter()
    level_counter = Counter()
    component_counter = Counter()
    seen_full_rows = set()
    seen_content = set()
    exact_duplicates = 0
    content_duplicates = 0

    for row in sampled_rows:
        row_dict = dict(zip(columns, row))
        for col in columns:
            val = str(row_dict[col]).strip()
            if val == "":
                missing_per_col[col] += 1

        lbl = str(row_dict["Label"]).strip()
        label_counter[lbl if lbl else "<MISSING>"] += 1
        if lbl == "-":
            binary_counter["NORMAL"] += 1
        elif lbl != "":
            binary_counter["ANOMALY"] += 1
        else:
            binary_counter["MISSING"] += 1

        lvl = str(row_dict["Level"]).strip() or "<MISSING>"
        level_counter[lvl] += 1

        comp = str(row_dict["Component"]).strip() or "<MISSING>"
        component_counter[comp] += 1

        row_sig = tuple(row[1:])  # excluding LineId
        if row_sig in seen_full_rows:
            exact_duplicates += 1
        else:
            seen_full_rows.add(row_sig)

        content_val = str(row_dict["Content"]).strip()
        if content_val in seen_content:
            content_duplicates += 1
        else:
            seen_content.add(content_val)

    inspection = {
        "dataset_selection_note": (
            "LogHub HDFS_2k was inspected first but contains no per-record Label column, "
            "and HDFS_v1 anomaly_label.csv assigns labels at the block-trace level (BlockId) "
            "rather than individual log records. Because Log Tracer classifies individual log "
            "records extracted from uploaded server log PDFs, LogHub BGL (Blue Gene/L) was "
            "selected as the verified LogHub alternative because every record carries an "
            "explicit ground-truth NORMAL ('-') or ANOMALY alert label."
        ),
        "source_name": "LogHub BGL (Blue Gene/L Supercomputer System Logs)",
        "source_url": "https://zenodo.org/records/8196385/files/BGL.zip",
        "loghub_repo": "https://github.com/logpai/loghub/tree/master/BGL",
        "total_source_lines": total_source_lines,
        "sampling_strategy": f"Deterministic uniform stride (1 in {STRIDE} lines across full BGL.log)",
        "raw_record_count": len(sampled_rows),
        "malformed_incomplete_lines": malformed_count,
        "columns": columns,
        "missing_values_per_column": missing_per_col,
        "exact_row_duplicates": exact_duplicates,
        "duplicate_message_contents": content_duplicates,
        "binary_label_distribution": dict(binary_counter),
        "top_alert_labels": dict(label_counter.most_common(15)),
        "severity_distribution": dict(level_counter),
        "component_distribution": dict(component_counter.most_common(10)),
    }

    with open(INSPECTION_JSON_PATH, "w", encoding="utf-8") as jf:
        json.dump(inspection, jf, indent=2)

    print("Saved raw sample to:", RAW_CSV_PATH)
    print("Dataset inspection summary:")
    print(json.dumps(inspection, indent=2))
    return inspection


if __name__ == "__main__":
    extract_bgl_sample()
