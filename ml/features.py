"""
Shared Preprocessing & Feature Engineering Pipeline for LOG TRACER.

Imported by both ml/train.py and backend/main.py so the exact same
cleaning, structured log feature extraction, and TF-IDF transformation
are applied at training time and during PDF log inference without data leakage.
"""

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

SEVERITY_MAP = {
    "DEBUG": 0,
    "TRACE": 0,
    "INFO": 1,
    "NOTICE": 1,
    "UNKNOWN": 1,
    "WARN": 2,
    "WARNING": 2,
    "ERROR": 3,
    "ERR": 3,
    "SEVERE": 4,
    "FAILURE": 4,
    "CRITICAL": 5,
    "FATAL": 5,
    "ALERT": 5,
    "EMERG": 5,
}

SUSPICIOUS_KEYWORDS = [
    ("error", r"\b(error|err)\b"),
    ("failed", r"\b(fail|failed|failure)\b"),
    ("interrupt", r"\b(interrupt|tlb|parity)\b"),
    ("severed", r"\b(severed|disconnected|broken|reset by peer)\b"),
    ("timeout", r"\b(timeout|timed out|unresponsive)\b"),
    ("exception", r"\b(exception|crash|panic|abort|terminated|killed)\b"),
    ("socket", r"\b(socket|ciostream|connection)\b"),
    ("invalid", r"\b(invalid|bad|corrupt|unrecognized|missing)\b"),
]


def clean_log_message(text: str) -> str:
    """Normalize variable tokens (IPs, hex addresses, numbers) while keeping log semantics."""
    if not isinstance(text, str):
        text = str(text or "")
    s = text.strip()
    s = re.sub(r"0x[0-9a-fA-F]+", " token_hex ", s)
    s = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", " token_ip ", s)
    s = re.sub(r"\b[0-9a-fA-F]{8,}\b", " token_hex ", s)
    s = re.sub(r"\b\d+\b", " token_num ", s)
    s = re.sub(r"[^a-zA-Z0-9_<>\s:/.\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def extract_hour_from_record(time_str: str, raw_line: str = "") -> Tuple[int, int]:
    """Extract hour (0-23) and availability flag (1/0) from timestamp strings."""
    candidates = [str(time_str or ""), str(raw_line or "")]
    for text in candidates:
        # BGL format: 2005-06-03-15.42.50.675872
        m_bgl = re.search(r"\d{4}-\d{2}-\d{2}-(\d{2})\.\d{2}\.\d{2}", text)
        if m_bgl:
            h = int(m_bgl.group(1))
            if 0 <= h <= 23:
                return h, 1
        # Standard HH:MM:SS
        m_hms = re.search(r"\b(\d{2}):(\d{2}):(\d{2})\b", text)
        if m_hms:
            h = int(m_hms.group(1))
            if 0 <= h <= 23:
                return h, 1
        # Compact HHMMSS (e.g. HDFS 203615)
        m_compact = re.search(r"\b(\d{2})(\d{2})(\d{2})\b", text)
        if m_compact:
            h = int(m_compact.group(1))
            mi = int(m_compact.group(2))
            se = int(m_compact.group(3))
            if 0 <= h <= 23 and 0 <= mi <= 59 and 0 <= se <= 59:
                return h, 1
    return 12, 0


def parse_raw_log_line(line: str) -> Dict[str, str]:
    """
    Parse an arbitrary server log line (BGL, syslog, Apache/HDFS-like, or generic)
    into structured fields matching the training dataframe schema.
    """
    raw = line.strip()
    level = "UNKNOWN"
    component = "UNKNOWN"
    time_str = ""
    content = raw

    # Try labeled BGL raw format: <Label> <Timestamp> <Date> <Node> <Time> <NodeRepeat> <Type> <Component> <Level> <Content>
    bgl_parts = raw.split(None, 9)
    if (
        len(bgl_parts) >= 10
        and re.match(r"^\d{9,11}$", bgl_parts[1])
        and re.match(r"^\d{4}\.\d{2}\.\d{2}$", bgl_parts[2])
    ):
        return {
            "Level": bgl_parts[8].upper(),
            "Component": bgl_parts[7].upper(),
            "Time": bgl_parts[4],
            "Content": bgl_parts[9],
            "RawLine": raw,
        }

    # Try unlabeled BGL raw format: <Timestamp> <Date> <Node> <Time> <NodeRepeat> <Type> <Component> <Level> <Content>
    bgl_unlabeled = raw.split(None, 8)
    if (
        len(bgl_unlabeled) >= 9
        and re.match(r"^\d{9,11}$", bgl_unlabeled[0])
        and re.match(r"^\d{4}\.\d{2}\.\d{2}$", bgl_unlabeled[1])
    ):
        return {
            "Level": bgl_unlabeled[7].upper(),
            "Component": bgl_unlabeled[6].upper(),
            "Time": bgl_unlabeled[3],
            "Content": bgl_unlabeled[8],
            "RawLine": raw,
        }

    # Try extracting severity level from general server log lines
    lvl_match = re.search(
        r"\b(FATAL|CRITICAL|SEVERE|FAILURE|ERROR|ERR|WARNING|WARN|INFO|NOTICE|DEBUG)\b",
        raw,
        re.IGNORECASE,
    )
    if lvl_match:
        level = lvl_match.group(1).upper()
        if level == "WARN":
            level = "WARNING"

    # Try extracting timestamp
    ts_match = re.search(
        r"(\d{4}-\d{2}-\d{2}[-T ]\d{2}[.:]\d{2}[.:]\d{2}(?:\.\d+)?|\b\d{2}:\d{2}:\d{2}\b)",
        raw,
    )
    if ts_match:
        time_str = ts_match.group(1)

    # Try extracting component tag like [KERNEL], dfs.DataNode, kernel:, APP:
    comp_match = re.search(
        r"\b(KERNEL|APP|MMCS|DISCOVERY|HARDWARE|MONITOR|LINKCARD|NETWORK|AUTH|SSHD|HTTPD|SYSTEM)\b",
        raw,
        re.IGNORECASE,
    )
    if comp_match:
        component = comp_match.group(1).upper()

    # Clean leading timestamp/level prefix from content when present so TF-IDF sees core message
    cleaned_content = raw
    if ts_match and cleaned_content.startswith(ts_match.group(0)):
        cleaned_content = cleaned_content[len(ts_match.group(0)) :].strip(" -:|")
    if lvl_match:
        cleaned_content = re.sub(
            rf"^[\[\(]?{re.escape(lvl_match.group(1))}[\]\)]?[\s:\-|]*",
            "",
            cleaned_content,
            flags=re.IGNORECASE,
        ).strip()

    if not cleaned_content:
        cleaned_content = raw

    return {
        "Level": level,
        "Component": component,
        "Time": time_str,
        "Content": cleaned_content,
        "RawLine": raw,
    }


def explain_record_signals(row: Dict[str, Any]) -> List[str]:
    """Generate human-readable evidence signals for why a log record looks suspicious or normal."""
    evidence: List[str] = []
    content = str(row.get("Content", ""))
    level = str(row.get("Level", "UNKNOWN")).upper()
    component = str(row.get("Component", "UNKNOWN")).upper()
    lower = content.lower()

    if level in {"FATAL", "CRITICAL", "SEVERE", "FAILURE", "ERROR"}:
        evidence.append(f"High severity level ({level})")
    elif level == "WARNING":
        evidence.append("Elevated severity level (WARNING)")

    for label, pattern in SUSPICIOUS_KEYWORDS:
        if re.search(pattern, lower):
            evidence.append(f"Contains '{label}' pattern")

    if re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", content):
        evidence.append("References IP/socket endpoint")

    if re.search(r"0x[0-9a-fA-F]+", content):
        evidence.append("Includes memory/hex register address")

    if len(content) > 120:
        evidence.append(f"Long diagnostic message ({len(content)} chars)")

    if component != "UNKNOWN":
        evidence.append(f"Component: {component}")

    if not evidence:
        evidence.append("Routine informational message structure")

    return evidence[:5]


class LogFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Leak-free scikit-learn transformer combining:
      1. TF-IDF n-gram features on cleaned log messages
      2. Structured numeric features (length, severity, keyword indicators,
         timestamp hour, training-corpus message frequency & repeat flags)
    """

    def __init__(self, max_tfidf_features: int = 500):
        self.max_tfidf_features = max_tfidf_features
        self.tfidf: Optional[TfidfVectorizer] = None
        self.scaler: Optional[StandardScaler] = None
        self.train_pattern_counts_: Counter = Counter()
        self.numeric_feature_names_: List[str] = [
            "msg_char_len",
            "msg_word_count",
            "digit_ratio",
            "punct_count",
            "severity_score",
            "is_fatal_or_critical",
            "is_error_or_severe",
            "is_info_level",
            "has_error_kw",
            "has_failed_kw",
            "has_interrupt_kw",
            "has_severed_kw",
            "has_timeout_kw",
            "has_exception_kw",
            "has_socket_kw",
            "has_invalid_kw",
            "has_ip_token",
            "has_hex_token",
            "hour_of_day",
            "has_timestamp",
            "is_off_hours",
            "is_kernel_component",
            "is_app_component",
            "train_pattern_freq_log1p",
            "is_repeated_pattern",
        ]

    def _extract_numeric_df(self, df: pd.DataFrame) -> np.ndarray:
        rows: List[List[float]] = []
        for _, r in df.iterrows():
            content = str(r.get("Content", ""))
            cleaned = clean_log_message(content)
            level = str(r.get("Level", "UNKNOWN")).strip().upper()
            component = str(r.get("Component", "UNKNOWN")).strip().upper()
            time_str = str(r.get("Time", ""))
            raw_line = str(r.get("RawLine", content))

            char_len = float(len(content))
            words = content.split()
            word_count = float(len(words))
            digits = sum(c.isdigit() for c in content)
            digit_ratio = digits / max(1.0, char_len)
            punct_count = float(sum(1 for c in content if c in ":=()[]{};,!"))

            sev = float(SEVERITY_MAP.get(level, 1))
            is_fatal = 1.0 if level in {"FATAL", "CRITICAL"} else 0.0
            is_err = 1.0 if level in {"ERROR", "SEVERE", "FAILURE"} else 0.0
            is_info = 1.0 if level == "INFO" else 0.0

            lower = content.lower()
            kw_flags = [
                1.0 if re.search(pat, lower) else 0.0
                for _, pat in SUSPICIOUS_KEYWORDS
            ]

            has_ip = 1.0 if re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", content) else 0.0
            has_hex = 1.0 if re.search(r"0x[0-9a-fA-F]+|\b[0-9a-fA-F]{8,}\b", content) else 0.0

            hour, has_ts = extract_hour_from_record(time_str, raw_line)
            is_off_hours = 1.0 if (has_ts == 1 and (hour < 6 or hour >= 22)) else 0.0

            is_kernel = 1.0 if "KERNEL" in component else 0.0
            is_app = 1.0 if "APP" in component else 0.0

            freq = self.train_pattern_counts_.get(cleaned, 0)
            freq_log1p = float(np.log1p(freq))
            is_repeated = 1.0 if freq > 1 else 0.0

            rows.append(
                [
                    char_len,
                    word_count,
                    digit_ratio,
                    punct_count,
                    sev,
                    is_fatal,
                    is_err,
                    is_info,
                    *kw_flags,
                    has_ip,
                    has_hex,
                    float(hour),
                    float(has_ts),
                    is_off_hours,
                    is_kernel,
                    is_app,
                    freq_log1p,
                    is_repeated,
                ]
            )
        return np.asarray(rows, dtype=np.float64)

    def fit(self, X: pd.DataFrame, y: Optional[Any] = None):
        df = X.copy()
        cleaned_series = df["Content"].astype(str).apply(clean_log_message)
        # Fit pattern counts strictly on training split to avoid data leakage
        self.train_pattern_counts_ = Counter(cleaned_series.tolist())

        self.tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=self.max_tfidf_features,
            sublinear_tf=True,
            min_df=2,
            token_pattern=r"(?u)\b[a-zA-Z_][a-zA-Z0-9_]{1,}\b",
        )
        self.tfidf.fit(cleaned_series)

        num_mat = self._extract_numeric_df(df)
        self.scaler = StandardScaler()
        self.scaler.fit(num_mat)
        return self

    def transform(self, X: pd.DataFrame):
        df = X.copy()
        cleaned_series = df["Content"].astype(str).apply(clean_log_message)
        tfidf_mat = self.tfidf.transform(cleaned_series)
        num_mat = self._extract_numeric_df(df)
        num_scaled = self.scaler.transform(num_mat)
        return hstack([tfidf_mat, csr_matrix(num_scaled)]).tocsr()

    def get_feature_names_out(self) -> List[str]:
        tfidf_names = [f"tfidf:{t}" for t in self.tfidf.get_feature_names_out()]
        return tfidf_names + [f"num:{n}" for n in self.numeric_feature_names_]
