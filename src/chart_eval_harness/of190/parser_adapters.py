"""Transparent, fair competitor parser adapters for `of190` benchmarking.

Every adapter records:
  - exact HTTP request parameters & API version headers
  - raw vendor response (saved per chart for full third-party auditability)
  - parsed `{series: [...]}` prediction
  - wall latency (seconds) and reported vendor credits

Supported providers:
  - `llamaparse`: LlamaParse v2 `agentic_plus` + `specialized_chart_parsing="agentic_plus"`
  - `extend`: Extend 2.5 `parse_performance` + `advancedChartExtractionEnabled=true` (`x-extend-api-version: 2026-02-09`)
  - `pulse`: Pulse `ultra-2` (`POST /parse` + `POST /charts` + `GET /charts/{id}/result`, `Pulse-Version: 2`)
  - `reducto`: Reducto `r-1` + agentic figure extraction
  - `graph2table`: graph2table standalone chart-to-table API
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timedelta, timezone
from io import StringIO
import json
import math
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
import httpx

RAW_GITHUB_OF190_BASE = "https://raw.githubusercontent.com/cvil-ai/chart-eval-harness/main/data/of190/images"

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_WEEKDAYS = {
    "mon": 0, "monday": 0, "tue": 1, "tues": 1, "tuesday": 1,
    "wed": 2, "wednesday": 2, "thu": 3, "thur": 3, "thurs": 3, "thursday": 3,
    "fri": 4, "friday": 4, "sat": 5, "saturday": 5, "sun": 6, "sunday": 6,
}
_MONTH_PAT = "|".join(sorted(_MONTHS.keys(), key=len, reverse=True))
_DOW_PAT = "|".join(sorted(_WEEKDAYS.keys(), key=len, reverse=True))
_SKIP_HEADER_RE = re.compile(
    r"^\s*(notes?|comments?|remarks?|description|source|units?|annotation|observation|error\s*bar|uncertainty|ci\b|std\b|sd\b|se\b|lower|upper|95%?\s*ci)\b",
    re.I,
)
_SERIES_COL_HEADER_RE = re.compile(
    r"^\s*(series|curve|legend|group|label|condition|model|line|trace|regime)\b",
    re.I,
)
_CLOCK_OR_DATE_RE = re.compile(
    rf"(?:^\d{{1,2}}:\d{{2}}|^\d{{2}}-\d{{2}}\s+\d{{1,2}}:\d{{2}}|^\d{{1,2}}\s*(?:{_MONTH_PAT})\b)",
    re.I,
)


def _normalize_text(s: str) -> str:
    s = s.strip()
    s = s.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    s = s.replace("\u00a0", " ").replace("$", "").replace("€", "").replace("£", "")
    s = re.sub(r"[~≈≃≅]", "", s)
    s = re.sub(r"^[<>≤≥ca\.\s]+", "", s)
    s = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda m: "^" + m[0].translate(_SUPERSCRIPTS), s)
    return re.sub(r"\s+", " ", s).strip()


def _format_utc_iso(dt: datetime) -> str:
    dt_utc = dt.astimezone(timezone.utc)
    if dt_utc.microsecond:
        frac = f"{dt_utc.microsecond:06d}".rstrip("0")
        return dt_utc.strftime("%Y-%m-%dT%H:%M:%S") + f".{frac}+00:00"
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%S+00:00")


def extract_origin_utc(context_text: str) -> datetime | None:
    """Extract an explicit UTC origin datetime solely from the parser's own output text."""
    if not context_text:
        return None
    # 1. Explicit YYYY-MM-DD[T ]HH:MM[:SS]
    m_full = re.search(r"(\d{4})-(\d{2})-(\d{2})[T\s]+(\d{2}):(\d{2})(?::(\d{2}))?", context_text)
    if m_full:
        try:
            return datetime(
                int(m_full.group(1)), int(m_full.group(2)), int(m_full.group(3)),
                int(m_full.group(4)), int(m_full.group(5)), int(m_full.group(6) or 0),
                tzinfo=timezone.utc,
            )
        except ValueError:
            pass
    # 2. OCR-reordered date + time within the same short span (e.g. Pulse: "Time 2025-01-06 (UTC; 09:30:00) origin")
    m_date = re.search(r"(\d{4})-(\d{2})-(\d{2})", context_text)
    if m_date:
        span = context_text[max(0, m_date.start() - 40): min(len(context_text), m_date.end() + 40)]
        m_time = re.search(r"(\d{2}):(\d{2})(?::(\d{2}))?", span)
        try:
            return datetime(
                int(m_date.group(1)), int(m_date.group(2)), int(m_date.group(3)),
                int(m_time.group(1)) if m_time else 0,
                int(m_time.group(2)) if m_time else 0,
                int(m_time.group(3) or 0) if m_time else 0,
                tzinfo=timezone.utc,
            )
        except ValueError:
            pass
    # 3. Month + Year (e.g. "Jan 2025")
    m_my = re.search(rf"\b({_MONTH_PAT})\s+(\d{{4}})\b", context_text, re.I)
    if m_my:
        try:
            return datetime(int(m_my.group(2)), _MONTHS[m_my.group(1).lower()], 1, tzinfo=timezone.utc)
        except ValueError:
            pass
    return None


def _detect_right_axis_hints(context_text: str) -> list[str]:
    """Extract right/secondary Y-axis label hints solely from the parser's own caption/text."""
    if not context_text:
        return []
    hints: list[str] = []
    for pat in (
        r'right\s+(?:vertical\s+|y-?\s*)?axis\s+is\s+"([^"]{3,80})"',
        r'secondary\s+(?:vertical\s+|y-?\s*)?axis\s+is\s+"([^"]{3,80})"',
    ):
        for m in re.finditer(pat, context_text, re.I):
            lbl = m.group(1).strip()
            if lbl:
                hints.append(lbl.lower())
                # Also extract parenthesized unit or main noun phrase if distinctive
                main = re.sub(r"\s*\([^)]*\)\s*", " ", lbl).strip().lower()
                if len(main) >= 4:
                    hints.append(main)
                m_unit = re.search(r"\(([^)]{2,30})\)", lbl)
                if m_unit:
                    hints.append(_normalize_text(m_unit.group(1)).lower())
    return list(dict.fromkeys(hints))


def _infer_axis_for_header(header: str, right_axis_hints: list[str]) -> str:
    h_low = _normalize_text(header).lower()
    if re.search(r"\b(right\s+(?:y-?)?axis|secondary\s+(?:y-?)?axis|y2)\b", h_low):
        return "y2"
    if re.search(r"\b(left\s+(?:y-?)?axis|primary\s+(?:y-?)?axis)\b", h_low):
        return "y"
    for hint in right_axis_hints:
        if hint and hint in h_low:
            return "y2"
    return "y"


def parse_number(raw: Any) -> float | None:
    """Parse standard, scientific (`1.2×10^-3`, `10^4`), percentage, or unit-suffixed numbers."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    s = _normalize_text(str(raw))
    if not s or s.lower() in {"na", "n/a", "nan", "null", "none", "-", "--", "—", ""}:
        return None
    # Never misparse clock times ("09:30:00", "30:01") or dates ("01-06 09:30", "06 Jan") as bare floats
    if _CLOCK_OR_DATE_RE.search(s):
        return None

    # Handle `a × 10^b` or `10^b`
    m_sci = re.match(
        r"^([+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+))\s*[×xX*]\s*10\s*\^\s*([+-]?\d+)",
        s,
    )
    if m_sci:
        try:
            v = float(m_sci.group(1).replace(",", "")) * (10.0 ** int(m_sci.group(2)))
            return v if math.isfinite(v) else None
        except (ValueError, OverflowError):
            return None

    m_pow10 = re.match(r"^10\s*\^\s*([+-]?\d+)(?:\s|$|%)", s)
    if m_pow10:
        try:
            v = 10.0 ** int(m_pow10.group(1))
            return v if math.isfinite(v) else None
        except (ValueError, OverflowError):
            return None

    # Drop ± uncertainty suffix (e.g., "1.23 ± 0.05")
    s_main = re.split(r"\s*[±]\s*|\s+\+/-\s+", s, maxsplit=1)[0].strip()

    # Handle European decimal comma (e.g. "0,1", "-0,25", "1,5") when clearly NOT thousands grouping
    if "," in s_main and "." not in s_main:
        m_eu = re.match(r"^([+-]?\d+),(\d+)(?:[eE]([+-]?\d+))?(?:\s|$|%|[A-Za-z])", s_main)
        if m_eu:
            int_part, frac_part = m_eu.group(1), m_eu.group(2)
            # Only treat comma as decimal if leading zero ("0,123") or fractional length != 3 ("1,5", "12,34")
            if int_part.lstrip("+-") == "0" or len(frac_part) != 3:
                s_main = f"{int_part}.{frac_part}" + (f"e{m_eu.group(3)}" if m_eu.group(3) else "")

    # Standard float (allowing comma thousands separators and trailing unit text)
    m_num = re.match(r"^([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+)(?:[eE]([+-]?\d+))?", s_main)
    if m_num:
        base_str = m_num.group(1).replace(",", "")
        exp_str = m_num.group(2)
        try:
            v = float(f"{base_str}e{exp_str}" if exp_str else base_str)
            return v if math.isfinite(v) else None
        except (ValueError, OverflowError):
            return None
    return None


def _header_scale_factor(header: str) -> float:
    """Detect explicit power-of-10 scale multiplier declared inside a column header (e.g. `(×10^-3)`, `e-03`)."""
    h = _normalize_text(header)
    m_pow = re.search(r"(?:[×x*]\s*10\s*\^\s*([+-]?\d+)|\(\s*10\s*\^\s*([+-]?\d+)\s*\)|[,\(\s]e([+-]\d{2})\b)", h, re.I)
    if not m_pow:
        return 1.0
    exp_s = m_pow.group(1) or m_pow.group(2) or m_pow.group(3)
    try:
        exp = int(exp_s)
        if -30 <= exp <= 30 and exp != 0:
            return 10.0 ** exp
    except ValueError:
        pass
    return 1.0


def _parse_single_x(
    raw: Any,
    *,
    origin_dt: datetime | None = None,
    two_part_is_mmss: bool = False,
    prev_dt: datetime | None = None,
) -> tuple[float | str | None, datetime | None]:
    """Parse one X coordinate as float or explicit-UTC ISO string, returning `(val, parsed_dt)`."""
    if raw is None or isinstance(raw, bool):
        return None, prev_dt
    if isinstance(raw, (int, float)):
        val = float(raw)
        return (val if math.isfinite(val) else None), prev_dt
    s = _normalize_text(str(raw))
    if not s or s.lower() in {"na", "n/a", "nan", "null", "none", "-", "--"}:
        return None, prev_dt

    # 1. Full ISO date or datetime: YYYY-MM-DD[THH:MM:SS[.fff][Z|+00:00]]
    m_iso = re.match(r"^(\d{4})-(\d{2})-(\d{2})(?:[T\s](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?)?(Z|[+-]\d{2}:?\d{2})?$", s)
    if m_iso:
        try:
            us = int((m_iso.group(7) or "0")[:6].ljust(6, "0"))
            dt = datetime(
                int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)),
                int(m_iso.group(4) or 0), int(m_iso.group(5) or 0), int(m_iso.group(6) or 0),
                us, tzinfo=timezone.utc,
            )
            return _format_utc_iso(dt), dt
        except ValueError:
            pass

    # 2. YYYY-MM
    m_ym = re.match(r"^(\d{4})-(\d{2})$", s)
    if m_ym:
        try:
            dt = datetime(int(m_ym.group(1)), int(m_ym.group(2)), 1, tzinfo=timezone.utc)
            return _format_utc_iso(dt), dt
        except ValueError:
            pass

    # 3. YYYY Q1..Q4 or Q1 2024
    m_q1 = re.match(r"^(\d{4})\s*[-]?\s*Q([1-4])$", s, re.I)
    m_q2 = re.match(r"^Q([1-4])\s*[-]?\s*(\d{4})$", s, re.I)
    if m_q1:
        dt = datetime(int(m_q1.group(1)), (int(m_q1.group(2)) - 1) * 3 + 1, 1, tzinfo=timezone.utc)
        return _format_utc_iso(dt), dt
    if m_q2:
        dt = datetime(int(m_q2.group(2)), (int(m_q2.group(1)) - 1) * 3 + 1, 1, tzinfo=timezone.utc)
        return _format_utc_iso(dt), dt

    # 3b. Relative quarter index without year (e.g. "Q0", "Q2", "Q4" on impulse-response axes)
    m_qrel = re.match(r"^Q([+-]?\d+(?:\.\d+)?)$", s, re.I)
    if m_qrel:
        return float(m_qrel.group(1)), prev_dt

    # 4. Full day-month-year (`6 Jan 2025`, `Tue 07 Jan 2025`) or month-day-year (`Jan 15, 2025`)
    m_dmy = re.match(
        rf"^(?:(?:{_DOW_PAT})[\s,]+)?(\d{{1,2}})[\s\-/]+({_MONTH_PAT})[\s,\-/]+(\d{{4}})(?:\s+(\d{{1,2}}):(\d{{2}})(?::(\d{{2}}))?)?$",
        s, re.I,
    )
    if m_dmy:
        try:
            dt = datetime(
                int(m_dmy.group(3)), _MONTHS[m_dmy.group(2).lower()], int(m_dmy.group(1)),
                int(m_dmy.group(4) or 0), int(m_dmy.group(5) or 0), int(m_dmy.group(6) or 0),
                tzinfo=timezone.utc,
            )
            return _format_utc_iso(dt), dt
        except ValueError:
            pass
    m_mdy = re.match(
        rf"^(?:(?:{_DOW_PAT})[\s,]+)?({_MONTH_PAT})[\s\-/]+(\d{{1,2}})[\s,\-/]+(\d{{4}})(?:\s+(\d{{1,2}}):(\d{{2}})(?::(\d{{2}}))?)?$",
        s, re.I,
    )
    if m_mdy:
        try:
            dt = datetime(
                int(m_mdy.group(3)), _MONTHS[m_mdy.group(1).lower()], int(m_mdy.group(2)),
                int(m_mdy.group(4) or 0), int(m_mdy.group(5) or 0), int(m_mdy.group(6) or 0),
                tzinfo=timezone.utc,
            )
            return _format_utc_iso(dt), dt
        except ValueError:
            pass

    # 4b. Mon YYYY or YYYY Mon (e.g. "Jan 2025", "Dec 2024")
    m_my = re.match(rf"^({_MONTH_PAT})[\s\-/]+(\d{{4}})$", s, re.I)
    if m_my:
        dt = datetime(int(m_my.group(2)), _MONTHS[m_my.group(1).lower()], 1, tzinfo=timezone.utc)
        return _format_utc_iso(dt), dt
    m_ym2 = re.match(rf"^(\d{{4}})[\s\-/]+({_MONTH_PAT})$", s, re.I)
    if m_ym2:
        dt = datetime(int(m_ym2.group(1)), _MONTHS[m_ym2.group(2).lower()], 1, tzinfo=timezone.utc)
        return _format_utc_iso(dt), dt

    # Relative formats below ONLY resolve when the parser's OWN output provided an explicit origin_dt
    if origin_dt is not None:
        # Strip trailing qualitative parenthetical like "(Min Temp / Night)" or "(approx.)" when parsing dates
        s_clean = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()

        # 5. MM-DD HH:MM[:SS[.fff]] (e.g. "01-06 09:30", "01-06 09:30:00")
        m_md_t = re.match(r"^(\d{2})-(\d{2})\s+(\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?$", s_clean)
        if m_md_t:
            mo, dy = int(m_md_t.group(1)), int(m_md_t.group(2))
            hh, mm, ss = int(m_md_t.group(3)), int(m_md_t.group(4)), int(m_md_t.group(5) or 0)
            us = int((m_md_t.group(6) or "0")[:6].ljust(6, "0"))
            yr = origin_dt.year
            try:
                dt = datetime(yr, mo, dy, hh, mm, ss, us, tzinfo=timezone.utc)
                if dt < origin_dt - timedelta(days=180):
                    dt = dt.replace(year=yr + 1)
                return _format_utc_iso(dt), dt
            except ValueError:
                pass

        # 6. HH:MM:SS[.fff] (e.g. "09:30:00", "09:30:00.2", "11:07:30")
        m_hms = re.match(r"^(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d+))?$", s_clean)
        if m_hms:
            hh, mm, ss = int(m_hms.group(1)), int(m_hms.group(2)), int(m_hms.group(3))
            us = int((m_hms.group(4) or "0")[:6].ljust(6, "0"))
            if hh < 24 and mm < 60 and ss < 60:
                base_date = (prev_dt or origin_dt).date()
                dt = datetime(base_date.year, base_date.month, base_date.day, hh, mm, ss, us, tzinfo=timezone.utc)
                if prev_dt is not None and dt < prev_dt - timedelta(hours=12):
                    dt += timedelta(days=1)
                return _format_utc_iso(dt), dt

        # 7. Two-part clock AA:BB[.fff] (either MM:SS or HH:MM, disambiguated at column level)
        m_ab = re.match(r"^(\d{1,2}):(\d{2})(?:\.(\d+))?$", s_clean)
        if m_ab:
            a, b = int(m_ab.group(1)), int(m_ab.group(2))
            frac = float(f"0.{m_ab.group(3)}") if m_ab.group(3) else 0.0
            if two_part_is_mmss and b < 60:
                base_hr = (prev_dt or origin_dt).replace(minute=0, second=0, microsecond=0)
                dt = base_hr + timedelta(minutes=a, seconds=b + frac)
                if prev_dt is not None and dt < prev_dt - timedelta(minutes=30):
                    dt += timedelta(hours=1)
                return _format_utc_iso(dt), dt
            if a < 24 and b < 60:
                base_date = (prev_dt or origin_dt).date()
                dt = datetime(base_date.year, base_date.month, base_date.day, a, b, 0, tzinfo=timezone.utc)
                if prev_dt is not None and dt < prev_dt - timedelta(hours=12):
                    dt += timedelta(days=1)
                return _format_utc_iso(dt), dt

        # 8. [Dow] DD Mon [HH:MM[:SS]] (e.g. "Tue 07 Jan", "06 Jan 12:00", "07 Jan", "Mon 27Jan")
        m_dm = re.match(
            rf"^(?:(?:{_DOW_PAT})[\s,]+)?(\d{{1,2}})\s*({_MONTH_PAT})(?:\s+(\d{{1,2}}):(\d{{2}})(?::(\d{{2}}))?)?$",
            s_clean, re.I,
        )
        if m_dm:
            dy, mo = int(m_dm.group(1)), _MONTHS[m_dm.group(2).lower()]
            hh, mm, ss = int(m_dm.group(3) or 0), int(m_dm.group(4) or 0), int(m_dm.group(5) or 0)
            yr = prev_dt.year if prev_dt is not None else origin_dt.year
            try:
                dt = datetime(yr, mo, dy, hh, mm, ss, tzinfo=timezone.utc)
                if dt < origin_dt - timedelta(days=30):
                    dt = dt.replace(year=yr + 1)
                return _format_utc_iso(dt), dt
            except ValueError:
                pass

        # 9. [Dow] Mon DD [HH:MM[:SS]] (e.g. "Jan 15", "Feb 5")
        m_md = re.match(
            rf"^(?:(?:{_DOW_PAT})[\s,]+)?({_MONTH_PAT})\s*(\d{{1,2}})(?:\s+(\d{{1,2}}):(\d{{2}})(?::(\d{{2}}))?)?$",
            s_clean, re.I,
        )
        if m_md:
            mo, dy = _MONTHS[m_md.group(1).lower()], int(m_md.group(2))
            hh, mm, ss = int(m_md.group(3) or 0), int(m_md.group(4) or 0), int(m_md.group(5) or 0)
            yr = prev_dt.year if prev_dt is not None else origin_dt.year
            try:
                dt = datetime(yr, mo, dy, hh, mm, ss, tzinfo=timezone.utc)
                if dt < origin_dt - timedelta(days=30):
                    dt = dt.replace(year=yr + 1)
                return _format_utc_iso(dt), dt
            except ValueError:
                pass

        # 10. Month-only (e.g. "Jan", "Feb", "Mar")
        m_mo = re.match(rf"^({_MONTH_PAT})$", s_clean, re.I)
        if m_mo:
            mo = _MONTHS[m_mo.group(1).lower()]
            yr = prev_dt.year if prev_dt is not None else origin_dt.year
            dt = datetime(yr, mo, 1, tzinfo=timezone.utc)
            if prev_dt is not None and dt < prev_dt - timedelta(days=60):
                dt = dt.replace(year=yr + 1)
            return _format_utc_iso(dt), dt

        # 11. Weekday [HH:MM[:SS]] (e.g. "Mon 18:00", "Tue 00:00", "Tue", "Wed")
        m_dow = re.match(rf"^({_DOW_PAT})(?:\s+(\d{{1,2}}):(\d{{2}})(?::(\d{{2}}))?)?$", s_clean, re.I)
        if m_dow:
            wd = _WEEKDAYS[m_dow.group(1).lower()]
            has_t = m_dow.group(2) is not None
            hh, mm, ss = int(m_dow.group(2) or 0), int(m_dow.group(3) or 0), int(m_dow.group(4) or 0)
            ref = prev_dt if prev_dt is not None else origin_dt
            delta_days = (wd - ref.weekday()) % 7
            cand_date = ref.date() + timedelta(days=delta_days)
            dt = datetime(cand_date.year, cand_date.month, cand_date.day, hh, mm, ss, tzinfo=timezone.utc)
            if prev_dt is not None and delta_days == 0 and has_t and dt < prev_dt:
                dt += timedelta(days=7)
            return _format_utc_iso(dt), dt

    num = parse_number(s)
    if num is not None:
        return num, prev_dt
    return None, prev_dt


def parse_x_value(raw: Any, *, origin_dt: datetime | None = None) -> float | str | None:
    """Parse X coordinate as float or explicit-UTC ISO timestamp string (fair for calendar axes)."""
    val, _ = _parse_single_x(raw, origin_dt=origin_dt)
    return val


def parse_x_column(raw_values: list[Any], *, origin_dt: datetime | None = None) -> list[float | str | None]:
    """Parse a full X column with column-level MM:SS vs HH:MM disambiguation and rollover tracking."""
    two_part_matches: list[tuple[int, int, str | None]] = []
    for raw in raw_values:
        if isinstance(raw, str):
            s = re.sub(r"\s*\([^)]*\)\s*$", "", _normalize_text(raw)).strip()
            m = re.match(r"^(\d{1,2}):(\d{2})(?:\.(\d+))?$", s)
            if m:
                two_part_matches.append((int(m.group(1)), int(m.group(2)), m.group(3)))

    two_part_is_mmss = False
    if two_part_matches:
        if any(a >= 24 for a, _, _ in two_part_matches) or any(frac is not None for _, _, frac in two_part_matches):
            two_part_is_mmss = True
        elif origin_dt is not None:
            first_a = two_part_matches[0][0]
            if first_a == origin_dt.minute and first_a != origin_dt.hour:
                two_part_is_mmss = True

    out: list[float | str | None] = []
    prev_dt: datetime | None = None
    for raw in raw_values:
        val, prev_dt = _parse_single_x(
            raw,
            origin_dt=origin_dt,
            two_part_is_mmss=two_part_is_mmss,
            prev_dt=prev_dt,
        )
        out.append(val)
    return out


def _expand_html_table(table) -> list[list[str]]:
    """Expand an HTML <table> resolving colspan/rowspan and collapsing multi-row <thead> headers."""
    trs = table.find_all("tr")
    if not trs:
        return []
    grid: list[list[str | None]] = []
    thead = table.find("thead")
    thead_tr_count = len(thead.find_all("tr")) if thead else 0

    for r_idx, tr in enumerate(trs):
        while len(grid) <= r_idx:
            grid.append([])
        c_idx = 0
        for cell in tr.find_all(["th", "td"]):
            while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                c_idx += 1
            txt = cell.get_text(" ", strip=True)
            try:
                cs = max(1, int(cell.get("colspan") or 1))
            except (ValueError, TypeError):
                cs = 1
            try:
                rs = max(1, int(cell.get("rowspan") or 1))
            except (ValueError, TypeError):
                rs = 1
            for dr in range(rs):
                rr = r_idx + dr
                while len(grid) <= rr:
                    grid.append([])
                while len(grid[rr]) < c_idx + cs:
                    grid[rr].append(None)
                for dc in range(cs):
                    if grid[rr][c_idx + dc] is None:
                        grid[rr][c_idx + dc] = txt
            c_idx += cs

    width = max((len(r) for r in grid), default=0)
    if width == 0:
        return []
    str_grid = [[c if c is not None else "" for c in r] + [""] * (width - len(r)) for r in grid]

    # Merge multi-row <thead> into one combined header row (preserving parent group + sub-column label)
    if thead_tr_count >= 2 and len(str_grid) > thead_tr_count:
        merged_hdr: list[str] = []
        for ci in range(width):
            parts: list[str] = []
            for ri in range(thead_tr_count):
                val = str_grid[ri][ci].strip()
                if val and (not parts or parts[-1] != val):
                    parts.append(val)
            merged_hdr.append(" · ".join(parts))
        return [merged_hdr, *str_grid[thead_tr_count:]]
    return str_grid


def _extract_tables_from_text(text: str) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    if "<table" in text.lower():
        soup = BeautifulSoup(text, "lxml")
        # Prefer explicit <figure><data><table> blocks (avoids stray OCR legend/tick tables outside <figure>)
        scoped_tables = []
        for fig in soup.find_all("figure"):
            for data_el in fig.find_all("data"):
                scoped_tables.extend(data_el.find_all("table"))
        raw_tables = scoped_tables or soup.find_all("table")
        for table in raw_tables:
            rows = _expand_html_table(table)
            if len(rows) >= 2:
                tables.append(rows)

    if not tables:
        cur: list[list[str]] = []
        for ln in text.splitlines():
            s = ln.strip()
            if "|" in s and s.count("|") >= 2:
                parts = [c.strip() for c in s.strip("|").split("|")]
                if parts and not all(re.fullmatch(r"[:\-\s]+", p) for p in parts):
                    cur.append(parts)
            else:
                if len(cur) >= 2:
                    tables.append(cur)
                cur = []
        if len(cur) >= 2:
            tables.append(cur)

    if not tables and "," in text:
        csv_rows = [r for r in csv.reader(StringIO(text)) if len(r) >= 2]
        if len(csv_rows) >= 2:
            tables.append(csv_rows)

    return tables


def _table_rows_to_series(
    rows: list[list[str]],
    *,
    origin_dt: datetime | None = None,
    right_axis_hints: list[str] | None = None,
) -> list[dict[str, Any]]:
    if len(rows) < 2 or len(rows[0]) < 2:
        return []

    headers = rows[0]
    body = rows[1:]
    right_hints = right_axis_hints or []

    # Also check table header row itself for an explicit UTC origin if caller didn't pass one
    local_origin = origin_dt or extract_origin_utc(" ".join(str(h) for h in headers))

    # 1. Detect long/tidy format: `Series | X | Y [| Notes]` OR `X | Series | Y [| Notes]`
    col0_raw = [r[0] if len(r) > 0 else "" for r in body]
    col0_parsed = parse_x_column(col0_raw, origin_dt=local_origin)
    col0_x_hits = sum(1 for v in col0_parsed if v is not None)
    if len(headers) >= 3 and col0_x_hits < max(2, len(body) * 0.3):
        col1_raw = [r[1] if len(r) > 1 else "" for r in body]
        col1_parsed = parse_x_column(col1_raw, origin_dt=local_origin)
        col1_x_hits = sum(1 for v in col1_parsed if v is not None)
        # Find first valid numeric Y column at index >= 2 (skipping Notes/Remarks columns)
        y_col_idx = None
        for ci in range(2, len(headers)):
            if _SKIP_HEADER_RE.match(str(headers[ci] or "").strip()):
                continue
            y_hits = sum(1 for r in body if ci < len(r) and parse_number(r[ci]) is not None)
            if y_hits >= max(2, len(body) * 0.4):
                y_col_idx = ci
                break
        if y_col_idx is not None and (
            _SERIES_COL_HEADER_RE.match(str(headers[0] or "").strip())
            or col1_x_hits >= max(2, len(body) * 0.6)
        ):
            y_scale = _header_scale_factor(str(headers[y_col_idx] or ""))
            grouped: dict[str, list[tuple[Any, float]]] = {}
            for r in body:
                if len(r) <= y_col_idx:
                    continue
                lbl = str(r[0] or "").strip()
                cell = str(r[y_col_idx] or "").strip()
                yv = parse_number(cell)
                if lbl and yv is not None:
                    if y_scale != 1.0 and not re.search(r"(?:[eE][+-]?\d+|10\s*[\^⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺])", cell):
                        yv *= y_scale
                    grouped.setdefault(lbl, []).append((r[1], yv))
            series_long: list[dict[str, Any]] = []
            for lbl, pairs in grouped.items():
                xs = parse_x_column([p[0] for p in pairs], origin_dt=local_origin)
                pts = [{"x": xv, "y": yv} for xv, (_, yv) in zip(xs, pairs) if xv is not None]
                if len(pts) >= 2:
                    axis = _infer_axis_for_header(f"{lbl} {headers[y_col_idx]}", right_hints)
                    series_long.append({"label": lbl, "axis": axis, "segments": [pts]})
            if series_long:
                return series_long

    # 1b. Detect long/tidy format `X | Series | Y [| Notes]` (e.g. Date | Series | Value)
    def _is_pure_num_cell(raw_cell: Any) -> bool:
        s_c = _normalize_text(str(raw_cell or ""))
        if not s_c:
            return False
        return bool(
            re.fullmatch(
                r"[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+|\s*[×x*]\s*10\^\s*[+-]?\d+)?\s*(?:%|s|ms|mm|cm|m|h|g|kg|K|°C)?",
                s_c,
            )
        )

    col1_num_hits = sum(1 for r in body if len(r) > 1 and _is_pure_num_cell(r[1])) if len(headers) >= 3 else 0
    if (
        len(headers) >= 3
        and col0_x_hits >= max(2, len(body) * 0.5)
        and col1_num_hits < max(2, len(body) * 0.3)
        and _SERIES_COL_HEADER_RE.match(str(headers[1] or "").strip())
    ):
        y_col_idx = None
        for ci in range(2, len(headers)):
            if _SKIP_HEADER_RE.match(str(headers[ci] or "").strip()):
                continue
            y_hits = sum(1 for r in body if ci < len(r) and parse_number(r[ci]) is not None)
            if y_hits >= max(2, len(body) * 0.4):
                y_col_idx = ci
                break
        if y_col_idx is not None:
            y_scale = _header_scale_factor(str(headers[y_col_idx] or ""))
            grouped2: dict[str, list[tuple[Any, float]]] = {}
            for r_idx, r in enumerate(body):
                if len(r) <= y_col_idx:
                    continue
                lbl = str(r[1] or "").strip()
                cell = str(r[y_col_idx] or "").strip()
                yv = parse_number(cell)
                if lbl and yv is not None:
                    if y_scale != 1.0 and not re.search(r"(?:[eE][+-]?\d+|10\s*[\^⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺])", cell):
                        yv *= y_scale
                    grouped2.setdefault(lbl, []).append((r[0], yv))
            series_long2: list[dict[str, Any]] = []
            for lbl, pairs in grouped2.items():
                xs = parse_x_column([p[0] for p in pairs], origin_dt=local_origin)
                pts = [{"x": xv, "y": yv} for xv, (_, yv) in zip(xs, pairs) if xv is not None]
                if len(pts) >= 2:
                    axis = _infer_axis_for_header(f"{lbl} {headers[y_col_idx]}", right_hints)
                    series_long2.append({"label": lbl, "axis": axis, "segments": [pts]})
            if series_long2:
                return series_long2

    # 2. Detect transposed table (series in rows, X values in column headers[1:])
    hdr_parsed = parse_x_column(headers[1:], origin_dt=local_origin)
    hdr_x_hits = sum(1 for v in hdr_parsed if v is not None)
    if col0_x_hits < max(2, len(body) * 0.4) and hdr_x_hits >= max(2, (len(headers) - 1) * 0.6):
        width = max(len(r) for r in rows)
        padded = [r + [""] * (width - len(r)) for r in rows]
        rows = [[padded[r_idx][c_idx] for r_idx in range(len(padded))] for c_idx in range(width)]
        headers = rows[0]
        body = rows[1:]
        col0_raw = [r[0] if len(r) > 0 else "" for r in body]
        col0_parsed = parse_x_column(col0_raw, origin_dt=local_origin)

    # 3. Standard wide format: `X | Series 1 | Series 2 | ...`
    series_out: list[dict[str, Any]] = []
    for col_idx in range(1, len(headers)):
        hdr = str(headers[col_idx] or "").strip()
        if _SKIP_HEADER_RE.match(hdr):
            continue
        y_scale = _header_scale_factor(hdr)
        pts: list[dict[str, Any]] = []
        non_empty_cells = 0
        for row_idx, row in enumerate(body):
            if not row or col_idx >= len(row):
                continue
            cell = str(row[col_idx] or "").strip()
            if cell and cell.lower() not in {"na", "n/a", "-", "--", "—"}:
                non_empty_cells += 1
            x_val = col0_parsed[row_idx]
            y_val = parse_number(cell)
            if x_val is not None and y_val is not None:
                if y_scale != 1.0 and not re.search(r"(?:[eE][+-]?\d+|10\s*[\^⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺])", cell):
                    y_val *= y_scale
                pts.append({"x": x_val, "y": y_val})
        if len(pts) >= 2 and (non_empty_cells == 0 or len(pts) / max(1, non_empty_cells) >= 0.4):
            axis = _infer_axis_for_header(hdr, right_hints)
            series_out.append({"label": hdr, "axis": axis, "segments": [pts]})

    return series_out


def parse_table_to_series(text: str, *, structured_rows_tables: list[list[list[str]]] | None = None) -> dict[str, Any]:
    """Convert HTML/Markdown/CSV tables (or structured rows lists) into harness `{series: [...]}`."""
    origin_dt = extract_origin_utc(text)
    right_hints = _detect_right_axis_hints(text)
    tables = list(structured_rows_tables or [])
    if not tables:
        tables = _extract_tables_from_text(text)

    all_series: list[dict[str, Any]] = []
    for tbl in tables:
        all_series.extend(_table_rows_to_series(tbl, origin_dt=origin_dt, right_axis_hints=right_hints))
    return {"series": all_series[:32]}


def pulse_charts_to_series(charts_payload: dict[str, Any], fallback_markdown: str = "") -> dict[str, Any]:
    """Convert Pulse `/charts/{id}/result` JSON directly to harness `{series: [...]}`."""
    series_out: list[dict[str, Any]] = []
    for ch in charts_payload.get("charts") or []:
        x_title = str((ch.get("x_axis") or {}).get("title") or "")
        ch_title = str(ch.get("title") or "")
        origin_dt = extract_origin_utc(f"{x_title} {ch_title} {fallback_markdown}")
        for s in ch.get("series") or []:
            raw_pts = s.get("data") or []
            raw_xs: list[Any] = []
            raw_ys: list[Any] = []
            for pt in raw_pts:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    raw_xs.append(pt[0])
                    raw_ys.append(pt[1])
                elif isinstance(pt, dict):
                    raw_xs.append(pt.get("x"))
                    raw_ys.append(pt.get("y"))
            parsed_xs = parse_x_column(raw_xs, origin_dt=origin_dt)
            pts: list[dict[str, Any]] = []
            for xv, raw_y in zip(parsed_xs, raw_ys):
                yv = parse_number(raw_y)
                if xv is not None and yv is not None:
                    pts.append({"x": xv, "y": yv})
            if len(pts) >= 2:
                axis = "y2" if str(s.get("y_axis") or s.get("axis") or "").lower() in {"y2", "right", "secondary"} else "y"
                series_out.append({"label": str(s.get("name") or ""), "axis": axis, "segments": [pts]})
    if series_out:
        return {"series": series_out[:32]}
    if fallback_markdown:
        return parse_table_to_series(fallback_markdown)
    return {"series": []}


def _request_with_retry(fn, *, retries: int = 4):
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = fn()
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < retries - 1:
                time.sleep(min(20.0, 2.0 * (2 ** attempt)))
                continue
            resp.raise_for_status()
            return resp
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and status < 500 and status != 429:
                raise
            if attempt < retries - 1:
                time.sleep(min(20.0, 2.0 * (2 ** attempt)))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _call_llamaparse(client: httpx.Client, api_key: str, cid: str, png_bytes: bytes) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}"}
    t0 = time.perf_counter()
    up = _request_with_retry(
        lambda: client.post(
            "https://api.cloud.llamaindex.ai/api/v1/beta/files",
            headers=headers,
            files={"file": (f"{cid}.png", png_bytes, "image/png")},
            data={"purpose": "parse"},
        )
    )
    fid = up.json()["id"]
    create = _request_with_retry(
        lambda: client.post(
            "https://api.cloud.llamaindex.ai/api/v2/parse",
            headers={**headers, "Content-Type": "application/json"},
            json={
                "file_id": fid,
                "tier": "agentic_plus",
                "version": "latest",
                "processing_options": {"specialized_chart_parsing": "agentic_plus"},
            },
        )
    )
    job_id = create.json()["id"]
    result_doc: dict[str, Any] = {}
    for _ in range(120):
        poll = _request_with_retry(
            lambda: client.get(
                f"https://api.cloud.llamaindex.ai/api/v2/parse/{job_id}",
                headers=headers,
                params=[("expand", "markdown"), ("expand", "items"), ("expand", "metadata")],
            )
        )
        result_doc = poll.json()
        st = (result_doc.get("job") or {}).get("status") or result_doc.get("status")
        if st in ("COMPLETED", "SUCCESS"):
            break
        if st in ("FAILED", "ERROR", "CANCELLED"):
            raise RuntimeError(f"LlamaParse job {job_id} ended with status={st}: {(result_doc.get('job') or {}).get('error_message')}")
        time.sleep(1.5)
    else:
        raise TimeoutError(f"LlamaParse job {job_id} timed out")

    elapsed = time.perf_counter() - t0
    md_pages = [p.get("markdown") or "" for p in (result_doc.get("markdown") or {}).get("pages") or []]
    md = "\n\n".join(md_pages)
    structured_tables: list[list[list[str]]] = []
    for pg in (result_doc.get("items") or {}).get("pages") or []:
        for item in pg.get("items") or []:
            if item.get("type") == "table" and isinstance(item.get("rows"), list) and len(item["rows"]) >= 2:
                structured_tables.append([[str(c) for c in row] for row in item["rows"]])

    prediction = parse_table_to_series(md, structured_rows_tables=structured_tables or None)
    return {
        "chart_id": cid,
        "provider": "llamaparse",
        "status": "ok",
        "latency_s": round(elapsed, 3),
        "credits_used": 25.0,
        "estimated_list_usd": 0.0375,
        "job_id": job_id,
        "markdown": md,
        "prediction": prediction,
    }


def _call_extend(client: httpx.Client, api_key: str, cid: str) -> dict[str, Any]:
    raw_url = f"{RAW_GITHUB_OF190_BASE}/{cid}.png"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "x-extend-api-version": "2026-02-09",
        "Content-Type": "application/json",
    }
    payload = {
        "file": {"url": raw_url},
        "config": {
            "engine": "parse_performance",
            "engineVersion": "latest",
            "target": "markdown",
            "blockOptions": {
                "figures": {
                    "enabled": True,
                    "advancedChartExtractionEnabled": True,
                }
            },
        },
    }
    t0 = time.perf_counter()
    resp = _request_with_retry(lambda: client.post("https://api.extend.ai/parse", headers=headers, json=payload))
    elapsed = time.perf_counter() - t0
    doc = resp.json()
    chunks = (doc.get("output") or {}).get("chunks") or doc.get("chunks") or []
    md = "\n\n".join(str(c.get("content") or "") for c in chunks)
    credits = float((doc.get("usage") or {}).get("credits") or 1.0)
    proc_ms = (doc.get("metrics") or {}).get("processingTimeMs")
    prediction = parse_table_to_series(md)
    return {
        "chart_id": cid,
        "provider": "extend",
        "status": str(doc.get("status") or "ok").lower(),
        "engine_version": (doc.get("config") or {}).get("engineVersion"),
        "latency_s": round(elapsed, 3),
        "processing_ms": proc_ms,
        "credits_used": credits,
        "estimated_list_usd": round(credits * 0.01, 5),
        "run_id": doc.get("id"),
        "markdown": md,
        "prediction": prediction,
    }


def _call_pulse(client: httpx.Client, api_key: str, cid: str) -> dict[str, Any]:
    raw_url = f"{RAW_GITHUB_OF190_BASE}/{cid}.png"
    headers = {
        "x-api-key": api_key,
        "Pulse-Version": "2",
        "Content-Type": "application/json",
    }
    t0 = time.perf_counter()
    pr = _request_with_retry(
        lambda: client.post(
            "https://api.runpulse.com/parse",
            headers=headers,
            json={
                "file_url": raw_url,
                "config": {
                    "model": "ultra-2",
                    "enhancements": {"figures": {"describe": ["all"], "include": True}},
                },
            },
        )
    )
    t_parse = time.perf_counter() - t0
    parse_id = pr.json()["parse_id"]

    t1 = time.perf_counter()
    cr = _request_with_retry(
        lambda: client.post(
            "https://api.runpulse.com/charts",
            headers=headers,
            json={"parse_id": parse_id, "config": {}},
        )
    )
    charts_id = cr.json()["charts_id"]
    cres = _request_with_retry(
        lambda: client.get(f"https://api.runpulse.com/charts/{charts_id}/result", headers=headers)
    )
    t_charts = time.perf_counter() - t1
    elapsed = time.perf_counter() - t0
    cdata = cres.json()

    # Strip large xlsx base64 before saving compact auditable raw output
    charts_clean = cdata.get("charts") or []
    fallback_md = ""
    if not charts_clean:
        pres = _request_with_retry(
            lambda: client.get(f"https://api.runpulse.com/parse/{parse_id}/result", headers=headers)
        )
        fallback_md = str((pres.json() or {}).get("markdown") or "")
        # Strip inline base64 images from fallback markdown before saving
        fallback_md = re.sub(r"data:image/[^\"'\s>]+", "data:image/stripped", fallback_md)

    prediction = pulse_charts_to_series({"charts": charts_clean}, fallback_markdown=fallback_md)
    chart_credits = float(((cdata.get("usage") or {}).get("request") or {}).get("credits_used") or 1.0)
    total_credits = 1.0 + chart_credits  # 1 credit for /parse + chart_credits for /charts
    return {
        "chart_id": cid,
        "provider": "pulse",
        "status": "ok",
        "latency_s": round(elapsed, 3),
        "parse_latency_s": round(t_parse, 3),
        "charts_latency_s": round(t_charts, 3),
        "credits_used": total_credits,
        "estimated_list_usd": round(total_credits * 0.015, 5),
        "parse_id": parse_id,
        "charts_id": charts_id,
        "charts_raw": charts_clean,
        "prediction": prediction,
    }


_REDUCTO_IGNORE_PT_KEYS = {
    "value", "y", "val", "pixel_x", "pixel_y", "x_pixel", "y_pixel", "px", "py",
    "lower", "upper", "band_low", "band_high", "error", "error_low", "error_high",
    "ci_low", "ci_high", "std", "se", "sd", "label", "note", "notes", "series", "color", "marker",
    "log10_value", "log_value",
}
_REDUCTO_PREF_X_KEYS = ("x", "timestamp", "datetime", "date", "time_seconds", "time_s", "time_h", "time", "year", "t")
_REDUCTO_PREF_Y_KEYS = ("value", "y", "val")


def _pick_reducto_xy_keys(raw_pts: list[Any]) -> tuple[str | None, str | None]:
    sample = next((p for p in raw_pts if isinstance(p, dict) and p), None)
    if not sample:
        return None, None
    keys = list(sample.keys())
    yk = next((k for k in _REDUCTO_PREF_Y_KEYS if k in sample), None)
    xk = next((k for k in _REDUCTO_PREF_X_KEYS if k in sample and k != yk), None)
    if xk is None:
        for k in keys:
            kl = k.lower()
            if k == yk or kl in _REDUCTO_IGNORE_PT_KEYS:
                continue
            if kl.startswith(("pixel_", "band_", "error", "ci_", "lower", "upper", "err_")) or kl.endswith(("_pixel", "_label")):
                continue
            xk = k
            break
    if yk is None:
        for k in keys:
            kl = k.lower()
            if k != xk and kl not in _REDUCTO_IGNORE_PT_KEYS and not kl.endswith(("_pixel", "_label")):
                yk = k
                break
    return xk, yk


def reducto_chart_data_to_series(
    chart_data_list: list[dict[str, Any]],
    fallback_markdown: str = "",
) -> dict[str, Any]:
    """Convert Reducto `R-1 + Advanced Chart Agent` `chart_data` JSON payloads to harness `{series: [...]}`."""
    series_out: list[dict[str, Any]] = []
    for cd in chart_data_list or []:
        if not isinstance(cd, dict):
            continue
        axes = cd.get("axes") or {}
        x_meta = axes.get("x") or {}
        x_label = str(x_meta.get("label") or "")
        x_start = str(x_meta.get("start") or "")
        ch_title = str(cd.get("chart_title") or "")
        origin_dt = extract_origin_utc(f"{x_label} {x_start} {ch_title} {fallback_markdown}")
        for s in cd.get("series") or []:
            if not isinstance(s, dict):
                continue
            raw_pts = s.get("data") or []
            xk, yk = _pick_reducto_xy_keys(raw_pts)
            sample_d = next((p for p in raw_pts if isinstance(p, dict)), {})
            combine_date_time = (
                xk == "date"
                and "time" in sample_d
                and "timestamp" not in sample_d
                and "datetime" not in sample_d
            )
            raw_xs: list[Any] = []
            raw_ys: list[Any] = []
            for pt in raw_pts:
                if isinstance(pt, dict):
                    if xk is None or yk is None:
                        continue
                    if combine_date_time and pt.get("date") is not None and pt.get("time") is not None:
                        raw_xs.append(f"{pt['date']} {pt['time']}")
                    else:
                        raw_xs.append(pt.get(xk))
                    raw_ys.append(pt.get(yk))
                elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    raw_xs.append(pt[0])
                    raw_ys.append(pt[1])
            parsed_xs = parse_x_column(raw_xs, origin_dt=origin_dt)
            pts: list[dict[str, Any]] = []
            for xv, raw_y in zip(parsed_xs, raw_ys):
                yv = parse_number(raw_y)
                if xv is not None and yv is not None:
                    pts.append({"x": xv, "y": yv})
            if len(pts) >= 2:
                corr_y = str(s.get("corresponding_y") or s.get("y_axis") or s.get("axis") or "").lower()
                axis = "y2" if corr_y in {"secondary", "right", "y2"} else "y"
                series_out.append({"label": str(s.get("label") or s.get("name") or ""), "axis": axis, "segments": [pts]})
    if series_out:
        return {"series": series_out[:32]}
    if fallback_markdown:
        return parse_table_to_series(fallback_markdown)
    return {"series": []}


def _call_reducto(
    client: httpx.Client,
    api_key: str,
    cid: str,
    png_bytes: bytes,
    *,
    inflight_dir: Path | None = None,
) -> dict[str, Any]:
    raw_url = f"{RAW_GITHUB_OF190_BASE}/{cid}.png"
    auth_headers = {"Authorization": f"Bearer {api_key}"}
    job_file = (inflight_dir / f"{cid}.job") if inflight_dir else None
    t0 = time.perf_counter()
    job_id: str | None = None
    if job_file and job_file.is_file():
        saved = job_file.read_text(encoding="utf-8").strip()
        if saved:
            job_id = saved
    if not job_id:
        sub = _request_with_retry(
            lambda: client.post(
                "https://platform.reducto.ai/parse_async",
                headers={**auth_headers, "Content-Type": "application/json"},
                json={
                    "input": raw_url,
                    "settings": {"model": "r-1"},
                    "enhance": {"advanced_chart_agent": True},
                },
            )
        )
        job_id = sub.json()["job_id"]
        if job_file:
            job_file.parent.mkdir(parents=True, exist_ok=True)
            job_file.write_text(job_id + "\n", encoding="utf-8")

    jdoc: dict[str, Any] = {}
    for _ in range(360):
        time.sleep(5.0)
        poll = _request_with_retry(
            lambda: client.get(f"https://platform.reducto.ai/job/{job_id}", headers=auth_headers)
        )
        jdoc = poll.json()
        st = jdoc.get("status")
        if st == "Completed":
            break
        if st in ("Failed", "Error", "Cancelled"):
            if job_file and job_file.is_file():
                job_file.unlink(missing_ok=True)
            raise RuntimeError(f"Reducto job {job_id} ended with status={st}: {jdoc.get('reason')}")
    else:
        raise TimeoutError(f"Reducto job {job_id} timed out after 1800s")

    if job_file and job_file.is_file():
        job_file.unlink(missing_ok=True)

    elapsed = time.perf_counter() - t0
    res = jdoc.get("result") or {}
    inner = res.get("result") or {}
    if isinstance(inner, dict) and inner.get("type") == "url" and inner.get("url"):
        inner = _request_with_retry(lambda: client.get(inner["url"])).json()
    chunks = inner.get("chunks") or []
    md = "\n\n".join(str(c.get("content") or "") for c in chunks)

    chart_data_raw: list[dict[str, Any]] = []
    chart_verified: list[bool] = []
    for ch in chunks:
        for blk in ch.get("blocks") or []:
            extra = blk.get("extra") or {}
            if isinstance(extra, dict) and "chart_verified" in extra:
                chart_verified.append(bool(extra.get("chart_verified")))
            for cd_item in blk.get("chart_data") or []:
                if isinstance(cd_item, str) and cd_item.startswith("http"):
                    cd_resp = _request_with_retry(lambda u=cd_item: client.get(u))
                    cd_json = cd_resp.json()
                    if isinstance(cd_json, dict):
                        chart_data_raw.append(cd_json)
                elif isinstance(cd_item, dict):
                    chart_data_raw.append(cd_item)

    usage = res.get("usage") or {}
    ub = usage.get("usage_breakdown") or {}
    parse_pages = int(ub.get("parse_pages") or usage.get("num_pages") or 1)
    charts_billed = int(ub.get("charts") or 0)
    credits_used = float(parse_pages + 6 * charts_billed)
    est_usd = round(parse_pages * 0.01 + charts_billed * 0.06, 5)
    api_dur = res.get("duration")

    prediction = reducto_chart_data_to_series(chart_data_raw, fallback_markdown=md)
    return {
        "chart_id": cid,
        "provider": "reducto",
        "status": "ok",
        "latency_s": round(elapsed, 3),
        "api_duration_s": round(float(api_dur), 3) if api_dur is not None else None,
        "credits_used": credits_used,
        "estimated_list_usd": est_usd,
        "charts_billed": charts_billed,
        "chart_verified": chart_verified,
        "usage_breakdown": ub,
        "job_id": job_id,
        "chart_data_raw": chart_data_raw,
        "markdown": md,
        "prediction": prediction,
    }


def _call_graph2table(client: httpx.Client, api_key: str, cid: str, png_bytes: bytes) -> dict[str, Any]:
    t0 = time.perf_counter()
    resp = _request_with_retry(
        lambda: client.post(
            "https://api.graph2table.com/v1/extract",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (f"{cid}.png", png_bytes, "image/png")},
        )
    )
    elapsed = time.perf_counter() - t0
    body = resp.json()
    raw_text = str(body.get("csv") or body.get("markdown") or "")
    return {
        "chart_id": cid,
        "provider": "graph2table",
        "status": "ok",
        "latency_s": round(elapsed, 3),
        "credits_used": 1.0,
        "estimated_list_usd": 0.50,
        "raw_text": raw_text,
        "prediction": parse_table_to_series(raw_text),
    }


PROVIDER_CONFIGS: dict[str, dict[str, Any]] = {
    "llamaparse": {
        "label": "LlamaParse (Agentic Plus v2)",
        "env_var": "LLAMA_CLOUD_API_KEY",
        "request_spec": "POST /api/v1/beta/files + POST /api/v2/parse {tier:'agentic_plus', version:'latest', processing_options:{specialized_chart_parsing:'agentic_plus'}}",
    },
    "extend": {
        "label": "Extend (Parse Performance 2.5 + Advanced Chart)",
        "env_var": "EXTEND_API_KEY",
        "request_spec": "POST https://api.extend.ai/parse (x-extend-api-version: 2026-02-09) {engine:'parse_performance', engineVersion:'latest', blockOptions:{figures:{enabled:true, advancedChartExtractionEnabled:true}}}",
    },
    "pulse": {
        "label": "Pulse (Ultra-2 + /charts)",
        "env_var": "PULSE_API_KEY",
        "request_spec": "POST https://api.runpulse.com/parse (Pulse-Version: 2, model:'ultra-2', figures.describe:['all']) + POST /charts + GET /charts/{id}/result",
    },
    "reducto": {
        "label": "Reducto (r-1 + Advanced Chart Agent)",
        "env_var": "REDUCTO_API_KEY",
        "request_spec": "POST https://platform.reducto.ai/parse_async {settings:{model:'r-1'}, enhance:{advanced_chart_agent:true}} + GET /job/{id} + chart_data JSON",
    },
    "graph2table": {
        "label": "graph2table",
        "env_var": "GRAPH2TABLE_API_KEY",
        "request_spec": "POST https://api.graph2table.com/v1/extract",
    },
}


def run_provider_of190(
    provider: str,
    data_dir: Path,
    out_path: Path,
    *,
    limit: int | None = None,
    concurrency: int = 6,
    raw_dir: Path | None = None,
) -> dict[str, Any]:
    """Run an external parser API over `of190` with per-chart checkpointing and concurrency."""
    if provider not in PROVIDER_CONFIGS:
        raise ValueError(f"Unsupported provider '{provider}'. Choose one of: {', '.join(sorted(PROVIDER_CONFIGS))}")
    cfg = PROVIDER_CONFIGS[provider]
    api_key = os.environ.get(cfg["env_var"])
    if not api_key:
        raise RuntimeError(f"Set {cfg['env_var']} in your environment to run the '{provider}' benchmark adapter.")

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    charts = manifest["charts"][:limit] if limit else manifest["charts"]
    img_dir = data_dir / "images"
    ckpt_dir = raw_dir or (out_path.parent / f"raw_{provider}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _run_one(entry: dict[str, Any]) -> dict[str, Any]:
        cid = entry["chart_id"]
        ckpt_file = ckpt_dir / f"{cid}.json"
        if ckpt_file.is_file():
            cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
            if cached.get("status") != "error":
                return cached
        png_bytes = (img_dir / f"{cid}.png").read_bytes()
        with httpx.Client(timeout=180.0) as client:
            try:
                if provider == "llamaparse":
                    rec = _call_llamaparse(client, api_key, cid, png_bytes)
                elif provider == "extend":
                    rec = _call_extend(client, api_key, cid)
                elif provider == "pulse":
                    rec = _call_pulse(client, api_key, cid)
                elif provider == "reducto":
                    rec = _call_reducto(client, api_key, cid, png_bytes, inflight_dir=ckpt_dir / "_inflight")
                elif provider == "graph2table":
                    rec = _call_graph2table(client, api_key, cid, png_bytes)
                else:
                    raise ValueError(provider)
            except Exception as exc:
                rec = {
                    "chart_id": cid,
                    "provider": provider,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "latency_s": None,
                    "credits_used": 0.0,
                    "estimated_list_usd": 0.0,
                    "prediction": {"series": []},
                }
        ckpt_file.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return rec

    records_by_id: dict[str, dict[str, Any]] = {}
    t_batch = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = {ex.submit(_run_one, e): e["chart_id"] for e in charts}
        done = 0
        for fut in as_completed(futs):
            rec = fut.result()
            cid = rec["chart_id"]
            records_by_id[cid] = rec
            done += 1
            n_ser = len((rec.get("prediction") or {}).get("series") or [])
            if done <= 5 or done % 5 == 0 or done == len(charts) or rec.get("status") == "error":
                print(
                    f"[{provider} {done}/{len(charts)}] {cid}: status={rec.get('status')} "
                    f"series={n_ser} lat={rec.get('latency_s')}s"
                    + (f" api_dur={rec.get('api_duration_s')}s" if rec.get("api_duration_s") is not None else "")
                    + (f" err={rec.get('error')}" if rec.get("error") else ""),
                    flush=True,
                )

    ordered = [records_by_id[e["chart_id"]] for e in charts]
    lats = [r["latency_s"] for r in ordered if r.get("latency_s") is not None]
    api_durs = [r["api_duration_s"] for r in ordered if r.get("api_duration_s") is not None]
    creds = [float(r.get("credits_used") or 0.0) for r in ordered]
    usd = [float(r.get("estimated_list_usd") or 0.0) for r in ordered]

    out_doc = {
        "provider": provider,
        "label": cfg["label"],
        "request_spec": cfg["request_spec"],
        "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_charts": len(ordered),
        "n_errors": sum(1 for r in ordered if r.get("status") == "error"),
        "n_empty_series": sum(1 for r in ordered if not (r.get("prediction") or {}).get("series")),
        "batch_wall_seconds": round(time.perf_counter() - t_batch, 2),
        "mean_latency_s": round(statistics.mean(lats), 3) if lats else None,
        "median_latency_s": round(statistics.median(lats), 3) if lats else None,
        "p95_latency_s": round(sorted(lats)[min(len(lats) - 1, int(0.95 * len(lats)))], 3) if lats else None,
        "mean_api_duration_s": round(statistics.mean(api_durs), 3) if api_durs else None,
        "median_api_duration_s": round(statistics.median(api_durs), 3) if api_durs else None,
        "p95_api_duration_s": round(sorted(api_durs)[min(len(api_durs) - 1, int(0.95 * len(api_durs)))], 3) if api_durs else None,
        "total_credits": round(sum(creds), 2),
        "mean_list_usd": round(statistics.mean(usd), 5) if usd else None,
        "timings_s": {r["chart_id"]: r.get("latency_s") for r in ordered},
        "predictions": {r["chart_id"]: r.get("prediction") or {"series": []} for r in ordered},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_doc


def reparse_raw_dir(
    provider: str,
    data_dir: Path,
    raw_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Deterministically re-parse saved raw vendor responses into harness `{predictions: ...}` offline."""
    if provider not in PROVIDER_CONFIGS:
        raise ValueError(f"Unsupported provider '{provider}'.")
    cfg = PROVIDER_CONFIGS[provider]
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    ordered: list[dict[str, Any]] = []
    for entry in manifest["charts"]:
        cid = entry["chart_id"]
        ckpt = raw_dir / f"{cid}.json"
        if not ckpt.is_file():
            ordered.append({"chart_id": cid, "status": "missing", "prediction": {"series": []}})
            continue
        rec = json.loads(ckpt.read_text(encoding="utf-8"))
        if rec.get("status") != "error":
            if provider == "pulse":
                pred = pulse_charts_to_series(
                    {"charts": rec.get("charts_raw") or []},
                    fallback_markdown=str(rec.get("fallback_markdown") or ""),
                )
            elif provider == "reducto":
                pred = reducto_chart_data_to_series(
                    rec.get("chart_data_raw") or [],
                    fallback_markdown=str(rec.get("markdown") or ""),
                )
            elif provider in ("extend", "llamaparse"):
                pred = parse_table_to_series(str(rec.get("markdown") or ""))
            else:
                pred = parse_table_to_series(str(rec.get("raw_text") or rec.get("markdown") or ""))
            rec["prediction"] = pred
        ordered.append(rec)

    lats = [r["latency_s"] for r in ordered if r.get("latency_s") is not None]
    api_durs = [r["api_duration_s"] for r in ordered if r.get("api_duration_s") is not None]
    creds = [float(r.get("credits_used") or 0.0) for r in ordered]
    usd = [float(r.get("estimated_list_usd") or 0.0) for r in ordered]
    out_doc = {
        "provider": provider,
        "label": cfg["label"],
        "request_spec": cfg["request_spec"],
        "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_charts": len(ordered),
        "n_errors": sum(1 for r in ordered if r.get("status") in ("error", "missing")),
        "n_empty_series": sum(1 for r in ordered if not (r.get("prediction") or {}).get("series")),
        "mean_latency_s": round(statistics.mean(lats), 3) if lats else None,
        "median_latency_s": round(statistics.median(lats), 3) if lats else None,
        "p95_latency_s": round(sorted(lats)[min(len(lats) - 1, int(0.95 * len(lats)))], 3) if lats else None,
        "mean_api_duration_s": round(statistics.mean(api_durs), 3) if api_durs else None,
        "median_api_duration_s": round(statistics.median(api_durs), 3) if api_durs else None,
        "p95_api_duration_s": round(sorted(api_durs)[min(len(api_durs) - 1, int(0.95 * len(api_durs)))], 3) if api_durs else None,
        "total_credits": round(sum(creds), 2),
        "mean_list_usd": round(statistics.mean(usd), 5) if usd else None,
        "timings_s": {r["chart_id"]: r.get("latency_s") for r in ordered},
        "predictions": {r["chart_id"]: r.get("prediction") or {"series": []} for r in ordered},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_doc
