"""Document text extraction and OCR engine for PDF, JPG, and PNG invoices."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import pytesseract
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUPPORTED_PDF_EXTENSIONS = {".pdf"}
DEFAULT_WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")

DATE_NOT_DETECTED = "Not Detected"
DATE_NEEDS_VERIFICATION = "Needs Verification"
UNRESOLVED_DATE_MARKERS = {"", DATE_NOT_DETECTED, DATE_NEEDS_VERIFICATION, "N/A", "Unknown"}

# DD-MM-YYYY and DD/MM/YYYY precede MM-DD-YYYY / MM/DD/YYYY per standard invoice conventions.
MONTH_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%d.%m.%Y",
    "%d %B %Y",
    "%d %b %Y",
    "%d-%B-%Y",
    "%d-%b-%Y",
    "%d %B, %Y",
    "%d %b, %Y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%B %d %Y",
    "%b %d %Y",
    "%m-%d-%Y",
    "%m/%d/%Y",
)

_MONTH_PATTERN = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)

_DATE_TOKEN_PATTERN = (
    r"(?<![A-Za-z0-9\-\/])("
    r"\d{4}\s*[\/\-]\s*\d{1,2}\s*[\/\-]\s*\d{1,2}"
    r"|\d{1,2}\s*[\/\-\.]\s*\d{1,2}\s*[\/\-\.]\s*\d{4}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?[\s\-]+{_MONTH_PATTERN},?[\s\-]+\d{{4}}"
    rf"|{_MONTH_PATTERN}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}"
    r")(?![A-Za-z0-9\-\/])"
)
_DATE_TOKEN_RE = re.compile(_DATE_TOKEN_PATTERN, flags=re.IGNORECASE)

_EXCLUDED_DATE_LABEL_RE = re.compile(
    r"(?:"
    r"warranty\s*(?:expir\w*|end(?:\s*date)?|valid\s*(?:until|till|thru|through))"
    r"|expir(?:y|es|ation)\s*(?:date|on)?"
    r"|valid\s*(?:until|till|thru|through)"
    r"|coverage\s*(?:end|until)"
    r"|claim\s*(?:date|filed|submitted)"
    r"|date\s*of\s*claim"
    r"|submission\s*date|report\s*date|due\s*date|payment\s*due"
    r"|mfg\.?\s*date|manufactur(?:ing|ed)\s*date"
    r"|date\s*of\s*birth|dob|print(?:ed)?\s*date|generated\s*(?:on|date)"
    r"|ship(?:ped|ping)?\s*date|delivery\s*date"
    r"|invoice\s*(?:no\.?|number|#)|inv\.?\s*(?:no\.?|number|#)"
    r"|bill\s*(?:no\.?|number|#)|receipt\s*(?:no\.?|number|#)"
    r"|order\s*(?:no\.?|number|#|id)|serial\s*(?:no\.?|number|#)"
    r")\b",
    flags=re.IGNORECASE,
)

_PURCHASE_DATE_LABEL_RE = re.compile(
    r"(?:purchase\s*date|date\s*of\s*purchase|purchased?\s*on|bought\s*on|sale\s*date|transaction\s*date|order\s*date)\b",
    flags=re.IGNORECASE,
)

_INVOICE_DATE_LABEL_RE = re.compile(
    r"(?:tax\s*invoice\s*date|invoice\s*date|inv\.?\s*date|date\s*of\s*invoice|bill\s*date|billing\s*date|receipt\s*date)\b",
    flags=re.IGNORECASE,
)

_GENERIC_DATE_LABEL_RE = re.compile(r"(?:^|[\s|;])(?:dated?|date)\s*[:\-]?\s*$", flags=re.IGNORECASE)

_KNOWN_LABEL_LINE_RE = re.compile(
    r"^(?:"
    r"(?:tax\s*)?invoice\s*(?:no\.?|number|#|id|date)"
    r"|inv\.?\s*(?:no\.?|number|#|date)"
    r"|bill\s*(?:no\.?|number|#|date)|receipt\s*(?:no\.?|number|#|date)"
    r"|order\s*(?:no\.?|number|#|id|date)"
    r"|purchase\s*date|date\s*of\s*purchase|warranty\s*(?:expir|valid|info)"
    r"|claim\s*date|date\s*of\s*claim|due\s*date"
    r"|customer(?:\s*name)?|buyer(?:\s*name)?|bill(?:ed)?\s*to|sold\s*to|ship\s*to"
    r"|seller(?:\s*details|\s*name)?|sold\s*by|vendor|merchant|retailer|dealer"
    r"|product(?:\s*name)?|item(?:\s*name|\s*description)?|description|model(?:\s*no\.?|\s*number|\s*#)?"
    r"|serial(?:\s*no\.?|\s*number|#)?|s/n|imei|sku|qty|quantity|unit\s*price|price|amount|subtotal|total|tax|gstin"
    r"|email|e-mail|phone|mobile|tel|address|billing\s*address|payment"
    r")\b",
    flags=re.IGNORECASE,
)


@dataclass
class ExtractionResult:
    """Structured output from invoice PDF parsing or image OCR."""

    success: bool
    file_type: str
    raw_text: str = ""
    invoice_number: str = ""
    invoice_date: str = DATE_NOT_DETECTED
    purchase_date: str = DATE_NOT_DETECTED
    product_name: str = ""
    model_number: str = ""
    serial_number: str = ""
    customer_name: str = ""
    seller_details: str = ""
    product_details: str = ""
    warnings: list[str] = field(default_factory=list)
    error_message: str = ""
    ocr_engine_used: str = ""

    @property
    def char_count(self) -> int:
        return len(self.raw_text.strip())

    def to_metadata_dict(self) -> dict[str, str]:
        """Return all extracted invoice metadata fields as a flat dictionary."""
        return {
            "invoice_number": self.invoice_number,
            "invoice_date": self.invoice_date,
            "purchase_date": self.purchase_date,
            "product_name": self.product_name,
            "model_number": self.model_number,
            "serial_number": self.serial_number,
            "customer_name": self.customer_name,
            "seller_details": self.seller_details,
            "product_details": self.product_details,
        }


def resolve_tesseract_cmd() -> str | None:
    """Locate the Tesseract executable across env config, PATH, and standard Windows install."""
    env_cmd = os.getenv("TESSERACT_CMD", "").strip()
    if env_cmd and Path(env_cmd).exists():
        return env_cmd

    path_cmd = shutil.which("tesseract")
    if path_cmd:
        return path_cmd

    if DEFAULT_WINDOWS_TESSERACT.exists():
        return str(DEFAULT_WINDOWS_TESSERACT)

    return None


def is_tesseract_available() -> tuple[bool, str]:
    """Check whether Tesseract OCR binary is accessible."""
    cmd = resolve_tesseract_cmd()
    if not cmd:
        return False, "Tesseract OCR executable not found."
    return True, cmd


def is_confident_iso_date(value: str | None) -> bool:
    """Return True if value is a confident YYYY-MM-DD date string."""
    if not value:
        return False
    cleaned = str(value).strip()
    if cleaned in UNRESOLVED_DATE_MARKERS:
        return False
    try:
        datetime.strptime(cleaned, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def clean_ocr_text(text: str) -> str:
    """Normalize OCR and PDF extracted text while preserving meaningful line structure."""
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove zero-width / soft-hyphen characters and normalize non-breaking spaces.
    normalized = re.sub(r"[\u200b\u200c\u200d\ufeff\u00ad]", "", normalized)
    normalized = normalized.replace("\u00a0", " ")
    # Normalize unicode dashes, smart quotes, and full-width punctuation common in PDFs/OCR.
    normalized = re.sub(r"[\u2010-\u2015\u2212]", "-", normalized)
    normalized = normalized.replace("\u2018", "'").replace("\u2019", "'")
    normalized = normalized.replace("\u201c", '"').replace("\u201d", '"')
    normalized = normalized.replace("\uff1a", ":").replace("\uff0f", "/")
    # Strip non-printable control characters except newline and tab.
    normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", normalized)

    cleaned_lines: list[str] = []
    for raw_line in normalized.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        cleaned_lines.append(line)

    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _repair_numeric_date_ocr(raw_date: str) -> str:
    """Repair common OCR letter-for-digit confusions inside numeric separator dates."""
    if not re.search(r"[\/\-\.]", raw_date):
        return raw_date
    # Only repair when string is predominantly digits + separators (not month names).
    if re.search(r"[A-Za-z]{2,}", raw_date):
        return raw_date
    trans = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1"})
    return raw_date.translate(trans)


def _parse_date_candidate(raw_date: str) -> str:
    """Parse a date token into YYYY-MM-DD or return empty string if invalid."""
    cleaned = _repair_numeric_date_ocr(raw_date.strip())
    # Collapse accidental OCR spaces around numeric separators (e.g. "15 / 03 / 2026").
    cleaned = re.sub(r"(\d)\s*([\/\-\.])\s*(\d)", r"\1\2\3", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned.replace(",", ", ")).replace(" ,", ",").strip()
    cleaned = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", cleaned, flags=re.IGNORECASE)
    # Normalize "15-March-2026" or "15 March-2026" month-word dashes when comma absent.
    for fmt in MONTH_DATE_FORMATS:
        try:
            dt = datetime.strptime(cleaned, fmt)
            if 1995 <= dt.year <= 2035:
                return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return ""


def _strip_format_hints(label_segment: str) -> str:
    """Remove parenthetical date format hints such as '(DD/MM/YYYY)' from a label segment."""
    cleaned = re.sub(r"\([^)]{1,24}\)", " ", label_segment)
    return re.sub(r"[:\-\s]+$", "", cleaned).strip()


def _classify_date_context(context: str) -> str:
    """Classify a preceding label context as excluded, purchase, invoice, generic, or unlabeled."""
    if not context or not context.strip():
        return "unlabeled"

    # Focus on the trailing segment after field separators on the same line.
    tail = re.split(r"[|;\t]+", context)[-1].strip()
    tail_no_hint = _strip_format_hints(tail)
    if not tail_no_hint:
        return "unlabeled"

    if _EXCLUDED_DATE_LABEL_RE.search(tail_no_hint):
        return "excluded"
    if _PURCHASE_DATE_LABEL_RE.search(tail_no_hint):
        return "purchase"
    if _INVOICE_DATE_LABEL_RE.search(tail_no_hint):
        return "invoice"
    if _GENERIC_DATE_LABEL_RE.search(tail_no_hint):
        return "generic"
    return "unlabeled"


def _extract_invoice_and_purchase_dates(text: str) -> tuple[str, str, list[str]]:
    """Extract invoice_date and purchase_date using nearby labels, avoiding non-purchase dates."""
    if not text or not text.strip():
        return DATE_NOT_DETECTED, DATE_NOT_DETECTED, []

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    purchase_dates: list[str] = []
    invoice_dates: list[str] = []
    generic_dates: list[str] = []
    unlabeled_dates: list[str] = []
    malformed_purchase = False
    malformed_invoice = False
    warnings: list[str] = []

    for idx, line in enumerate(lines):
        matches = list(_DATE_TOKEN_RE.finditer(line))

        if not matches:
            # Check for explicit label followed by invalid/unparseable date text on same line.
            if _PURCHASE_DATE_LABEL_RE.search(line) and not _EXCLUDED_DATE_LABEL_RE.search(line):
                after = re.split(r"[:\-]", line, maxsplit=1)[-1].strip() if (":" in line or "-" in line) else ""
                if after and after.lower() not in {"n/a", "na", "none", "not available", "-"} and not _KNOWN_LABEL_LINE_RE.match(after):
                    malformed_purchase = True
            elif _INVOICE_DATE_LABEL_RE.search(line) and not _EXCLUDED_DATE_LABEL_RE.search(line):
                after = re.split(r"[:\-]", line, maxsplit=1)[-1].strip() if (":" in line or "-" in line) else ""
                if after and after.lower() not in {"n/a", "na", "none", "not available", "-"} and not _KNOWN_LABEL_LINE_RE.match(after):
                    malformed_invoice = True
            continue

        prev_end = 0
        for m_idx, match in enumerate(matches):
            raw_token = match.group(1)
            local_prefix = line[prev_end:match.start()].strip()
            prev_end = match.end()

            role = _classify_date_context(local_prefix)
            # If the date starts the line (or has no inline label), inspect the immediately preceding line.
            if role == "unlabeled" and m_idx == 0 and idx > 0:
                prev_line = lines[idx - 1]
                # Only inherit label from previous line if previous line did not itself contain a date.
                if not _DATE_TOKEN_RE.search(prev_line):
                    prev_role = _classify_date_context(prev_line)
                    if prev_role != "unlabeled":
                        role = prev_role

            if role == "excluded":
                continue

            parsed = _parse_date_candidate(raw_token)
            if not parsed:
                if role == "purchase":
                    malformed_purchase = True
                elif role == "invoice":
                    malformed_invoice = True
                continue

            if role == "purchase":
                if parsed not in purchase_dates:
                    purchase_dates.append(parsed)
            elif role == "invoice":
                if parsed not in invoice_dates:
                    invoice_dates.append(parsed)
            elif role == "generic":
                if parsed not in generic_dates:
                    generic_dates.append(parsed)
            else:
                if parsed not in unlabeled_dates:
                    unlabeled_dates.append(parsed)

    # Resolve Invoice Date
    if len(invoice_dates) == 1 and not malformed_invoice:
        resolved_invoice_date = invoice_dates[0]
    elif len(invoice_dates) > 1 or malformed_invoice:
        resolved_invoice_date = DATE_NEEDS_VERIFICATION
        warnings.append(
            "Multiple or ambiguous invoice dates detected; manual verification is required."
        )
    elif len(generic_dates) == 1 and not purchase_dates:
        resolved_invoice_date = generic_dates[0]
    elif len(generic_dates) > 1:
        resolved_invoice_date = DATE_NEEDS_VERIFICATION
        warnings.append("Multiple generic 'Date' entries found; invoice date needs verification.")
    else:
        resolved_invoice_date = DATE_NOT_DETECTED

    # Resolve Purchase Date (Purchase Date labels -> Invoice Date label -> Generic Date label)
    if len(purchase_dates) == 1 and not malformed_purchase:
        resolved_purchase_date = purchase_dates[0]
    elif len(purchase_dates) > 1 or malformed_purchase:
        resolved_purchase_date = DATE_NEEDS_VERIFICATION
        warnings.append(
            "Purchase date appears ambiguous or malformed in document text and needs verification."
        )
    elif is_confident_iso_date(resolved_invoice_date):
        resolved_purchase_date = resolved_invoice_date
    elif len(generic_dates) == 1:
        resolved_purchase_date = generic_dates[0]
    elif len(generic_dates) > 1 or resolved_invoice_date == DATE_NEEDS_VERIFICATION:
        resolved_purchase_date = DATE_NEEDS_VERIFICATION
    elif unlabeled_dates:
        resolved_purchase_date = DATE_NEEDS_VERIFICATION
        if resolved_invoice_date == DATE_NOT_DETECTED:
            resolved_invoice_date = DATE_NEEDS_VERIFICATION
        warnings.append(
            f"Found unlabeled date(s) ({', '.join(unlabeled_dates[:3])}) without a nearby Purchase/Invoice Date label; needs verification."
        )
    else:
        resolved_purchase_date = DATE_NOT_DETECTED

    return resolved_invoice_date, resolved_purchase_date, warnings


def _extract_invoice_number(text: str) -> str:
    """Extract invoice/bill/receipt number from same-line or next-line labels."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    same_line_patterns = [
        r"(?:tax\s*invoice|invoice|inv\.?|bill|receipt)\s*(?:no\.?|number|#|id)?\s*[:\-]\s*([A-Z0-9][A-Z0-9\-\/]{2,28})",
        r"(?:tax\s*invoice|invoice|inv\.?|bill|receipt)\s+(?:no\.?|number|#)\s+([A-Z0-9][A-Z0-9\-\/]{2,28})",
        r"(?:order)\s*(?:no\.?|number|#|id)\s*[:\-]\s*([A-Z0-9][A-Z0-9\-\/]{2,28})",
        r"\b(INV[\-\/]?[A-Z0-9\-\/]{3,24})\b",
    ]
    for pattern in same_line_patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            candidate = match.group(1).strip(" .,:;#|")
            if _is_valid_invoice_number(candidate):
                return candidate.upper()

    label_only_re = re.compile(
        r"^(?:tax\s*invoice|invoice|inv\.?|bill|receipt|order)\s*(?:no\.?|number|#|id)\.?\s*[:\-]?$",
        flags=re.IGNORECASE,
    )
    for idx, line in enumerate(lines[:-1]):
        if label_only_re.match(line):
            nxt = lines[idx + 1].strip(" .,:;#|")
            token = nxt.split()[0] if nxt else ""
            if _is_valid_invoice_number(token) and not _KNOWN_LABEL_LINE_RE.match(nxt):
                return token.upper()

    return ""


def _is_valid_invoice_number(candidate: str) -> bool:
    if not candidate or len(candidate) < 3:
        return False
    if not any(ch.isdigit() for ch in candidate):
        return False
    # Reject bare dates like 2026-03-10 or 15/03/2026 mistaken for invoice numbers.
    if _parse_date_candidate(candidate):
        return False
    if candidate.upper() in {"N/A", "NONE", "NA", "NULL"}:
        return False
    return True


def _clean_field_value(raw: str, max_len: int = 120) -> str:
    val = re.sub(r"\s+", " ", raw).strip(" .,:;-|\t")
    if val.lower() in {"", "n/a", "na", "none", "unknown", "not detected", "null"}:
        return ""
    return val[:max_len]


def _extract_labeled_value(
    lines: list[str],
    label_regex: re.Pattern[str],
    stop_regex: re.Pattern[str] | None = None,
    allow_next_line: bool = True,
) -> str:
    """Extract value from a label on the same line or the immediately following value line."""
    for idx, line in enumerate(lines):
        match = label_regex.search(line)
        if not match:
            continue

        remainder = line[match.end():].strip(" :-\t")
        if remainder:
            if stop_regex:
                remainder = stop_regex.split(remainder, maxsplit=1)[0]
            cleaned = _clean_field_value(remainder)
            if cleaned and not _KNOWN_LABEL_LINE_RE.match(cleaned):
                return cleaned

        if allow_next_line and idx + 1 < len(lines):
            # Only grab next line if the label occupied the end of the current line.
            trailing_raw = line[match.end():].strip(" :-\t")
            if not trailing_raw:
                nxt = lines[idx + 1].strip()
                if nxt and not _KNOWN_LABEL_LINE_RE.match(nxt):
                    if stop_regex:
                        nxt = stop_regex.split(nxt, maxsplit=1)[0]
                    cleaned = _clean_field_value(nxt)
                    if cleaned:
                        return cleaned
    return ""


def _extract_stacked_table_fields(lines: list[str]) -> dict[str, str]:
    """Handle PDF line-item tables where column headers are stacked above cell values."""
    header_aliases = {
        "description": "product_name",
        "item": "product_name",
        "item description": "product_name",
        "product": "product_name",
        "product name": "product_name",
        "model": "model_number",
        "model no": "model_number",
        "model no.": "model_number",
        "model number": "model_number",
        "qty": "qty",
        "quantity": "qty",
        "unit price": "price",
        "price": "price",
        "rate": "price",
        "amount": "amount",
        "total": "amount",
        "hsn": "hsn",
        "sku": "model_number",
    }

    def _normalize_header(line: str) -> str:
        base = re.sub(r"\([^)]*\)", "", line).strip(" :.-").lower()
        return re.sub(r"\s+", " ", base)

    for idx in range(len(lines)):
        headers: list[str] = []
        cursor = idx
        while cursor < len(lines) and len(headers) < 6:
            norm = _normalize_header(lines[cursor])
            if norm in header_aliases:
                headers.append(header_aliases[norm])
                cursor += 1
            else:
                break

        if len(headers) >= 3 and ("product_name" in headers or "model_number" in headers):
            result: dict[str, str] = {}
            for offset, field_key in enumerate(headers):
                val_idx = cursor + offset
                if val_idx >= len(lines):
                    break
                if field_key in {"product_name", "model_number"} and field_key not in result:
                    candidate = _clean_field_value(lines[val_idx])
                    if candidate and not _KNOWN_LABEL_LINE_RE.match(candidate):
                        result[field_key] = candidate
            if result:
                return result
    return {}


def _extract_serial_number(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    same_line_patterns = [
        r"(?:serial\s*(?:no\.?|number|#)|s\s*/\s*n|imei|service\s*tag)\s*[:\-]\s*([A-Z0-9][A-Z0-9\-\/]{2,30})",
        r"(?:serial\s*(?:no\.?|number|#)|s\s*/\s*n|imei)\s+([A-Z0-9][A-Z0-9\-\/]{2,30})",
    ]
    for pattern in same_line_patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            candidate = match.group(1).strip(" .,:;#|")
            if _is_valid_serial(candidate):
                return candidate.upper()

    label_only_re = re.compile(
        r"(?:serial\s*(?:no\.?|number|#)|s\s*/\s*n|imei|service\s*tag)\.?\s*[:\-]?\s*$",
        flags=re.IGNORECASE,
    )
    for idx, line in enumerate(lines[:-1]):
        if label_only_re.search(line):
            nxt = lines[idx + 1].strip(" .,:;#|")
            token = nxt.split()[0].strip(" .,:;#|") if nxt else ""
            if _is_valid_serial(token) and not _KNOWN_LABEL_LINE_RE.match(nxt):
                return token.upper()

    return ""


def _is_valid_serial(candidate: str) -> bool:
    if not candidate or len(candidate) < 3:
        return False
    if candidate.lower() in {"number", "no", "na", "n/a", "none", "unknown", "date"}:
        return False
    if not any(ch.isdigit() for ch in candidate):
        return False
    if _parse_date_candidate(candidate):
        return False
    return True


def _extract_product_name(lines: list[str], table_fields: dict[str, str]) -> str:
    label_re = re.compile(
        r"^(?:product\s*name|product\s*/\s*model|product|item\s*name|item\s*description|item|device|description)\b",
        flags=re.IGNORECASE,
    )
    stop_re = re.compile(
        r"\s*(?:\||\b(?:serial\s*(?:no\.?|number|#)?|s/n|model\s*(?:no\.?|number|#)?|qty|quantity|sku|price|amount)\s*[:\-])",
        flags=re.IGNORECASE,
    )
    extracted = _extract_labeled_value(lines, label_re, stop_regex=stop_re)
    if extracted:
        return extracted
    return table_fields.get("product_name", "")


def _extract_model_number(lines: list[str], table_fields: dict[str, str]) -> str:
    label_re = re.compile(
        r"^(?:model\s*(?:no\.?|number|name|#)|model|part\s*(?:no\.?|number)|sku)\b",
        flags=re.IGNORECASE,
    )
    stop_re = re.compile(
        r"\s*(?:\||\b(?:serial\s*(?:no\.?|number|#)?|s/n|qty|quantity|price|amount)\s*[:\-])",
        flags=re.IGNORECASE,
    )
    extracted = _extract_labeled_value(lines, label_re, stop_regex=stop_re)
    if extracted:
        return extracted
    return table_fields.get("model_number", "")


def _extract_customer_name(lines: list[str]) -> str:
    label_re = re.compile(
        r"^(?:customer\s*(?:name)?|buyer\s*(?:name)?|client\s*(?:name)?|bill(?:ed)?\s*to|sold\s*to|ship(?:ped)?\s*to)\b",
        flags=re.IGNORECASE,
    )
    stop_re = re.compile(
        r"\s*(?:\||\b(?:email|e-mail|phone|mobile|tel|address|invoice|date|unit|tax\s*no)\s*[:\-])",
        flags=re.IGNORECASE,
    )
    for idx, line in enumerate(lines):
        match = label_re.search(line)
        if not match:
            continue

        remainder = line[match.end():].strip(" :-\t|")
        # Strip trailing noise like ": :" or ": é"
        remainder = re.sub(r"[\:\s\|éèêë]+$", "", remainder).strip()
        if remainder and stop_re.split(remainder, maxsplit=1)[0].strip():
            cleaned = _clean_field_value(stop_re.split(remainder, maxsplit=1)[0])
            if cleaned and not _KNOWN_LABEL_LINE_RE.match(cleaned):
                return cleaned

        # Try next line(s) — common for "BILL TO:" stacked-label invoices
        if idx + 1 < len(lines):
            nxt = lines[idx + 1].strip(" :-\t|")
            # Strip trailing noise
            nxt = re.sub(r"[\:\s\|éèêë]+$", "", nxt).strip()
            if nxt and not _KNOWN_LABEL_LINE_RE.match(nxt) and not _DATE_TOKEN_RE.search(nxt):
                cleaned = _clean_field_value(stop_re.split(nxt, maxsplit=1)[0])
                if cleaned:
                    return cleaned
    return ""


def _extract_seller_details(lines: list[str]) -> str:
    # Pattern 1: explicit seller label (inline or stacked)
    label_re = re.compile(
        r"(?:seller\s*(?:details|name)?|sold\s*by|vendor|merchant|retailer|dealer|store|issued\s*by|from)\s*[:\-]?\s*",
        flags=re.IGNORECASE,
    )
    stop_re = re.compile(
        r"\s*(?:\||\b(?:invoice\s*(?:no\.?|number|#|date)|customer|bill\s*to|date\s*of\s*purchase|purchase\s*date)\s*[:\-])",
        flags=re.IGNORECASE,
    )
    for idx, line in enumerate(lines):
        match = label_re.search(line)
        if not match:
            continue
        # Reject if the matched portion is part of a different label sentence
        prefix = line[:match.start()].strip()
        if prefix and not re.search(r"[:\-,|]$", prefix):
            continue

        parts: list[str] = []
        remainder = line[match.end():].strip(" :-\t")
        if remainder:
            remainder = stop_re.split(remainder, maxsplit=1)[0]
            cleaned = _clean_field_value(remainder, max_len=140)
            if cleaned and not _KNOWN_LABEL_LINE_RE.match(cleaned):
                parts.append(cleaned)

        # Include up to 2 contiguous address/detail lines immediately below the seller header.
        for next_idx in range(idx + 1, min(idx + 3, len(lines))):
            nxt = lines[next_idx].strip()
            if not nxt or _KNOWN_LABEL_LINE_RE.match(nxt) or _DATE_TOKEN_RE.search(nxt):
                break
            if re.match(r"^(?:gstin|tin|pan|vat|tax\s*id)\b", nxt, flags=re.IGNORECASE):
                break
            cleaned_nxt = _clean_field_value(nxt, max_len=120)
            if cleaned_nxt:
                parts.append(cleaned_nxt)

        if parts:
            return ", ".join(parts)[:250]

    # Pattern 2: "TAX INVOICE" header — company name is typically the first content line
    # above or beside it, or the very first non-empty line of the document.
    tax_inv_idx = -1
    for idx, line in enumerate(lines):
        if re.match(r"^(?:tax\s*invoice|invoice|receipt|bill)\b", line, flags=re.IGNORECASE):
            tax_inv_idx = idx
            break

    if tax_inv_idx >= 0:
        # Look for a business name in the lines just before the invoice header or same line prefix.
        # Company name usually appears on the first line(s), is Title-cased or ALL-CAPS, > 3 chars.
        for candidate_idx in range(0, min(tax_inv_idx + 1, 3)):
            candidate_line = lines[candidate_idx].strip()
            # Strip the "TAX INVOICE" portion from the same line if present
            stripped = re.sub(r"\b(?:tax\s*invoice|invoice|receipt|bill)\b.*$", "", candidate_line, flags=re.IGNORECASE).strip(" :-\t")
            if stripped and len(stripped) > 3 and not _KNOWN_LABEL_LINE_RE.match(stripped) and not _DATE_TOKEN_RE.search(stripped):
                val = _clean_field_value(stripped, max_len=120)
                if val:
                    # Grab the next address line if it looks like an address
                    next_line = lines[candidate_idx + 1].strip() if candidate_idx + 1 < len(lines) else ""
                    if next_line and not _KNOWN_LABEL_LINE_RE.match(next_line) and not _DATE_TOKEN_RE.search(next_line) and not re.match(r"^(?:gstin|tin|pan|vat|tax)\b", next_line, flags=re.IGNORECASE):
                        next_cleaned = _clean_field_value(next_line, max_len=100)
                        if next_cleaned and next_cleaned.lower() != val.lower():
                            return f"{val}, {next_cleaned}"[:250]
                    return val

    return ""


def _extract_product_details(
    text: str,
    product_name: str = "",
    model_number: str = "",
    serial_number: str = "",
) -> str:
    structured_parts: list[str] = []
    if product_name:
        structured_parts.append(f"Product: {product_name}")
    if model_number and model_number.lower() != product_name.lower():
        structured_parts.append(f"Model: {model_number}")
    if serial_number:
        structured_parts.append(f"Serial: {serial_number}")
    if structured_parts:
        return " | ".join(structured_parts)[:300]

    # Fallback: scan text for meaningful product/item lines, skipping pure header rows.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    matched_lines: list[str] = []
    # Skip lines that are only table header tokens (no actual product values)
    _header_only_re = re.compile(
        r"^[#\d\s]*(?:description|item|product|model|qty|quantity|unit\s*price|amount|rate|total|s\.?\s*no\.?|sr\.?\s*no\.?)[:\s_\|\-]*"
        r"(?:description|item|product|model|qty|quantity|unit\s*price|amount|rate|total)?[:\s_\|\-]*$",
        flags=re.IGNORECASE,
    )
    keywords = ("product", "item", "model", "serial", "s/n", "sku", "description", "qty")

    for line in lines:
        lower = line.lower()
        if any(k in lower for k in keywords) and len(line) >= 5:
            if _header_only_re.match(line):
                continue
            if line not in matched_lines:
                matched_lines.append(line)
        if len(matched_lines) >= 4:
            break

    if not matched_lines and lines:
        matched_lines = [line for line in lines[:3] if len(line) > 3]

    return " | ".join(matched_lines)[:300]


def parse_invoice_metadata(text: str) -> dict[str, Any]:
    """Extract structured invoice metadata fields and date warnings from text."""
    cleaned_text = clean_ocr_text(text)
    if not cleaned_text:
        return {
            "invoice_number": "",
            "invoice_date": DATE_NOT_DETECTED,
            "purchase_date": DATE_NOT_DETECTED,
            "product_name": "",
            "model_number": "",
            "serial_number": "",
            "customer_name": "",
            "seller_details": "",
            "product_details": "",
            "warnings": [],
        }

    lines = [line.strip() for line in cleaned_text.splitlines() if line.strip()]
    invoice_number = _extract_invoice_number(cleaned_text)
    invoice_date, purchase_date, date_warnings = _extract_invoice_and_purchase_dates(cleaned_text)
    table_fields = _extract_stacked_table_fields(lines)
    product_name = _extract_product_name(lines, table_fields)
    model_number = _extract_model_number(lines, table_fields)
    serial_number = _extract_serial_number(cleaned_text)
    customer_name = _extract_customer_name(lines)
    seller_details = _extract_seller_details(lines)
    product_details = _extract_product_details(
        cleaned_text,
        product_name=product_name,
        model_number=model_number,
        serial_number=serial_number,
    )

    return {
        "invoice_number": invoice_number,
        "invoice_date": invoice_date,
        "purchase_date": purchase_date,
        "product_name": product_name,
        "model_number": model_number,
        "serial_number": serial_number,
        "customer_name": customer_name,
        "seller_details": seller_details,
        "product_details": product_details,
        "warnings": date_warnings,
    }


def parse_invoice_fields(text: str) -> tuple[str, str, str]:
    """Extract invoice number, purchase date (YYYY-MM-DD or status), and product snippet."""
    if not text or not text.strip():
        return "", DATE_NOT_DETECTED, ""
    meta = parse_invoice_metadata(text)
    return (
        meta["invoice_number"],
        meta["purchase_date"],
        meta["product_details"],
    )


def _preprocess_image_for_ocr(img: Image.Image) -> Image.Image:
    """Normalize orientation, transparency, scale, and contrast for Tesseract OCR."""
    oriented = ImageOps.exif_transpose(img)
    if oriented.mode in {"RGBA", "LA"} or (oriented.mode == "P" and "transparency" in oriented.info):
        rgba = oriented.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        oriented = Image.alpha_composite(background, rgba).convert("RGB")

    grayscale = ImageOps.grayscale(oriented)
    width, height = grayscale.size
    if width > 0 and height > 0 and max(width, height) < 1400:
        scale = min(2.0, 2600.0 / max(width, height))
        if scale > 1.1:
            new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
            grayscale = grayscale.resize(new_size, Image.Resampling.LANCZOS)

    autocontrast = ImageOps.autocontrast(grayscale, cutoff=1)
    return autocontrast.filter(ImageFilter.SHARPEN)


def _extract_from_pdf(file_bytes: bytes) -> ExtractionResult:
    if not file_bytes:
        return ExtractionResult(
            success=False,
            file_type="PDF",
            error_message="Uploaded PDF file is empty.",
        )
    try:
        reader = PdfReader(BytesIO(file_bytes))
        if reader.is_encrypted:
            try:
                decrypt_result = reader.decrypt("")
                if decrypt_result == 0:
                    return ExtractionResult(
                        success=False,
                        file_type="PDF",
                        error_message="This PDF is password-protected and cannot be read automatically.",
                    )
            except Exception:
                return ExtractionResult(
                    success=False,
                    file_type="PDF",
                    error_message="This PDF is encrypted and could not be unlocked.",
                )

        pages_text: list[str] = []
        for idx, page in enumerate(reader.pages):
            page_text = clean_ocr_text(page.extract_text() or "")
            if page_text:
                pages_text.append(f"--- Page {idx + 1} ---\n{page_text}")

        full_text = "\n\n".join(pages_text).strip()
        warnings: list[str] = []
        if not full_text:
            warnings.append(
                "No selectable text was found in this PDF. It may be a scanned image-only PDF; "
                "please upload a JPG/PNG screenshot or enter/verify invoice details manually."
            )
            return ExtractionResult(
                success=True,
                file_type="PDF",
                raw_text="",
                warnings=warnings,
                ocr_engine_used="PyPDF (No embedded text layer)",
            )

        meta = parse_invoice_metadata(full_text)
        warnings.extend(meta["warnings"])
        if not meta["invoice_number"]:
            warnings.append("Invoice number could not be automatically detected from PDF text.")
        if not is_confident_iso_date(meta["purchase_date"]):
            warnings.append("Purchase date could not be confidently extracted from PDF text.")

        return ExtractionResult(
            success=True,
            file_type="PDF",
            raw_text=full_text,
            invoice_number=meta["invoice_number"],
            invoice_date=meta["invoice_date"],
            purchase_date=meta["purchase_date"],
            product_name=meta["product_name"],
            model_number=meta["model_number"],
            serial_number=meta["serial_number"],
            customer_name=meta["customer_name"],
            seller_details=meta["seller_details"],
            product_details=meta["product_details"],
            warnings=warnings,
            ocr_engine_used="PyPDF Text Extraction",
        )
    except PdfReadError as exc:
        return ExtractionResult(
            success=False,
            file_type="PDF",
            error_message=f"Invalid or corrupted PDF file: {exc}",
        )
    except Exception as exc:
        return ExtractionResult(
            success=False,
            file_type="PDF",
            error_message=f"Unexpected error while reading PDF: {exc}",
        )


def _score_ocr_candidate(text: str, meta: dict[str, Any]) -> tuple[int, int]:
    """Score an OCR pass by structured fields found and alphanumeric character count."""
    field_hits = sum(
        [
            bool(meta["invoice_number"]),
            is_confident_iso_date(meta["purchase_date"]),
            bool(meta["product_name"]),
            bool(meta["serial_number"]),
            bool(meta["customer_name"]),
        ]
    )
    alnum_count = sum(ch.isalnum() for ch in text)
    return field_hits, alnum_count


def _extract_from_image(file_bytes: bytes, ext: str) -> ExtractionResult:
    if not file_bytes:
        return ExtractionResult(
            success=False,
            file_type=ext.upper().lstrip("."),
            error_message="Uploaded image file is empty.",
        )

    tesseract_cmd = resolve_tesseract_cmd()
    if not tesseract_cmd:
        return ExtractionResult(
            success=False,
            file_type=ext.upper().lstrip("."),
            error_message=(
                "Tesseract OCR is not installed or not found in PATH. "
                "Please install Tesseract OCR or set TESSERACT_CMD in .env."
            ),
        )
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    try:
        with Image.open(BytesIO(file_bytes)) as img:
            img.load()
            processed = _preprocess_image_for_ocr(img)
            primary_raw = pytesseract.image_to_string(processed, config="--psm 6")
            cleaned_text = clean_ocr_text(primary_raw)
            meta = parse_invoice_metadata(cleaned_text)

            # Fallback to auto page segmentation (--psm 3) only if primary pass missed key info.
            if len(cleaned_text) < 30 or (not meta["invoice_number"] and not is_confident_iso_date(meta["purchase_date"])):
                fallback_raw = pytesseract.image_to_string(processed, config="--psm 3")
                fallback_cleaned = clean_ocr_text(fallback_raw)
                fallback_meta = parse_invoice_metadata(fallback_cleaned)
                if _score_ocr_candidate(fallback_cleaned, fallback_meta) > _score_ocr_candidate(cleaned_text, meta):
                    cleaned_text = fallback_cleaned
                    meta = fallback_meta
    except UnidentifiedImageError:
        return ExtractionResult(
            success=False,
            file_type=ext.upper().lstrip("."),
            error_message="The uploaded file is not a valid JPG or PNG image.",
        )
    except pytesseract.TesseractError as exc:
        return ExtractionResult(
            success=False,
            file_type=ext.upper().lstrip("."),
            error_message=f"OCR engine failed to process image: {exc}",
        )
    except Exception as exc:
        return ExtractionResult(
            success=False,
            file_type=ext.upper().lstrip("."),
            error_message=f"Could not read image document: {exc}",
        )

    warnings: list[str] = []
    if len(cleaned_text) < 15:
        warnings.append(
            "Very little text was detected via OCR. Ensure the invoice image is sharp, well-lit, and uncropped."
        )

    warnings.extend(meta["warnings"])
    if cleaned_text and not meta["invoice_number"]:
        warnings.append("Invoice number was not clearly recognized in OCR output.")
    if cleaned_text and not is_confident_iso_date(meta["purchase_date"]):
        warnings.append("Purchase date was not clearly recognized in OCR output.")

    return ExtractionResult(
        success=True,
        file_type=ext.upper().lstrip("."),
        raw_text=cleaned_text,
        invoice_number=meta["invoice_number"],
        invoice_date=meta["invoice_date"],
        purchase_date=meta["purchase_date"],
        product_name=meta["product_name"],
        model_number=meta["model_number"],
        serial_number=meta["serial_number"],
        customer_name=meta["customer_name"],
        seller_details=meta["seller_details"],
        product_details=meta["product_details"],
        warnings=warnings,
        ocr_engine_used="PyTesseract OCR",
    )


def extract_document_text(filename: str, file_bytes: bytes) -> ExtractionResult:
    """Dispatch extraction for supported PDF, JPG, and PNG documents."""
    if not filename:
        return ExtractionResult(
            success=False,
            file_type="Unknown",
            error_message="No filename provided for uploaded document.",
        )

    ext = Path(filename).suffix.lower()
    if ext in SUPPORTED_PDF_EXTENSIONS:
        return _extract_from_pdf(file_bytes)
    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        return _extract_from_image(file_bytes, ext)

    return ExtractionResult(
        success=False,
        file_type=ext or "Unknown",
        error_message=f"Unsupported file format '{ext}'. Please upload a PDF, JPG, or PNG file.",
    )
