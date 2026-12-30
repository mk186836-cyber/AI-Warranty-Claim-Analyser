"""Warranty validation, deterministic rule-based claim analysis, and optional Gemini AI insights."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import requests
from dateutil.relativedelta import relativedelta

ADVISORY_DISCLAIMER = (
    "Advisory Decision Support Only: Automated rule-based checks and optional AI insights "
    "are intended to assist human reviewers and do not constitute a final legal or commercial decision."
)

EXCLUSION_KEYWORDS = (
    "dropped",
    "cracked",
    "shattered",
    "broken screen",
    "physical damage",
    "liquid",
    "water damage",
    "spilled",
    "submerged",
    "wet",
    "burned",
    "burnt",
    "lightning",
    "surge",
    "unauthorized repair",
    "tampered",
    "misuse",
    "abuse",
    "accident",
    "bent",
    "dented",
)

DEFECT_KEYWORDS = (
    "won't turn on",
    "not turning on",
    "power on",
    "no power",
    "battery",
    "overheating",
    "charging",
    "display flicker",
    "dead pixel",
    "boot loop",
    "sensor",
    "firmware",
    "speaker",
    "microphone",
    "motor",
    "motherboard",
    "factory defect",
    "malfunction",
    "stopped working",
)


@dataclass
class WarrantyValidationResult:
    """Result of validating warranty dates, completeness, and active status."""

    is_valid: bool
    warranty_status: str
    purchase_date: str
    claim_date: str
    warranty_duration_months: int
    warranty_expiry_date: str
    product_age_days: int
    days_remaining: int
    missing_fields: list[str] = field(default_factory=list)
    validation_notes: list[str] = field(default_factory=list)


@dataclass
class ClaimAnalysisResult:
    """Combined warranty validation, rule-based risk scoring, and optional Gemini findings."""

    warranty: WarrantyValidationResult
    risk_score: int
    risk_level: str
    recommendation: str
    explanation: str
    rule_findings: list[dict[str, Any]] = field(default_factory=list)
    missing_documents: list[dict[str, str]] = field(default_factory=list)
    ai_used: bool = False
    ai_status: str = "Not Configured (Rule-Based Analysis Only)"
    ai_findings: dict[str, Any] = field(default_factory=dict)
    advisory_disclaimer: str = ADVISORY_DISCLAIMER


UNRESOLVED_EXTRACTED_VALUES = {"", "not detected", "needs verification", "n/a", "na", "none", "unknown"}


def _to_date(value: date | datetime | str | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raw = str(value).strip()
    if not raw or raw.lower() in UNRESOLVED_EXTRACTED_VALUES:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    return None


def _is_resolved_extracted_date(value: Any) -> bool:
    return _to_date(value) is not None


def _resolve_extracted_metadata(claim_input: dict[str, Any]) -> dict[str, str]:
    """Merge structured extracted_invoice_metadata dict with top-level extracted_* fields."""
    nested = claim_input.get("extracted_invoice_metadata")
    base: dict[str, str] = {}
    if isinstance(nested, dict):
        for k, v in nested.items():
            if v is not None:
                base[str(k)] = str(v).strip()

    field_map = {
        "invoice_number": "extracted_invoice_number",
        "invoice_date": "extracted_invoice_date",
        "purchase_date": "extracted_purchase_date",
        "product_name": "extracted_product_name",
        "model_number": "extracted_model_number",
        "serial_number": "extracted_serial_number",
        "customer_name": "extracted_customer_name",
        "seller_details": "extracted_seller_details",
        "product_details": "extracted_product_details",
    }
    for meta_key, input_key in field_map.items():
        val = claim_input.get(input_key)
        if val is not None and str(val).strip():
            base[meta_key] = str(val).strip()
        elif meta_key not in base:
            base[meta_key] = ""
    return base


def validate_warranty(
    purchase_date: date | str | None,
    claim_date: date | str | None,
    warranty_duration_months: int,
    required_fields: dict[str, Any] | None = None,
) -> WarrantyValidationResult:
    """Calculate warranty expiry date, check date consistency, and detect missing info."""
    missing_fields: list[str] = []
    notes: list[str] = []

    if required_fields:
        for label, val in required_fields.items():
            if val is None or not str(val).strip():
                missing_fields.append(label)

    p_date = _to_date(purchase_date)
    c_date = _to_date(claim_date)

    if p_date is None:
        missing_fields.append("Purchase Date")
    if c_date is None:
        missing_fields.append("Claim Date")
    if warranty_duration_months is None or int(warranty_duration_months) <= 0:
        missing_fields.append("Warranty Duration")

    if p_date is None or c_date is None or int(warranty_duration_months or 0) <= 0:
        return WarrantyValidationResult(
            is_valid=False,
            warranty_status="Incomplete Data",
            purchase_date=str(purchase_date or ""),
            claim_date=str(claim_date or ""),
            warranty_duration_months=int(warranty_duration_months or 0),
            warranty_expiry_date="",
            product_age_days=0,
            days_remaining=0,
            missing_fields=sorted(set(missing_fields)),
            validation_notes=["Cannot calculate warranty expiry due to missing or invalid dates."],
        )

    months = int(warranty_duration_months)
    expiry_date = p_date + relativedelta(months=months)
    product_age_days = (c_date - p_date).days
    days_remaining = (expiry_date - c_date).days
    today = date.today()

    if c_date < p_date:
        notes.append(
            f"Claim date ({c_date.isoformat()}) precedes purchase date ({p_date.isoformat()})."
        )
        return WarrantyValidationResult(
            is_valid=False,
            warranty_status="Invalid Date Sequence",
            purchase_date=p_date.isoformat(),
            claim_date=c_date.isoformat(),
            warranty_duration_months=months,
            warranty_expiry_date=expiry_date.isoformat(),
            product_age_days=product_age_days,
            days_remaining=days_remaining,
            missing_fields=sorted(set(missing_fields)),
            validation_notes=notes,
        )

    if p_date > today:
        notes.append(f"Purchase date ({p_date.isoformat()}) is in the future.")
    if c_date > today:
        notes.append(f"Claim date ({c_date.isoformat()}) is in the future.")

    if c_date <= expiry_date:
        is_valid = p_date <= today
        status = "Valid (Active)" if is_valid else "Invalid Date Sequence"
        notes.append(
            f"Warranty is active on claim date with {days_remaining} day(s) remaining "
            f"(expires {expiry_date.isoformat()})."
        )
    else:
        is_valid = False
        status = "Expired"
        notes.append(
            f"Warranty expired on {expiry_date.isoformat()} "
            f"({abs(days_remaining)} day(s) prior to claim date)."
        )

    return WarrantyValidationResult(
        is_valid=is_valid,
        warranty_status=status,
        purchase_date=p_date.isoformat(),
        claim_date=c_date.isoformat(),
        warranty_duration_months=months,
        warranty_expiry_date=expiry_date.isoformat(),
        product_age_days=product_age_days,
        days_remaining=days_remaining,
        missing_fields=sorted(set(missing_fields)),
        validation_notes=notes,
    )


def is_gemini_configured() -> bool:
    """Return True if a non-placeholder GEMINI_API_KEY is available."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        return False
    placeholders = {"your_gemini_api_key_here", "your-api-key", "replace_me"}
    return key.lower() not in placeholders


def _call_gemini_analysis(payload: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Request supplementary claim narrative analysis from Gemini API if configured."""
    if not is_gemini_configured():
        return False, "Not Configured (Rule-Based Analysis Only)", {}

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    )

    prompt = (
        "You are assisting a human warranty claims specialist. Review the structured claim data "
        "and return ONLY valid JSON (no markdown fences) with these exact keys:\n"
        "- ai_summary: concise 2-3 sentence assessment of the claim context\n"
        "- damage_classification: one of ['Likely Manufacturing Defect', 'Possible Accidental/Physical Damage', 'Unclear / Needs Evidence']\n"
        "- consistency_observations: list of up to 3 short observations comparing claim form vs invoice OCR\n"
        "- follow_up_questions: list of up to 3 verification questions for a human reviewer\n"
        "- advisory_note: reminder that this output is advisory only\n\n"
        f"Claim Payload:\n{json.dumps(payload, indent=2)}"
    )

    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 600,
            "responseMimeType": "application/json",
        },
    }

    try:
        response = requests.post(
            endpoint,
            params={"key": api_key},
            json=body,
            timeout=15,
        )
        if response.status_code != 200:
            return (
                False,
                f"Gemini API returned HTTP {response.status_code}; fell back to rule-based analysis.",
                {},
            )

        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return False, "Gemini API returned no candidates; fell back to rule-based analysis.", {}

        parts = candidates[0].get("content", {}).get("parts", [])
        text_output = "".join(part.get("text", "") for part in parts).strip()
        text_output = re.sub(r"^```(?:json)?\s*|\s*```$", "", text_output, flags=re.IGNORECASE)
        parsed = json.loads(text_output)
        if not isinstance(parsed, dict):
            return False, "Gemini response was not a JSON object.", {}

        return True, f"Gemini AI Active ({model})", parsed
    except requests.Timeout:
        return False, "Gemini API request timed out; fell back to rule-based analysis.", {}
    except Exception as exc:
        return False, f"Gemini API unavailable ({exc}); fell back to rule-based analysis.", {}


def analyze_claim(
    claim_input: dict[str, Any],
    existing_duplicates: list[dict[str, Any]] | None = None,
    use_gemini: bool = True,
) -> ClaimAnalysisResult:
    """Run deterministic warranty & risk analysis, plus optional Gemini AI review."""
    required_fields = {
        "Customer Name": claim_input.get("customer_name"),
        "Email": claim_input.get("email"),
        "Phone": claim_input.get("phone"),
        "Product Name": claim_input.get("product_name"),
        "Product Category": claim_input.get("product_category"),
        "Serial Number": claim_input.get("serial_number"),
        "Problem Description": claim_input.get("problem_description"),
    }

    warranty = validate_warranty(
        purchase_date=claim_input.get("purchase_date"),
        claim_date=claim_input.get("claim_date"),
        warranty_duration_months=int(claim_input.get("warranty_duration_months") or 0),
        required_fields=required_fields,
    )

    findings: list[dict[str, Any]] = []
    score = 0

    # 1. Warranty Validity Check
    if warranty.warranty_status == "Valid (Active)":
        findings.append(
            {
                "factor": "Warranty Validity",
                "impact": 0,
                "severity": "ok",
                "detail": f"Active coverage ({warranty.days_remaining} days remaining until {warranty.warranty_expiry_date}).",
            }
        )
    elif warranty.warranty_status == "Expired":
        score += 42
        findings.append(
            {
                "factor": "Warranty Validity",
                "impact": 42,
                "severity": "high",
                "detail": f"Warranty expired on {warranty.warranty_expiry_date} ({abs(warranty.days_remaining)} days overdue).",
            }
        )
    else:
        score += 45
        findings.append(
            {
                "factor": "Warranty Validity",
                "impact": 45,
                "severity": "high",
                "detail": "; ".join(warranty.validation_notes) or "Invalid or incomplete warranty dates.",
            }
        )

    # 2. Product Age & Timing Patterns
    if warranty.warranty_status == "Valid (Active)":
        if 0 <= warranty.product_age_days <= 3:
            score += 8
            findings.append(
                {
                    "factor": "Product Age & Timing",
                    "impact": 8,
                    "severity": "low",
                    "detail": f"Claim filed {warranty.product_age_days} day(s) after purchase (early-life / DOA check).",
                }
            )
        elif 0 <= warranty.days_remaining <= 14:
            score += 12
            findings.append(
                {
                    "factor": "Product Age & Timing",
                    "impact": 12,
                    "severity": "medium",
                    "detail": f"Claim filed within final 14 days of warranty ({warranty.days_remaining} day(s) left).",
                }
            )
        else:
            findings.append(
                {
                    "factor": "Product Age & Timing",
                    "impact": 0,
                    "severity": "ok",
                    "detail": f"Product age at claim is {warranty.product_age_days} day(s), within normal warranty window.",
                }
            )

    # 3. Claim Reason / Problem Description Analysis
    problem_text = str(claim_input.get("problem_description", "")).strip()
    problem_lower = problem_text.lower()
    matched_exclusions = [kw for kw in EXCLUSION_KEYWORDS if kw in problem_lower]
    matched_defects = [kw for kw in DEFECT_KEYWORDS if kw in problem_lower]

    has_exclusion = len(matched_exclusions) > 0
    if has_exclusion:
        score += 32
        findings.append(
            {
                "factor": "Claim Reason (Exclusion Indicators)",
                "impact": 32,
                "severity": "high",
                "detail": (
                    "Problem description mentions potential accidental/physical/liquid exclusion terms: "
                    + ", ".join(matched_exclusions[:4])
                    + "."
                ),
            }
        )
    elif len(problem_text) < 20:
        score += 15
        findings.append(
            {
                "factor": "Claim Reason (Insufficient Detail)",
                "impact": 15,
                "severity": "medium",
                "detail": "Problem description is very brief (< 20 characters); symptom details are insufficient.",
            }
        )
    elif matched_defects:
        findings.append(
            {
                "factor": "Claim Reason (Defect Pattern)",
                "impact": 0,
                "severity": "ok",
                "detail": "Description aligns with typical functional/manufacturing defect symptoms ("
                + ", ".join(matched_defects[:3])
                + ").",
            }
        )
    else:
        score += 6
        findings.append(
            {
                "factor": "Claim Reason",
                "impact": 6,
                "severity": "low",
                "detail": "Description recorded; requires standard technician verification of root cause.",
            }
        )

    # 4. Invoice Availability & Extraction Quality
    extracted_meta = _resolve_extracted_metadata(claim_input)
    invoice_uploaded = bool(claim_input.get("invoice_uploaded"))
    extracted_text = str(claim_input.get("extracted_text", "")).strip()
    extracted_invoice_no = extracted_meta["invoice_number"]
    extracted_invoice_date = extracted_meta["invoice_date"]
    extracted_purchase_date = extracted_meta["purchase_date"]
    extracted_product_name = extracted_meta["product_name"]
    extracted_model_number = extracted_meta["model_number"]
    extracted_serial_number = extracted_meta["serial_number"]
    extracted_customer_name = extracted_meta["customer_name"]
    extracted_seller_details = extracted_meta["seller_details"]
    extracted_product_details = extracted_meta["product_details"]
    extraction_error = str(claim_input.get("extraction_error", "")).strip()

    if not invoice_uploaded:
        score += 25
        findings.append(
            {
                "factor": "Invoice Availability",
                "impact": 25,
                "severity": "high",
                "detail": "No purchase invoice or receipt document was uploaded.",
            }
        )
    elif extraction_error or len(extracted_text) < 15:
        score += 18
        findings.append(
            {
                "factor": "Invoice Readability",
                "impact": 18,
                "severity": "medium",
                "detail": extraction_error
                or "Uploaded document yielded little or no readable text during OCR/PDF extraction.",
            }
        )
    else:
        findings.append(
            {
                "factor": "Invoice Availability",
                "impact": 0,
                "severity": "ok",
                "detail": (
                    f"Invoice uploaded and text extracted ({len(extracted_text)} chars"
                    + (f", Invoice #{extracted_invoice_no}" if extracted_invoice_no else "")
                    + ")."
                ),
            }
        )

    # 5. Inconsistent Information Check
    has_inconsistency = False
    has_resolved_extracted_date = _is_resolved_extracted_date(extracted_purchase_date)
    if has_resolved_extracted_date and warranty.purchase_date:
        form_dt = _to_date(warranty.purchase_date)
        inv_dt = _to_date(extracted_purchase_date)
        if form_dt and inv_dt:
            diff_days = abs((form_dt - inv_dt).days)
            if diff_days > 1:
                has_inconsistency = True
                score += 24
                findings.append(
                    {
                        "factor": "Date Consistency (Form vs. Invoice)",
                        "impact": 24,
                        "severity": "high",
                        "detail": (
                            f"Submitted purchase date ({form_dt.isoformat()}) differs from extracted "
                            f"invoice date ({inv_dt.isoformat()}) by {diff_days} day(s)."
                        ),
                    }
                )
            else:
                findings.append(
                    {
                        "factor": "Date Consistency (Form vs. Invoice)",
                        "impact": 0,
                        "severity": "ok",
                        "detail": f"Submitted purchase date matches extracted invoice date ({inv_dt.isoformat()}).",
                    }
                )
    elif invoice_uploaded and extracted_purchase_date == "Needs Verification":
        score += 10
        findings.append(
            {
                "factor": "Invoice Purchase Date Verification",
                "impact": 10,
                "severity": "medium",
                "detail": "Extracted invoice purchase date is ambiguous or unlabeled and requires manual verification.",
            }
        )

    product_name = str(claim_input.get("product_name", "")).strip()
    serial_number = str(claim_input.get("serial_number", "")).strip()
    if (len(extracted_text) >= 40 or extracted_product_name or extracted_serial_number) and product_name:
        ext_lower = extracted_text.lower()
        tokens = [t for t in re.split(r"[\s\-_/]+", product_name.lower()) if len(t) >= 3]
        serial_hit = bool(
            serial_number
            and len(serial_number) >= 4
            and (
                serial_number.lower() in ext_lower
                or (
                    extracted_serial_number
                    and serial_number.lower() == extracted_serial_number.lower()
                )
            )
        )
        serial_mismatch = bool(
            serial_number
            and len(serial_number) >= 4
            and extracted_serial_number
            and len(extracted_serial_number) >= 4
            and not serial_hit
        )
        extracted_prod_corpus = f"{ext_lower} {extracted_product_name.lower()} {extracted_model_number.lower()}"
        product_hit = any(tok in extracted_prod_corpus for tok in tokens)
        if serial_mismatch or (not serial_hit and not product_hit):
            has_inconsistency = True
            score += 12
            detail_msg = (
                f"Submitted serial ({serial_number}) does not match extracted invoice serial ({extracted_serial_number})."
                if serial_mismatch
                else (
                    "Neither the submitted product name keywords nor serial number were detected "
                    "in the extracted invoice text."
                )
            )
            findings.append(
                {
                    "factor": "Product / Serial Match",
                    "impact": 12,
                    "severity": "medium",
                    "detail": detail_msg,
                }
            )
        else:
            findings.append(
                {
                    "factor": "Product / Serial Match",
                    "impact": 0,
                    "severity": "ok",
                    "detail": "Product or serial identifier matched within extracted invoice metadata/text.",
                }
            )

    # 6. Duplicate Claim Indicators
    duplicates = existing_duplicates or []
    if duplicates:
        refs = ", ".join(d.get("claim_reference", f"#{d.get('id')}") for d in duplicates[:3])
        same_serial = any(
            str(d.get("serial_number", "")).strip().lower() == serial_number.lower()
            for d in duplicates
            if serial_number
        )
        same_inv = any(
            extracted_invoice_no
            and str(d.get("extracted_invoice_number", "")).strip().lower()
            == extracted_invoice_no.lower()
            for d in duplicates
        )
        dup_impact = 30 if (same_serial or same_inv) else 20
        score += dup_impact
        findings.append(
            {
                "factor": "Duplicate Claim Indicator",
                "impact": dup_impact,
                "severity": "high",
                "detail": (
                    f"Found {len(duplicates)} prior claim(s) sharing serial, invoice, or customer+product ({refs})."
                ),
            }
        )
    else:
        findings.append(
            {
                "factor": "Duplicate Claim Indicator",
                "impact": 0,
                "severity": "ok",
                "detail": "No matching serial number, invoice number, or duplicate product claims found in database.",
            }
        )

    # 7. Missing Fields Penalty
    if warranty.missing_fields:
        score += min(20, 5 * len(warranty.missing_fields))
        findings.append(
            {
                "factor": "Missing Required Information",
                "impact": min(20, 5 * len(warranty.missing_fields)),
                "severity": "medium",
                "detail": "Missing fields: " + ", ".join(warranty.missing_fields),
            }
        )

    # Missing Document Checklist
    missing_documents = [
        {
            "item": "Purchase Invoice / Receipt (PDF, JPG, or PNG)",
            "status": "Provided" if invoice_uploaded else "Missing",
            "detail": (
                f"Uploaded ({claim_input.get('invoice_filename', 'invoice')})"
                if invoice_uploaded
                else "Required proof of purchase is missing."
            ),
        },
        {
            "item": "Readable Invoice Text & Invoice Number",
            "status": (
                "Provided"
                if (invoice_uploaded and len(extracted_text) >= 15 and extracted_invoice_no)
                else ("Needs Verification" if invoice_uploaded else "Missing")
            ),
            "detail": (
                f"Detected Invoice #{extracted_invoice_no}"
                if extracted_invoice_no
                else "Invoice number not automatically detected; verify document clarity."
            ),
        },
        {
            "item": "Verified Purchase Date on Invoice",
            "status": (
                "Provided"
                if (has_resolved_extracted_date and not has_inconsistency)
                else ("Needs Verification" if invoice_uploaded else "Missing")
            ),
            "detail": (
                f"Invoice date extracted: {extracted_purchase_date}"
                if has_resolved_extracted_date
                else (
                    "Purchase date in invoice is ambiguous or unlabeled; needs manual verification."
                    if extracted_purchase_date == "Needs Verification"
                    else "Purchase date not detected in invoice text."
                )
            ),
        },
        {
            "item": "Serial Number & Detailed Symptom Description",
            "status": (
                "Provided"
                if (len(serial_number) >= 3 and len(problem_text) >= 20)
                else "Needs Verification"
            ),
            "detail": (
                "Serial number and symptom description supplied."
                if (len(serial_number) >= 3 and len(problem_text) >= 20)
                else "Ensure valid serial number and detailed failure symptoms (>= 20 chars)."
            ),
        },
    ]

    risk_score = max(0, min(100, int(score)))
    if risk_score >= 70:
        risk_level = "High"
    elif risk_score >= 35:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    if warranty.warranty_status == "Invalid Date Sequence":
        recommendation = "Reject"
    elif not warranty.is_valid and risk_score >= 60:
        recommendation = "Reject"
    elif risk_score >= 75:
        recommendation = "Reject"
    elif (
        risk_score >= 35
        or not invoice_uploaded
        or has_inconsistency
        or has_exclusion
        or bool(duplicates)
        or not warranty.is_valid
    ):
        recommendation = "Manual Review"
    else:
        recommendation = "Approve"

    key_reasons = [
        f"{f['factor']}: {f['detail']}"
        for f in findings
        if f["severity"] in {"high", "medium"}
    ]
    if not key_reasons:
        key_reasons = [
            f"Warranty is active until {warranty.warranty_expiry_date}.",
            "Invoice proof was provided with no duplicate or date consistency alerts.",
        ]

    explanation = (
        f"Rule-based assessment assigned a risk score of {risk_score}/100 ({risk_level} Risk) "
        f"with an advisory recommendation to {recommendation}. "
        + " ".join(key_reasons[:3])
        + f" [{ADVISORY_DISCLAIMER}]"
    )

    ai_used = False
    ai_status = "Skipped by User (Rule-Based Analysis Only)"
    ai_findings: dict[str, Any] = {}

    if use_gemini:
        gemini_payload = {
            "product_name": product_name,
            "product_category": claim_input.get("product_category", ""),
            "purchase_date": warranty.purchase_date,
            "claim_date": warranty.claim_date,
            "warranty_expiry_date": warranty.warranty_expiry_date,
            "warranty_status": warranty.warranty_status,
            "problem_description": problem_text[:800],
            "invoice_uploaded": invoice_uploaded,
            "extracted_invoice_number": extracted_invoice_no,
            "extracted_invoice_date": extracted_invoice_date,
            "extracted_purchase_date": extracted_purchase_date,
            "extracted_product_name": extracted_product_name,
            "extracted_model_number": extracted_model_number,
            "extracted_serial_number": extracted_serial_number,
            "extracted_customer_name": extracted_customer_name,
            "extracted_seller_details": extracted_seller_details,
            "extracted_product_details": extracted_product_details[:300],
            "rule_based_risk_score": risk_score,
            "rule_based_recommendation": recommendation,
        }
        ai_used, ai_status, ai_findings = _call_gemini_analysis(gemini_payload)

    return ClaimAnalysisResult(
        warranty=warranty,
        risk_score=risk_score,
        risk_level=risk_level,
        recommendation=recommendation,
        explanation=explanation,
        rule_findings=findings,
        missing_documents=missing_documents,
        ai_used=ai_used,
        ai_status=ai_status,
        ai_findings=ai_findings,
        advisory_disclaimer=ADVISORY_DISCLAIMER,
    )
