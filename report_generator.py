"""Professional PDF warranty claim assessment report generator using ReportLab."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from analyzer import ADVISORY_DISCLAIMER
from ocr_engine import parse_invoice_metadata

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    safe = escape(str(text if text is not None and str(text).strip() else "—"))
    return Paragraph(safe.replace("\n", "<br/>"), style)


def _risk_color(risk_level: str) -> colors.Color:
    lvl = (risk_level or "").lower()
    if lvl == "high":
        return colors.HexColor("#DC2626")
    if lvl == "medium":
        return colors.HexColor("#D97706")
    return colors.HexColor("#059669")


def _display_meta_value(value: Any, fallback: str = "Not Detected") -> str:
    text = str(value).strip() if value is not None else ""
    return text if text else fallback


def _resolve_report_invoice_metadata(claim: dict[str, Any]) -> dict[str, str]:
    """Combine stored claim metadata with structured fields parsed from extracted_text."""
    parsed: dict[str, Any] = {}
    extracted_text = str(claim.get("extracted_text") or "").strip()
    if extracted_text:
        parsed = parse_invoice_metadata(extracted_text)

    nested = claim.get("extracted_invoice_metadata")
    nested_dict = nested if isinstance(nested, dict) else {}

    def _pick(meta_key: str, claim_key: str, default: str = "") -> str:
        direct = claim.get(claim_key)
        if direct is not None and str(direct).strip():
            return str(direct).strip()
        from_nested = nested_dict.get(meta_key)
        if from_nested is not None and str(from_nested).strip():
            return str(from_nested).strip()
        from_parsed = parsed.get(meta_key)
        if from_parsed is not None and str(from_parsed).strip():
            return str(from_parsed).strip()
        return default

    return {
        "invoice_number": _pick("invoice_number", "extracted_invoice_number"),
        "invoice_date": _pick("invoice_date", "extracted_invoice_date", "Not Detected"),
        "purchase_date": _pick("purchase_date", "extracted_purchase_date", "Not Detected"),
        "product_name": _pick("product_name", "extracted_product_name"),
        "model_number": _pick("model_number", "extracted_model_number"),
        "serial_number": _pick("serial_number", "extracted_serial_number"),
        "customer_name": _pick("customer_name", "extracted_customer_name"),
        "seller_details": _pick("seller_details", "extracted_seller_details"),
        "product_details": _pick("product_details", "extracted_product_details"),
    }


def generate_claim_pdf_bytes(claim: dict[str, Any]) -> bytes:
    """Build a structured PDF assessment report and return raw PDF bytes."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=16 * mm,
        title=f"Warranty Claim Report - {claim.get('claim_reference', 'Claim')}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        textColor=colors.white,
        leading=20,
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=colors.HexColor("#CBD5E1"),
        leading=12,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=10,
        spaceAfter=5,
    )
    cell_label_style = ParagraphStyle(
        "CellLabel",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        textColor=colors.HexColor("#334155"),
        leading=11,
    )
    cell_val_style = ParagraphStyle(
        "CellValue",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        textColor=colors.HexColor("#0F172A"),
        leading=11,
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=colors.HexColor("#1E293B"),
        leading=13,
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        textColor=colors.HexColor("#475569"),
        leading=11,
    )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    claim_ref = claim.get("claim_reference", f"CLM-{claim.get('id', 'N/A')}")

    elements: list[Any] = []

    # Header Banner
    banner = Table(
        [
            [
                _p("AI WARRANTY CLAIM ANALYSER — ASSESSMENT REPORT", title_style),
                _p(f"Reference: {claim_ref}<br/>Generated: {generated_at}", subtitle_style),
            ]
        ],
        colWidths=[118 * mm, 60 * mm],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    elements.append(banner)
    elements.append(Spacer(1, 8))

    # Executive Summary Strip
    risk_score = claim.get("risk_score", 0)
    risk_level = claim.get("risk_level", "Unknown")
    recommendation = claim.get("recommendation", "Manual Review")
    status = claim.get("status", "Pending")

    summary_table = Table(
        [
            [
                _p("Current Status", cell_label_style),
                _p("Warranty Status", cell_label_style),
                _p("Risk Score", cell_label_style),
                _p("Advisory Recommendation", cell_label_style),
            ],
            [
                _p(status, cell_val_style),
                _p(claim.get("warranty_status", "Unknown"), cell_val_style),
                _p(f"{risk_score} / 100 ({risk_level})", cell_val_style),
                _p(recommendation, cell_val_style),
            ],
        ],
        colWidths=[38 * mm, 46 * mm, 42 * mm, 52 * mm],
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("LINEABOVE", (2, 1), (2, 1), 2, _risk_color(risk_level)),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(summary_table)

    # Customer & Product Details
    elements.append(Paragraph("1. Customer & Product Details", section_style))
    details_rows = [
        [
            _p("Customer Name", cell_label_style),
            _p(claim.get("customer_name"), cell_val_style),
            _p("Product Name", cell_label_style),
            _p(claim.get("product_name"), cell_val_style),
        ],
        [
            _p("Email", cell_label_style),
            _p(claim.get("email"), cell_val_style),
            _p("Category", cell_label_style),
            _p(claim.get("product_category"), cell_val_style),
        ],
        [
            _p("Phone", cell_label_style),
            _p(claim.get("phone"), cell_val_style),
            _p("Serial Number", cell_label_style),
            _p(claim.get("serial_number"), cell_val_style),
        ],
        [
            _p("Purchase Date", cell_label_style),
            _p(claim.get("purchase_date"), cell_val_style),
            _p("Warranty Duration", cell_label_style),
            _p(f"{claim.get('warranty_duration_months', 0)} month(s)", cell_val_style),
        ],
        [
            _p("Warranty Expiry", cell_label_style),
            _p(claim.get("warranty_expiry_date"), cell_val_style),
            _p("Claim Date", cell_label_style),
            _p(claim.get("claim_date"), cell_val_style),
        ],
    ]
    details_table = Table(details_rows, colWidths=[34 * mm, 55 * mm, 34 * mm, 55 * mm])
    details_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    elements.append(details_table)

    # Problem Description
    elements.append(Paragraph("2. Reported Problem Description", section_style))
    elements.append(_p(claim.get("problem_description", ""), body_style))

    # Analysis Explanation
    elements.append(Paragraph("3. Assessment Explanation & Advisory Recommendation", section_style))
    elements.append(_p(claim.get("explanation", ""), body_style))

    # Rule-Based Findings
    elements.append(Paragraph("4. Rule-Based Analysis Breakdown", section_style))
    rule_findings = claim.get("rule_findings") or []
    if rule_findings:
        rf_rows = [
            [
                _p("Rule / Factor", cell_label_style),
                _p("Severity", cell_label_style),
                _p("Score Impact", cell_label_style),
                _p("Observation", cell_label_style),
            ]
        ]
        for item in rule_findings:
            impact = item.get("impact", 0)
            rf_rows.append(
                [
                    _p(item.get("factor", ""), cell_val_style),
                    _p(str(item.get("severity", "info")).upper(), cell_val_style),
                    _p(f"+{impact}" if impact > 0 else "0", cell_val_style),
                    _p(item.get("detail", ""), cell_val_style),
                ]
            )
        rf_table = Table(rf_rows, colWidths=[42 * mm, 22 * mm, 22 * mm, 92 * mm])
        rf_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                    ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        elements.append(rf_table)
    else:
        elements.append(_p("No rule findings recorded.", body_style))

    # Missing Document Checklist
    elements.append(Paragraph("5. Document & Verification Checklist", section_style))
    checklist = claim.get("missing_documents") or []
    if checklist:
        chk_rows = [
            [
                _p("Checklist Item", cell_label_style),
                _p("Status", cell_label_style),
                _p("Notes", cell_label_style),
            ]
        ]
        for item in checklist:
            chk_rows.append(
                [
                    _p(item.get("item", ""), cell_val_style),
                    _p(item.get("status", ""), cell_val_style),
                    _p(item.get("detail", ""), cell_val_style),
                ]
            )
        chk_table = Table(chk_rows, colWidths=[58 * mm, 32 * mm, 88 * mm])
        chk_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                    ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        elements.append(chk_table)

    # AI-Generated Findings (Strictly Separated)
    elements.append(Paragraph("6. External AI Insights (Optional Gemini Integration)", section_style))
    ai_used = bool(claim.get("ai_used"))
    ai_findings = claim.get("ai_findings") or {}
    if ai_used and ai_findings:
        ai_lines = [
            f"<b>AI Summary:</b> {escape(str(ai_findings.get('ai_summary', '—')))}",
            f"<b>Damage Classification:</b> {escape(str(ai_findings.get('damage_classification', '—')))}",
        ]
        obs = ai_findings.get("consistency_observations") or []
        if obs:
            ai_lines.append("<b>Observations:</b> " + "; ".join(escape(str(o)) for o in obs))
        qs = ai_findings.get("follow_up_questions") or []
        if qs:
            ai_lines.append("<b>Reviewer Follow-up Questions:</b> " + "; ".join(escape(str(q)) for q in qs))
        elements.append(Paragraph("<br/>".join(ai_lines), body_style))
    else:
        elements.append(
            _p(
                "External AI (Google Gemini) was NOT called for this claim. "
                "All scores and recommendations above are derived strictly from deterministic rule-based checks.",
                body_style,
            )
        )

    # Extracted Invoice Summary
    elements.append(Paragraph("7. Extracted Invoice Metadata", section_style))
    inv_meta = _resolve_report_invoice_metadata(claim)
    inv_rows = [
        [
            _p("Uploaded File", cell_label_style),
            _p(claim.get("invoice_filename") or "None", cell_val_style),
            _p("Extracted Invoice #", cell_label_style),
            _p(_display_meta_value(inv_meta.get("invoice_number")), cell_val_style),
        ],
        [
            _p("Extracted Invoice Date", cell_label_style),
            _p(_display_meta_value(inv_meta.get("invoice_date")), cell_val_style),
            _p("Extracted Purchase Date", cell_label_style),
            _p(_display_meta_value(inv_meta.get("purchase_date")), cell_val_style),
        ],
        [
            _p("Extracted Product Name", cell_label_style),
            _p(_display_meta_value(inv_meta.get("product_name")), cell_val_style),
            _p("Extracted Model #", cell_label_style),
            _p(_display_meta_value(inv_meta.get("model_number")), cell_val_style),
        ],
        [
            _p("Extracted Serial #", cell_label_style),
            _p(_display_meta_value(inv_meta.get("serial_number")), cell_val_style),
            _p("Extracted Customer", cell_label_style),
            _p(_display_meta_value(inv_meta.get("customer_name")), cell_val_style),
        ],
        [
            _p("Extracted Seller Details", cell_label_style),
            _p(_display_meta_value(inv_meta.get("seller_details")), cell_val_style),
            _p("Product Snippet", cell_label_style),
            _p(_display_meta_value(inv_meta.get("product_details")), cell_val_style),
        ],
    ]
    inv_table = Table(inv_rows, colWidths=[38 * mm, 51 * mm, 38 * mm, 51 * mm])
    inv_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    elements.append(inv_table)

    if claim.get("admin_notes"):
        elements.append(Paragraph("8. Reviewer Notes", section_style))
        elements.append(_p(claim.get("admin_notes"), body_style))

    elements.append(Spacer(1, 10))
    elements.append(_p(ADVISORY_DISCLAIMER, disclaimer_style))

    doc.build(elements)
    return buffer.getvalue()


def save_claim_pdf_report(claim: dict[str, Any], output_dir: Path | None = None) -> Path:
    """Generate and persist a PDF assessment report to the reports directory."""
    target_dir = output_dir or REPORTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    claim_ref = claim.get("claim_reference", f"CLM-{claim.get('id', 'REPORT')}")
    safe_ref = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(claim_ref))
    pdf_path = target_dir / f"{safe_ref}_report.pdf"
    pdf_bytes = generate_claim_pdf_bytes(claim)
    pdf_path.write_bytes(pdf_bytes)
    return pdf_path
