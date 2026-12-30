"""AI Warranty Claim Analyser — Streamlit Web Application."""

from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from analyzer import (
    ADVISORY_DISCLAIMER,
    ClaimAnalysisResult,
    analyze_claim,
    is_gemini_configured,
)
from database import (
    create_claim,
    find_potential_duplicates,
    generate_claim_reference,
    get_all_claims,
    get_claim_by_id,
    get_claim_history,
    get_dashboard_stats,
    get_db_path,
    init_db,
    update_claim_status,
)
from ocr_engine import (
    ExtractionResult,
    extract_document_text,
    is_confident_iso_date,
    is_tesseract_available,
    parse_invoice_metadata,
)
from report_generator import REPORTS_DIR, generate_claim_pdf_bytes, save_claim_pdf_report

BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB

PRODUCT_CATEGORIES = [
    "Electronics & Mobile",
    "Laptops & Computing",
    "Home Appliances",
    "Audio & Wearables",
    "Gaming & Accessories",
    "Power Tools & Hardware",
    "Other",
]

CLAIM_STATUSES = ["Pending", "Approved", "Rejected", "Manual Review"]

load_dotenv(BASE_DIR / ".env")


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --brand-navy: #0F172A;
            --brand-blue: #2563EB;
            --brand-surface: #F8FAFC;
            --brand-border: #E2E8F0;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1260px;
        }
        .hero-header {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #1D4ED8 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.6rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
        }
        .hero-title {
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            color: #CBD5E1;
            font-size: 0.92rem;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.8rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-value {
            font-size: 1.9rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.25rem;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.25rem;
        }
        .badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .badge-green { background: #DCFCE7; color: #166534; }
        .badge-amber { background: #FEF3C7; color: #92400E; }
        .badge-red { background: #FEE2E2; color: #991B1B; }
        .badge-blue { background: #DBEAFE; color: #1E40AF; }
        .badge-slate { background: #E2E8F0; color: #334155; }
        .section-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
        }
        .advisory-box {
            background: #EFF6FF;
            border-left: 4px solid #2563EB;
            padding: 0.8rem 1rem;
            border-radius: 0 8px 8px 0;
            color: #1E3A8A;
            font-size: 0.86rem;
            margin: 0.75rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _badge_html(text: str, tone: str = "slate") -> str:
    return f'<span class="badge badge-{tone}">{text}</span>'


def _tone_for_status(status: str) -> str:
    mapping = {
        "Approved": "green",
        "Low": "green",
        "Approve": "green",
        "Valid (Active)": "green",
        "Provided": "green",
        "Pending": "blue",
        "Manual Review": "amber",
        "Medium": "amber",
        "Needs Verification": "amber",
        "Rejected": "red",
        "Reject": "red",
        "High": "red",
        "Expired": "red",
        "Invalid Date Sequence": "red",
        "Missing": "red",
    }
    return mapping.get(status, "slate")


def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:10px;padding:6px 0 12px 0;">
                <svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <rect width="36" height="36" rx="9" fill="#2563EB"/>
                    <path d="M18 7L27 11V17.5C27 22.9 23.16 27.84 18 29C12.84 27.84 9 22.9 9 17.5V11L18 7Z" stroke="white" stroke-width="2" stroke-linejoin="round"/>
                    <path d="M14.2 18.2L16.8 20.8L22.2 15.4" stroke="#93C5FD" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
                <div>
                    <div style="font-weight:700;font-size:1.02rem;color:#0F172A;line-height:1.2;">Warranty Analyser</div>
                    <div style="font-size:0.75rem;color:#64748B;">OCR &amp; Risk Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        page = st.radio(
            "Navigation",
            [
                "Dashboard",
                "Submit & Analyse Claim",
                "Admin & Claims Review",
                "System & Settings",
            ],
            label_visibility="collapsed",
        )
        st.divider()

        tess_ok, _ = is_tesseract_available()
        gemini_ok = is_gemini_configured()
        st.caption("Engine Readiness")
        st.markdown(
            f"- OCR Engine: **{'Ready' if tess_ok else 'Unavailable'}**\n"
            f"- Rule Engine: **Active**\n"
            f"- Gemini AI: **{'Configured' if gemini_ok else 'Future Use'}**"
        )
    return page


def _render_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-header">
            <div class="hero-title">{title}</div>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _validate_form_inputs(
    customer_name: str,
    email: str,
    phone: str,
    product_name: str,
    serial_number: str,
    warranty_months: int,
    problem_description: str,
) -> list[str]:
    errors: list[str] = []
    if len(customer_name.strip()) < 2:
        errors.append("Customer name must be at least 2 characters.")
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email.strip()):
        errors.append("Please enter a valid customer email address.")
    digits = re.sub(r"\D", "", phone)
    if len(digits) < 7:
        errors.append("Phone number must contain at least 7 digits.")
    if len(product_name.strip()) < 2:
        errors.append("Product name is required.")
    if len(serial_number.strip()) < 3:
        errors.append("Product serial number must be at least 3 characters.")
    if warranty_months <= 0:
        errors.append("Warranty duration must be greater than 0 months.")
    if len(problem_description.strip()) < 10:
        errors.append("Problem description must be at least 10 characters.")
    return errors


def _save_uploaded_invoice(claim_ref: str, filename: str, file_bytes: bytes) -> str:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name)
    target = UPLOADS_DIR / f"{claim_ref}_{safe_name}"
    target.write_bytes(file_bytes)
    return str(target)


def _render_analysis_details(
    claim_record: dict[str, Any],
    analysis: ClaimAnalysisResult | None = None,
) -> None:
    """Render full warranty, rule-based, AI-generated, and checklist sections."""
    st.markdown(
        f'<div class="advisory-box"><strong>Decision Support Notice:</strong> {ADVISORY_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        w_status = claim_record["warranty_status"]
        st.markdown("**Warranty Status**")
        st.markdown(_badge_html(w_status, _tone_for_status(w_status)), unsafe_allow_html=True)
        st.caption(f"Expires: {claim_record.get('warranty_expiry_date') or 'N/A'}")
    with col2:
        score = int(claim_record["risk_score"])
        st.markdown("**Claim Risk Score**")
        st.metric("Risk Index", f"{score} / 100", label_visibility="collapsed")
        st.progress(min(max(score, 0), 100) / 100.0)
    with col3:
        r_lvl = claim_record["risk_level"]
        st.markdown("**Risk Level**")
        st.markdown(_badge_html(f"{r_lvl} Risk", _tone_for_status(r_lvl)), unsafe_allow_html=True)
        if analysis:
            st.caption(f"Product Age: {analysis.warranty.product_age_days} day(s)")
    with col4:
        rec = claim_record["recommendation"]
        st.markdown("**Advisory Recommendation**")
        st.markdown(_badge_html(rec, _tone_for_status(rec)), unsafe_allow_html=True)
        st.caption(f"Claim Status: {claim_record.get('status', 'Pending')}")

    st.info(claim_record["explanation"])

    tab_rules, tab_ai, tab_docs = st.tabs(
        [
            "Rule-Based Findings",
            "AI-Generated Findings (Future Use)",
            "Missing Document Checklist",
        ]
    )

    with tab_rules:
        st.caption("Deterministic rules evaluated against warranty dates, OCR text, keywords, and claim history.")
        findings = claim_record.get("rule_findings") or []
        for item in findings:
            sev = str(item.get("severity", "ok")).lower()
            impact = int(item.get("impact", 0))
            tone = {"high": "red", "medium": "amber", "low": "blue", "ok": "green"}.get(sev, "slate")
            c_left, c_right = st.columns([4, 1])
            with c_left:
                st.markdown(f"**{item.get('factor')}** — {item.get('detail')}")
            with c_right:
                label = f"+{impact} pts" if impact > 0 else "Passed"
                st.markdown(_badge_html(label, tone), unsafe_allow_html=True)

    with tab_ai:
        ai_used = bool(claim_record.get("ai_used"))
        ai_findings = claim_record.get("ai_findings") or {}
        if ai_used and ai_findings:
            st.success("Supplementary Gemini AI analysis was executed for this claim.")
            st.markdown(f"**AI Summary:** {ai_findings.get('ai_summary', '—')}")
            st.markdown(f"**Damage Classification:** `{ai_findings.get('damage_classification', '—')}`")
            observations = ai_findings.get("consistency_observations") or []
            if observations:
                st.markdown("**Consistency Observations:**")
                for obs in observations:
                    st.markdown(f"- {obs}")
            questions = ai_findings.get("follow_up_questions") or []
            if questions:
                st.markdown("**Suggested Reviewer Follow-up Questions:**")
                for q in questions:
                    st.markdown(f"- {q}")
            if ai_findings.get("advisory_note"):
                st.caption(ai_findings["advisory_note"])
        else:
            status_msg = (
                analysis.ai_status
                if analysis
                else "External Gemini AI was NOT called for this claim. Assessment reflects rule-based logic only."
            )
            st.warning(status_msg)
            st.caption(
                "To enable optional Gemini insights, configure `GEMINI_API_KEY` in a `.env` file in the project root."
            )

    with tab_docs:
        checklist = claim_record.get("missing_documents") or []
        for chk in checklist:
            st.markdown(
                f"{_badge_html(chk.get('status', 'Unknown'), _tone_for_status(chk.get('status', '')))} "
                f"**{chk.get('item')}** — {chk.get('detail')}",
                unsafe_allow_html=True,
            )


def _page_dashboard() -> None:
    _render_header(
        "AI Warranty Claim Analyser",
        "Automated warranty validation, invoice OCR verification, and risk-scored claim triage.",
    )
    stats = get_dashboard_stats()
    all_claims = get_all_claims()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Total Claims</div>
                <div class="kpi-value">{stats['total_claims']}</div>
                <div class="kpi-sub">All persisted submissions</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Approved Claims</div>
                <div class="kpi-value" style="color:#059669;">{stats['approved_claims']}</div>
                <div class="kpi-sub">Cleared by reviewer</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Rejected Claims</div>
                <div class="kpi-value" style="color:#DC2626;">{stats['rejected_claims']}</div>
                <div class="kpi-sub">Out-of-policy or invalid</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        pending_total = stats["pending_claims"] + stats["manual_review_claims"]
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Pending / Review</div>
                <div class="kpi-value" style="color:#D97706;">{pending_total}</div>
                <div class="kpi-sub">{stats['pending_claims']} Pending · {stats['manual_review_claims']} Manual Review</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br/>", unsafe_allow_html=True)

    if not all_claims:
        st.info(
            "No warranty claims have been submitted yet. Navigate to **Submit & Analyse Claim** "
            "in the sidebar to upload an invoice and run your first claim analysis."
        )
        return

    df = pd.DataFrame(all_claims)
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.subheader("Claims by Status")
        status_counts = df["status"].value_counts().rename_axis("Status").to_frame("Claims")
        st.bar_chart(status_counts, color="#2563EB")
    with chart_right:
        st.subheader("Claims by Risk Level")
        risk_counts = df["risk_level"].value_counts().rename_axis("Risk Level").to_frame("Claims")
        st.bar_chart(risk_counts, color="#0F172A")

    st.subheader("Recent Claim History")
    display_cols = [
        "claim_reference",
        "customer_name",
        "product_name",
        "purchase_date",
        "warranty_status",
        "risk_score",
        "risk_level",
        "recommendation",
        "status",
        "created_at",
    ]
    recent_df = df[display_cols].head(10).rename(
        columns={
            "claim_reference": "Reference",
            "customer_name": "Customer",
            "product_name": "Product",
            "purchase_date": "Purchase Date",
            "warranty_status": "Warranty",
            "risk_score": "Risk Score",
            "risk_level": "Risk Level",
            "recommendation": "Recommendation",
            "status": "Status",
            "created_at": "Submitted",
        }
    )
    st.dataframe(recent_df, width="stretch", hide_index=True)


def _page_submit_claim() -> None:
    _render_header(
        "Submit & Analyse Warranty Claim",
        "Upload a purchase invoice (PDF, JPG, PNG), verify extracted text, and run warranty & risk analysis.",
    )

    if "ocr_cache" not in st.session_state:
        st.session_state["ocr_cache"] = {}
    if "suggested_purchase_date" not in st.session_state:
        st.session_state["suggested_purchase_date"] = None
    if "last_submitted_claim_id" not in st.session_state:
        st.session_state["last_submitted_claim_id"] = None

    # Step 1: Document Upload & Verification
    st.subheader("1. Invoice / Proof of Purchase Upload & OCR Verification")
    uploaded_file = st.file_uploader(
        "Upload Invoice Document (PDF, JPG, or PNG · Max 15 MB)",
        type=["pdf", "jpg", "jpeg", "png"],
        help="Invoice text is extracted automatically for verification and consistency checks.",
    )

    extraction: ExtractionResult | None = None
    uploaded_bytes = b""
    uploaded_name = ""

    if uploaded_file is not None:
        uploaded_bytes = uploaded_file.getvalue()
        uploaded_name = uploaded_file.name
        if len(uploaded_bytes) > MAX_UPLOAD_BYTES:
            st.error("Uploaded file exceeds the 15 MB size limit. Please upload a smaller file.")
            uploaded_bytes = b""
        else:
            file_hash = hashlib.sha256(uploaded_bytes).hexdigest()
            cache_key = f"{uploaded_name}:{file_hash}"
            if cache_key not in st.session_state["ocr_cache"]:
                with st.spinner("Extracting invoice text..."):
                    st.session_state["ocr_cache"][cache_key] = extract_document_text(
                        uploaded_name, uploaded_bytes
                    )
            extraction = st.session_state["ocr_cache"][cache_key]

            if not extraction.success:
                st.error(f"Document processing failed: {extraction.error_message}")
            else:
                st.success(
                    f"Processed **{uploaded_name}** using **{extraction.ocr_engine_used}** "
                    f"({extraction.char_count} characters extracted)."
                )
                for warn in extraction.warnings:
                    st.warning(warn)

                m1, m2, m3 = st.columns(3)
                m1.text_input(
                    "Detected Invoice #",
                    value=extraction.invoice_number or "Not Detected",
                    disabled=True,
                )
                m2.text_input(
                    "Detected Purchase Date",
                    value=extraction.purchase_date or "Not Detected",
                    disabled=True,
                )
                m3.text_input(
                    "Detected Product Snippet",
                    value=extraction.product_details or "Not Detected",
                    disabled=True,
                )

                with st.expander("Additional Extracted Invoice Metadata"):
                    d1, d2, d3 = st.columns(3)
                    d1.text_input(
                        "Invoice Date",
                        value=extraction.invoice_date or "Not Detected",
                        disabled=True,
                    )
                    d2.text_input(
                        "Product Name",
                        value=extraction.product_name or "Not Detected",
                        disabled=True,
                    )
                    d3.text_input(
                        "Model Number",
                        value=extraction.model_number or "Not Detected",
                        disabled=True,
                    )
                    d4, d5, d6 = st.columns(3)
                    d4.text_input(
                        "Serial Number",
                        value=extraction.serial_number or "Not Detected",
                        disabled=True,
                    )
                    d5.text_input(
                        "Customer Name",
                        value=extraction.customer_name or "Not Detected",
                        disabled=True,
                    )
                    d6.text_input(
                        "Seller Details",
                        value=extraction.seller_details or "Not Detected",
                        disabled=True,
                    )

                if is_confident_iso_date(extraction.purchase_date):
                    if st.button("Use Detected Purchase Date in Form", type="secondary"):
                        try:
                            st.session_state["suggested_purchase_date"] = date.fromisoformat(
                                extraction.purchase_date
                            )
                            st.toast(f"Purchase date set to {extraction.purchase_date}")
                        except ValueError:
                            pass

                verified_text = st.text_area(
                    "Extracted Invoice Text (Verify or correct OCR output before submitting)",
                    value=extraction.raw_text,
                    height=150,
                    key="verified_ocr_text",
                )
    else:
        st.info(
            "No invoice uploaded yet. Claims can still be submitted for risk scoring, "
            "but missing proof of purchase increases the risk score and triggers manual review."
        )
        verified_text = ""

    st.divider()
    st.subheader("2. Customer & Product Claim Details")

    default_purchase_date = st.session_state.get("suggested_purchase_date") or date.today()
    if extraction is not None and extraction.success and is_confident_iso_date(extraction.purchase_date):
      default_purchase_date = date.fromisoformat(extraction.purchase_date)
    gemini_ready = is_gemini_configured()
        # Auto-fill form fields from invoice OCR (user can still edit them)
    autofill_customer = ""
    autofill_product = ""
    autofill_serial = ""
    if extraction is not None and extraction.success:
        autofill_customer = extraction.customer_name or ""
        autofill_product = extraction.product_name or extraction.model_number or ""
        autofill_serial = extraction.serial_number or ""
        if autofill_customer or autofill_product or autofill_serial:
            st.caption("Customer, product and serial fields below were auto-filled from the invoice. Please verify them.")

    with st.form("warranty_claim_form", clear_on_submit=False):
        c_left, c_right = st.columns(2)
        with c_left:
            customer_name = st.text_input("Customer Full Name *", value=autofill_customer, placeholder="e.g., Aarav Sharma")
            email = st.text_input("Email Address *", placeholder="e.g., aarav@example.com")
            phone = st.text_input("Phone Number *", placeholder="e.g., +91 98765 43210")
            purchase_date_val = st.date_input(
                "Purchase Date *",
                value=default_purchase_date,
                max_value=date.today(),
            )
            warranty_duration = st.number_input(
                "Warranty Duration (Months) *",
                min_value=1,
                max_value=120,
                value=12,
                step=1,
            )

        with c_right:
            product_name = st.text_input("Product Name / Model *", value=autofill_product, placeholder="e.g., AeroBook Pro 14")
            product_category = st.selectbox("Product Category *", PRODUCT_CATEGORIES)
            serial_number = st.text_input("Product Serial Number *", value=autofill_serial, placeholder="e.g., SN-AB14-90821")
            claim_date_val = st.date_input(
                "Claim Date *",
                value=date.today(),
            )
            use_gemini = st.checkbox(
                f"Run Optional Gemini AI Insights ({'Configured' if gemini_ready else 'Future Use'})",
                value=gemini_ready,
                disabled=not gemini_ready,
            )

        problem_description = st.text_area(
            "Problem Description *",
            placeholder="Describe the issue in detail (symptoms, when it started, any error codes)...",
            height=120,
        )

        submitted = st.form_submit_button("Analyse & Submit Warranty Claim", type="primary")

    if submitted:
        errors = _validate_form_inputs(
            customer_name=customer_name,
            email=email,
            phone=phone,
            product_name=product_name,
            serial_number=serial_number,
            warranty_months=int(warranty_duration),
            problem_description=problem_description,
        )
        if errors:
            for err in errors:
                st.error(err)
            return

        effective_text = verified_text.strip() if uploaded_file is not None else ""
        if extraction and extraction.success:
            extracted_inv_no = extraction.invoice_number
            extracted_inv_date = extraction.invoice_date
            extracted_p_date = extraction.purchase_date
            extracted_prod_name = extraction.product_name
            extracted_model_no = extraction.model_number
            extracted_serial = extraction.serial_number
            extracted_cust_name = extraction.customer_name
            extracted_seller = extraction.seller_details
            extracted_prod = extraction.product_details
            extraction_err = ""
        else:
            extracted_inv_no = ""
            extracted_inv_date = ""
            extracted_p_date = ""
            extracted_prod_name = ""
            extracted_model_no = ""
            extracted_serial = ""
            extracted_cust_name = ""
            extracted_seller = ""
            extracted_prod = ""
            extraction_err = extraction.error_message if extraction else ""

        claim_ref = generate_claim_reference()
        saved_invoice_path = ""
        if uploaded_file is not None and uploaded_bytes:
            try:
                saved_invoice_path = _save_uploaded_invoice(claim_ref, uploaded_name, uploaded_bytes)
            except OSError as exc:
                st.error(f"Could not save uploaded invoice file: {exc}")
                return

        try:
            duplicates = find_potential_duplicates(
                serial_number=serial_number,
                email=email,
                product_name=product_name,
                invoice_number=extracted_inv_no,
            )
        except Exception as exc:
            st.error(f"Database duplicate check failed: {exc}")
            return

        claim_input = {
            "customer_name": customer_name,
            "email": email,
            "phone": phone,
            "product_name": product_name,
            "product_category": product_category,
            "serial_number": serial_number,
            "purchase_date": purchase_date_val.isoformat(),
            "warranty_duration_months": int(warranty_duration),
            "claim_date": claim_date_val.isoformat(),
            "problem_description": problem_description,
            "invoice_uploaded": bool(uploaded_file is not None and uploaded_bytes),
            "invoice_filename": uploaded_name,
            "extracted_text": effective_text,
            "extracted_invoice_number": extracted_inv_no,
            "extracted_invoice_date": extracted_inv_date,
            "extracted_purchase_date": extracted_p_date,
            "extracted_product_name": extracted_prod_name,
            "extracted_model_number": extracted_model_no,
            "extracted_serial_number": extracted_serial,
            "extracted_customer_name": extracted_cust_name,
            "extracted_seller_details": extracted_seller,
            "extracted_product_details": extracted_prod,
            "extraction_error": extraction_err,
        }

        with st.spinner("Running warranty validation and claim risk analysis..."):
            analysis = analyze_claim(
                claim_input=claim_input,
                existing_duplicates=duplicates,
                use_gemini=use_gemini,
            )

        db_payload = {
            "claim_reference": claim_ref,
            "customer_name": customer_name,
            "email": email,
            "phone": phone,
            "product_name": product_name,
            "product_category": product_category,
            "serial_number": serial_number,
            "purchase_date": analysis.warranty.purchase_date,
            "warranty_duration_months": int(warranty_duration),
            "warranty_expiry_date": analysis.warranty.warranty_expiry_date,
            "claim_date": analysis.warranty.claim_date,
            "problem_description": problem_description,
            "invoice_filename": uploaded_name,
            "invoice_path": saved_invoice_path,
            "extracted_text": effective_text,
            "extracted_invoice_number": extracted_inv_no,
            "extracted_invoice_date": extracted_inv_date,
            "extracted_purchase_date": extracted_p_date,
            "extracted_product_name": extracted_prod_name,
            "extracted_model_number": extracted_model_no,
            "extracted_serial_number": extracted_serial,
            "extracted_customer_name": extracted_cust_name,
            "extracted_seller_details": extracted_seller,
            "extracted_product_details": extracted_prod,
            "warranty_status": analysis.warranty.warranty_status,
            "is_warranty_valid": analysis.warranty.is_valid,
            "risk_score": analysis.risk_score,
            "risk_level": analysis.risk_level,
            "recommendation": analysis.recommendation,
            "rule_findings": analysis.rule_findings,
            "ai_findings": analysis.ai_findings,
            "ai_used": analysis.ai_used,
            "missing_documents": analysis.missing_documents,
            "explanation": analysis.explanation,
            "status": "Pending",
        }

        try:
            claim_id, saved_ref = create_claim(db_payload)
            saved_claim = get_claim_by_id(claim_id)
            if saved_claim:
                save_claim_pdf_report(saved_claim)
            st.session_state["last_submitted_claim_id"] = claim_id
            st.session_state["last_analysis_obj"] = analysis
            st.success(f"Claim **{saved_ref}** submitted and saved to database (Status: Pending Review).")
        except Exception as exc:
            st.error(f"Database error while saving claim: {exc}")
            return

    last_id = st.session_state.get("last_submitted_claim_id")
    if last_id:
        saved_claim = get_claim_by_id(last_id)
        if saved_claim:
            st.divider()
            st.subheader(f"3. Analysis Results — {saved_claim['claim_reference']}")
            _render_analysis_details(saved_claim, st.session_state.get("last_analysis_obj"))
            try:
                pdf_bytes = generate_claim_pdf_bytes(saved_claim)
                st.download_button(
                    label="Download PDF Assessment Report",
                    data=pdf_bytes,
                    file_name=f"{saved_claim['claim_reference']}_report.pdf",
                    mime="application/pdf",
                    type="primary",
                )
            except Exception as exc:
                st.error(f"Could not generate PDF report: {exc}")


def _page_admin_dashboard() -> None:
    _render_header(
        "Admin & Claims Review Console",
        "Search, filter, audit, update claim decisions, and export PDF assessment reports.",
    )

    f1, f2, f3 = st.columns([2, 1, 1])
    with f1:
        search_query = st.text_input(
            "Search Claims",
            placeholder="Search by Reference, Customer, Email, Serial #, Product, or Invoice #...",
        )
    with f2:
        status_filter = st.selectbox("Filter by Status", ["All"] + CLAIM_STATUSES)
    with f3:
        risk_filter = st.selectbox("Filter by Risk Level", ["All", "Low", "Medium", "High"])

    try:
        claims = get_all_claims(
            status_filter=status_filter,
            risk_filter=risk_filter,
            search_query=search_query,
        )
    except Exception as exc:
        st.error(f"Failed to load claims from database: {exc}")
        return

    if not claims:
        st.info("No claims match your current search or filter criteria.")
        return

    df = pd.DataFrame(claims)
    table_cols = [
        "id",
        "claim_reference",
        "customer_name",
        "product_name",
        "serial_number",
        "warranty_status",
        "risk_score",
        "risk_level",
        "recommendation",
        "status",
        "created_at",
    ]
    st.dataframe(
        df[table_cols].rename(
            columns={
                "id": "ID",
                "claim_reference": "Reference",
                "customer_name": "Customer",
                "product_name": "Product",
                "serial_number": "Serial #",
                "warranty_status": "Warranty",
                "risk_score": "Risk Score",
                "risk_level": "Risk",
                "recommendation": "Advisory",
                "status": "Status",
                "created_at": "Created",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    options = {
        f"{c['claim_reference']} — {c['customer_name']} ({c['product_name']}) [{c['status']}]": c["id"]
        for c in claims
    }
    selected_label = st.selectbox("Select a Claim to Inspect & Update", list(options.keys()))
    selected_id = options[selected_label]
    claim = get_claim_by_id(selected_id)
    if not claim:
        st.error("Selected claim could not be retrieved.")
        return

    st.subheader(f"Claim Inspector: {claim['claim_reference']}")

    i1, i2, i3 = st.columns(3)
    with i1:
        st.markdown("**Customer Information**")
        st.write(f"Name: {claim['customer_name']}")
        st.write(f"Email: {claim['email']}")
        st.write(f"Phone: {claim['phone']}")
    with i2:
        st.markdown("**Product & Serial**")
        st.write(f"Product: {claim['product_name']}")
        st.write(f"Category: {claim['product_category']}")
        st.write(f"Serial #: {claim['serial_number']}")
    with i3:
        st.markdown("**Warranty Dates**")
        st.write(f"Purchase: {claim['purchase_date']}")
        st.write(f"Duration: {claim['warranty_duration_months']} month(s)")
        st.write(f"Expiry: {claim['warranty_expiry_date']} | Claim: {claim['claim_date']}")

    st.markdown(f"**Problem Description:** {claim['problem_description']}")

    _render_analysis_details(claim)

    with st.expander("Invoice Metadata, Extracted OCR Text & Audit Trail"):
        st.write(f"**Uploaded Invoice File:** {claim.get('invoice_filename') or 'None'}")
        st.write(f"**Detected Invoice #:** {claim.get('extracted_invoice_number') or 'Not detected'}")
        st.write(f"**Detected Purchase Date:** {claim.get('extracted_purchase_date') or 'Not detected'}")
        st.text_area(
            "Stored Extracted Text",
            value=claim.get("extracted_text") or "No extracted text stored.",
            height=130,
            disabled=True,
        )
        history = get_claim_history(claim["id"])
        if history:
            st.markdown("**Audit History**")
            st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)

    st.divider()
    act_left, act_right = st.columns([2, 1])
    with act_left:
        with st.form(f"status_update_form_{claim['id']}"):
            st.markdown("**Update Claim Status (Human Reviewer Decision)**")
            current_idx = (
                CLAIM_STATUSES.index(claim["status"]) if claim["status"] in CLAIM_STATUSES else 0
            )
            new_status = st.selectbox("Decision Status", CLAIM_STATUSES, index=current_idx)
            reviewer_name = st.text_input("Reviewer Name", value="Warranty Admin")
            admin_notes = st.text_area(
                "Reviewer Notes",
                value=claim.get("admin_notes") or "",
                placeholder="Enter justification for approval, rejection, or escalation...",
            )
            save_btn = st.form_submit_button("Save Status Update", type="primary")
            if save_btn:
                try:
                    ok = update_claim_status(
                        claim_id=claim["id"],
                        new_status=new_status,
                        admin_notes=admin_notes,
                        changed_by=reviewer_name.strip() or "Warranty Admin",
                    )
                    if ok:
                        updated = get_claim_by_id(claim["id"])
                        if updated:
                            save_claim_pdf_report(updated)
                        st.success(f"Claim {claim['claim_reference']} updated to **{new_status}**.")
                        st.rerun()
                    else:
                        st.error("Failed to update claim status.")
                except Exception as exc:
                    st.error(f"Database error updating claim: {exc}")

    with act_right:
        st.markdown("**Export Claim Report**")
        st.caption("Download a formatted PDF report containing all claim details and analysis.")
        try:
            pdf_bytes = generate_claim_pdf_bytes(claim)
            st.download_button(
                label="Download PDF Report",
                data=pdf_bytes,
                file_name=f"{claim['claim_reference']}_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as exc:
            st.error(f"PDF export error: {exc}")


def _page_system_settings() -> None:
    _render_header(
        "System Diagnostics & Configuration",
        "Inspect database status, OCR binary readiness, and optional Gemini AI configuration.",
    )

    tess_ok, tess_info = is_tesseract_available()
    gemini_ok = is_gemini_configured()
    db_path = get_db_path()
    stats = get_dashboard_stats()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Core Services")
        st.write(f"**SQLite Database:** `{db_path}` ({stats['total_claims']} claim(s) stored)")
        st.write(f"**Uploads Directory:** `{UPLOADS_DIR}`")
        st.write(f"**Reports Directory:** `{REPORTS_DIR}`")
        if tess_ok:
            st.success(f"Tesseract OCR detected: `{tess_info}`")
        else:
            st.error(tess_info)

    with c2:
        st.subheader("AI Integration Governance")
        if gemini_ok:
            st.success("Optional Gemini API key is configured in environment.")
        else:
            st.info(
                "Gemini API key is not configured. The application runs 100% locally using "
                "deterministic rule-based analysis without any paid API calls."
            )
        st.markdown(f"**Policy Notice:** {ADVISORY_DISCLAIMER}")


def main() -> None:
    st.set_page_config(
        page_title="AI Warranty Claim Analyser",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    try:
        init_db()
    except Exception as exc:
        st.error(f"Failed to initialize SQLite database: {exc}")
        return

    page = _render_sidebar()
    if page == "Dashboard":
        _page_dashboard()
    elif page == "Submit & Analyse Claim":
        _page_submit_claim()
    elif page == "Admin & Claims Review":
        _page_admin_dashboard()
    else:
        _page_system_settings()


if __name__ == "__main__":
    main()
